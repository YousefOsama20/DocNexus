"""Persistent processing jobs and atomic stage checkpoints."""

import hashlib
import json
import logging
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from fastapi.encoders import jsonable_encoder
from filelock import FileLock, Timeout
from langchain_core.documents import Document

from controllers.ProcessController import ProcessController
from models.schemas.PreprocessedDocument import PreprocessedDocument
from models.schemas.ProcessingJob import ProcessingJob, ProcessingResult
from services.nlp_preprocessing.NLPPreprocessingPipeline import NLPPreprocessingPipeline

logger = logging.getLogger(__name__)


class JobStore:
    """Persist project-scoped processing jobs and recoverable checkpoints.

    Attributes:
            controller: Controller used to load and chunk uploaded documents.
            project: Directory containing the job database and locks.
    """
    def __init__(self, project_id):
        """Initialize project-specific job storage.

        Args:
                project_id: Project storage identifier.
        """
        self.controller = ProcessController(project_id)
        self.project = Path(self.controller.project_path)

    def connect(self):
        """Open the jobs database and initialize its table if needed.

        Returns:
                An open SQLite connection configured to return named rows.
        """
        db = sqlite3.connect(self.project / ".jobs.sqlite3", timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY, file_id TEXT NOT NULL, options TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'queued', checkpoint TEXT NOT NULL DEFAULT 'pending',
            attempts INTEGER NOT NULL DEFAULT 0, error TEXT, parsed TEXT,
            preprocessed TEXT, result TEXT, updated REAL NOT NULL
        )""")
        return db

    def source_digest(self, file_id):
        """Compute the SHA-256 digest of the source file in bounded chunks.

        Args:
                file_id: Stored file identifier.

        Returns:
                The hexadecimal SHA-256 digest.

        Raises:
                FileNotFoundError: If the source loader or file is missing.
        """
        loader = self.controller.get_file_loader(file_id)
        if loader is None or not Path(loader.file_path).is_file():
            raise FileNotFoundError(file_id)
        with open(loader.file_path, "rb") as source:
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def settings_digest(self):
        # Only settings that affect the processing output determine job identity.
        """Hash processing settings that contribute to job identity.

        Returns:
                The hexadecimal SHA-256 digest of sorted serialized settings.
        """
        settings = self.controller.app_settings.model_dump(
            mode="json", exclude={"PROCESSING_ASYNC", "APP_NAME", "APP_VERSION"},
        )
        return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()

    def create(self, request):
        """Create a queued job if its deterministic identifier is new.

        Hash the request options, source digest, and settings digest to reuse
            equivalent jobs.

        Args:
                request: Processing request containing the source and chunking
                options.

        Returns:
                The deterministic job identifier.

        Raises:
                FileNotFoundError: If the source file is missing.
        """
        options = request.model_dump(exclude={"do_reset"})
        options["source_digest"] = self.source_digest(request.file_id)
        options["settings_digest"] = self.settings_digest()
        job_id = hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR IGNORE INTO jobs (job_id, file_id, options, updated) VALUES (?, ?, ?, ?)",
                       (job_id, request.file_id, json.dumps(options), time.time()))
        return job_id

    def get(self, job_id):
        """Read a persistent job and deserialize its result when available.

        Args:
                job_id: Persistent job identifier.

        Returns:
                A validated ProcessingJob instance.

        Raises:
                FileNotFoundError: If no matching job exists.
        """
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise FileNotFoundError(job_id)
        return ProcessingJob(
            **{name: row[name] for name in ("job_id", "file_id", "status", "checkpoint", "attempts", "error")},
            result=ProcessingResult.model_validate_json(row["result"]) if row["result"] else None,
        )

    def retry(self, job_id):
        """Reset a failed job to queued status while preserving checkpoints.

        Args:
                job_id: Persistent job identifier.

        Returns:
                The current job state after the update.

        Raises:
                FileNotFoundError: If the job does not exist.
        """
        with closing(self.connect()) as db, db:
            db.execute("UPDATE jobs SET status='queued', error=NULL, updated=? WHERE job_id=? AND status='failed'",
                       (time.time(), job_id))
        return self.get(job_id)

    def run(self, job_id):
        # An OS-backed lock releases automatically if a worker exits mid-job.
        """Execute a job while holding a nonblocking per-job file lock.

        Return immediately if another worker holds the lock.

        Args:
                job_id: Persistent job identifier.

        Raises:
                FileNotFoundError: If the job does not exist.
        """
        self.get(job_id)
        try:
            with FileLock(str(self.project / f".job-{job_id}.lock"), timeout=0):
                self._run_locked(job_id)
        except Timeout:
            return

    def _run_locked(self, job_id):
        """Claim and execute a queued or running job under its acquired lock.

        Verify source and settings digests, reuse saved parsing and
            preprocessing stages, and persist the final chunks. Record a
            generic failure signal if processing raises an exception.

        Args:
                job_id: Persistent job identifier.
        """
        with closing(self.connect()) as db, db:
            claim = db.execute("UPDATE jobs SET status='running', attempts=attempts+1, updated=? "
                               "WHERE job_id=? AND status IN ('queued','running')", (time.time(), job_id))
            if not claim.rowcount:
                return
            row = db.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        try:
            options = json.loads(row["options"])
            file_id = row["file_id"]
            if (options["source_digest"] != self.source_digest(file_id)
                    or options["settings_digest"] != self.settings_digest()):
                raise ValueError("Document or processing settings changed")
            if row["parsed"]:
                documents = [Document.model_validate(item) for item in json.loads(row["parsed"])]
            else:
                documents = self.controller.get_file_content(file_id)
                if not documents:
                    raise ValueError("No documents")
                self.save(job_id, "parsed", json.dumps(jsonable_encoder(documents)))
            if row["preprocessed"]:
                preprocessed = PreprocessedDocument.model_validate_json(row["preprocessed"])
            else:
                preprocessed = NLPPreprocessingPipeline(self.controller.app_settings).process(documents, file_id)
                self.save(job_id, "preprocessed", preprocessed.model_dump_json())
            chunks = self.controller.process_file_content(
                documents, file_id, options["chunk_size"], options["overlap_size"],
                preprocessed=preprocessed,
            )
            result = ProcessingResult(document=preprocessed, chunks=jsonable_encoder(chunks))
            self.save(job_id, "completed", result.model_dump_json())
        except Exception as error:
            logger.error("Job failed job_id=%s error_type=%s", job_id, type(error).__name__)
            with closing(self.connect()) as db, db:
                db.execute("UPDATE jobs SET status='failed', error='processing_failed', updated=? WHERE job_id=?",
                           (time.time(), job_id))

    def save(self, job_id, stage, data):
        """Persist a serialized processing stage and advance its checkpoint.

        Args:
                job_id: Persistent job identifier.
                stage: Parsed, preprocessed, or completed checkpoint name.
                data: Serialized JSON payload for the stage.
        """
        with closing(self.connect()) as db, db:
            if stage == "completed":
                db.execute("UPDATE jobs SET status='completed', checkpoint=?, result=?, updated=? WHERE job_id=?",
                           (stage, data, time.time(), job_id))
            elif stage == "parsed":
                db.execute("UPDATE jobs SET checkpoint=?, parsed=?, updated=? WHERE job_id=?",
                           (stage, data, time.time(), job_id))
            elif stage == "preprocessed":
                db.execute("UPDATE jobs SET checkpoint=?, preprocessed=?, updated=? WHERE job_id=?",
                           (stage, data, time.time(), job_id))
