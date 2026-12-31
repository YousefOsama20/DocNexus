"""Persistent processing jobs and atomic stage checkpoints."""

import hashlib
import json
import logging
import time
from pathlib import Path

from fastapi.encoders import jsonable_encoder
from filelock import FileLock, Timeout
from langchain_core.documents import Document
from sqlalchemy import update
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import load_only

from controllers.ProcessController import ProcessController
from models.database.connection import local_sessions, postgres_sessions
from models.database.models import JobRecord, LocalJob
from models.enums.DocumentKind import DocumentKind
from models.schemas.PreprocessedDocument import PreprocessedDocument
from models.schemas.ProcessingJob import ProcessingJob, ProcessingResult
from services.document_processing import Postgres
from services.nlp_preprocessing.NLPPreprocessingPipeline import NLPPreprocessingPipeline

logger = logging.getLogger(__name__)


class JobStore:
    """Persist project-scoped processing jobs and recoverable checkpoints.

    Attributes:
        controller: Controller used to load and chunk uploaded documents.
        project: Directory for locks and the optional local database.
    """
    def __init__(self, project_id):
        """Initialize the project controller and job storage directory.

        Args:
            project_id: Project storage identifier.

        Raises:
            ValueError: If the identifier is invalid.
            OSError: If the project directory cannot be created.
        """
        self.controller = ProcessController(project_id)
        self.project = Path(self.controller.project_path)
        self.url = self.controller.app_settings.DOCNEXUS_DATABASE_URL

        if self.url:
            self.model = JobRecord
            self.sessions = postgres_sessions(self.url)
        else:
            self.model = LocalJob
            self.sessions = local_sessions(self.project / ".jobs.sqlite3", LocalJob)

    def _key(self, job_id):
        """Return the primary key in the active storage backend."""
        return (self.controller.project_id, job_id) if self.url else job_id

    def _update(self, job_id):
        """Scope a job update to its storage project."""
        statement = update(self.model).where(self.model.job_id == job_id)
        if self.url:
            statement = statement.where(JobRecord.project_id == self.controller.project_id)
        return statement

    def source_digest(self, file_id):
        """Read the stored digest or hash a local source in one-MiB chunks.

        Args:
            file_id: Stored file identifier.

        Returns:
            Hexadecimal SHA-256 digest.

        Raises:
            FileNotFoundError: If the loader or file is missing.
            OSError: If the source cannot be read.
        """
        if self.url:
            row = Postgres.metadata(self.url, self.controller.project_id, file_id)
            if row is None:
                raise FileNotFoundError(file_id)
            return row["sha256"]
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
        """Hash the application settings used for job identity.

        Returns:
            Hexadecimal SHA-256 digest of sorted JSON settings.

        Notes:
            Exclude application metadata, dispatch mode and database settings.
        """
        settings = self.controller.app_settings.model_dump(
            mode="json",
            exclude={
                "PROCESSING_ASYNC", "APP_NAME", "APP_VERSION",
                "DOCNEXUS_DATABASE_URL",
            },
        )
        return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()

    def create(self, request):
        """Create a queued job or reuse an equivalent job.

        Args:
            request: Processing request with source identifier and chunking options.

        Returns:
            Deterministic job identifier.

        Raises:
            FileNotFoundError: If the source loader or file is missing.
            OSError: If the source cannot be read.
            SQLAlchemyError: If the insert fails.

        Notes:
            Hash request options except do_reset together with source and settings
            digests. An existing job keeps its status and checkpoints.
        """
        options = request.model_dump(mode="json", exclude={"do_reset"})
        options["source_digest"] = self.source_digest(request.file_id)
        options["settings_digest"] = self.settings_digest()
        # Keep the same ID for general documents created before the type field existed.
        identity = options.copy()
        if request.document_type == DocumentKind.DOCUMENT:
            identity.pop("document_type")
        job_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        values = {
            "job_id": job_id, "file_id": request.file_id,
            "options": json.dumps(options), "updated": time.time(),
        }
        if self.url:
            values.update(project_id=self.controller.project_id, document_type=request.document_type.value)
            statement = postgres_insert(JobRecord).on_conflict_do_nothing(
                index_elements=[JobRecord.project_id, JobRecord.job_id],
            )
        else:
            statement = sqlite_insert(LocalJob).on_conflict_do_nothing(index_elements=[LocalJob.job_id])
        with self.sessions.begin() as db:
            db.execute(statement.values(**values))
        return job_id

    def get(self, job_id):
        """Read a job and deserialize its result when available.

        Args:
            job_id: Persistent job identifier.

        Returns:
            Validated job state with its latest checkpoint.

        Raises:
            FileNotFoundError: If the job is absent.
            SQLAlchemyError: If the query fails.
            ValidationError: If stored state or result data is invalid.
        """
        model = self.model
        with self.sessions() as db:
            row = db.get(model, self._key(job_id), options=[load_only(
                model.job_id, model.file_id, model.options, model.status,
                model.checkpoint, model.attempts, model.error, model.result,
            )])
            if row is None:
                raise FileNotFoundError(job_id)
            return ProcessingJob(
                job_id=row.job_id, file_id=row.file_id, status=row.status,
                checkpoint=row.checkpoint, attempts=row.attempts, error=row.error,
                document_type=json.loads(row.options).get("document_type", DocumentKind.DOCUMENT),
                result=ProcessingResult.model_validate_json(row.result) if row.result else None,
            )

    def retry(self, job_id):
        """Requeue a failed job and clear its error while retaining checkpoints.

        Args:
            job_id: Persistent job identifier.

        Returns:
            Current job state, including unchanged state for other statuses.

        Raises:
            FileNotFoundError: If the job is absent.
            SQLAlchemyError: If the update or lookup fails.
        """
        with self.sessions.begin() as db:
            db.execute(self._update(job_id).where(self.model.status == "failed").values(
                status="queued", error=None, updated=time.time(),
            ))
        return self.get(job_id)

    def run(self, job_id):
        # An OS-backed lock releases automatically if a worker exits mid-job.
        """Execute eligible work under a nonblocking per-job file lock.

        Args:
            job_id: Persistent job identifier.

        Raises:
            FileNotFoundError: If the job is absent.
            SQLAlchemyError: If the job lookup or state update fails.

        Notes:
            Return immediately if another worker holds the lock. Processing failures are
            recorded in the job state.
        """
        self.get(job_id)
        try:
            with FileLock(str(self.project / f".job-{job_id}.lock"), timeout=0):
                self._run_locked(job_id)
        except Timeout:
            return

    def _run_locked(self, job_id):
        """Claim and execute queued or interrupted work under the acquired lock.

        Args:
            job_id: Persistent job identifier.

        Raises:
            SQLAlchemyError: If the claim or failure update cannot be persisted.

        Notes:
            Increment attempts on claim. Check source and settings digests before
            reusing parsed and preprocessed checkpoints. Persist the final document and
            chunks or record processing_failed at the last successful checkpoint.
        """
        with self.sessions.begin() as db:
            claim = db.execute(
                self._update(job_id)
                .where(self.model.status.in_(("queued", "running")))
                .values(status="running", attempts=self.model.attempts + 1, updated=time.time())
            )
            if not claim.rowcount:
                return
            row = db.get(self.model, self._key(job_id))
        try:
            options = json.loads(row.options)
            file_id = row.file_id
            document_type = DocumentKind(options.get("document_type", "document"))
            if (options["source_digest"] != self.source_digest(file_id)
                    or options["settings_digest"] != self.settings_digest()):
                raise ValueError("Document or processing settings changed")
            if row.parsed:
                documents = [Document.model_validate(item) for item in json.loads(row.parsed)]
            else:
                documents = self.controller.get_file_content(file_id)
                if not documents:
                    raise ValueError("No documents")
                self.save(job_id, "parsed", json.dumps(jsonable_encoder(documents)))
            if row.preprocessed:
                preprocessed = PreprocessedDocument.model_validate_json(row.preprocessed)
            else:
                preprocessed = NLPPreprocessingPipeline(self.controller.app_settings).process(documents, file_id)
                preprocessed.document_type = document_type
                self.save(job_id, "preprocessed", preprocessed.model_dump_json())
            chunks = self.controller.process_file_content(
                documents, file_id, options["chunk_size"], options["overlap_size"],
                preprocessed=preprocessed, document_type=document_type,
            )
            result = ProcessingResult(document=preprocessed, chunks=jsonable_encoder(chunks))
            self.save(job_id, "completed", result.model_dump_json())
        except Exception as error:
            logger.error("Job failed job_id=%s error_type=%s", job_id, type(error).__name__)
            with self.sessions.begin() as db:
                db.execute(self._update(job_id).values(
                    status="failed", error="processing_failed", updated=time.time(),
                ))

    def save(self, job_id, stage, data):
        """Commit a serialized stage and advance the checkpoint.

        Args:
            job_id: Persistent job identifier.
            stage: One of parsed, preprocessed or completed.
            data: JSON payload for the stage.

        Raises:
            SQLAlchemyError: If the update fails.

        Notes:
            Completion also sets the job status. Unknown stage names trigger no update.
        """
        if stage not in {"parsed", "preprocessed", "completed"}:
            return
        values = {"checkpoint": stage, "updated": time.time()}
        if stage == "completed":
            values.update(status="completed", result=data)
        else:
            values[stage] = data
        with self.sessions.begin() as db:
            db.execute(self._update(job_id).values(**values))
