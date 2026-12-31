"""SQLAlchemy storage for validated uploads and original bytes in PostgreSQL."""

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from models.database.connection import postgres_sessions
from models.database.models import DocumentFile, DocumentRecord


def store_upload(url, project_id, staged, file_id, filename, mime, size, digest):
    """Insert metadata and bytes atomically or reuse a concurrent upload of the same file."""
    sessions = postgres_sessions(url)
    with sessions.begin() as db:
        statement = (
            insert(DocumentRecord)
            .values(
                project_id=project_id, file_id=file_id, filename=filename,
                content_type=mime, size=size, sha256=digest,
            )
            .on_conflict_do_nothing(index_elements=[DocumentRecord.project_id, DocumentRecord.sha256])
            .returning(DocumentRecord.file_id)
        )
        inserted = db.scalar(statement)
        if inserted is None:
            prior = db.scalars(select(DocumentRecord.file_id).where(
                DocumentRecord.project_id == project_id, DocumentRecord.sha256 == digest,
            )).one()
            return {"file_id": prior, "sha256": digest}, True
        db.add(DocumentFile(project_id=project_id, file_id=file_id, content=staged.read_bytes()))
        return {"file_id": inserted, "sha256": digest}, False


def metadata(url, project_id, file_id):
    """Return public catalog fields without loading original file bytes."""
    with postgres_sessions(url)() as db:
        record = db.get(DocumentRecord, (project_id, file_id))
        if record is None:
            return None
        return {
            "file_id": record.file_id, "filename": record.filename,
            "content_type": record.content_type, "size": record.size,
            "sha256": record.sha256, "stored_at": record.stored_at,
        }


def read_upload(url, project_id, file_id):
    """Return the original bytes or raise FileNotFoundError for an absent upload."""
    with postgres_sessions(url)() as db:
        stored = db.get(DocumentFile, (project_id, file_id))
        if stored is None:
            raise FileNotFoundError(file_id)
        return stored.content
