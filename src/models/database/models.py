"""Database models for the shared PostgreSQL catalog and per-project SQLite files."""

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Double,
    ForeignKeyConstraint,
    LargeBinary,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from models.enums.DocumentKind import DocumentKind


class Base(DeclarativeBase):
    """PostgreSQL schema shared by every project."""


class LocalBase(DeclarativeBase):
    """SQLite schema for the existing project-local files."""


class UploadFields:
    """Metadata common to both catalogs, excluding the binary payload."""

    file_id: Mapped[str] = mapped_column(Text, primary_key=True)
    sha256: Mapped[str] = mapped_column(Text)
    filename: Mapped[str] = mapped_column(Text)
    content_type: Mapped[str] = mapped_column(Text)
    size: Mapped[int] = mapped_column(BigInteger)


class DocumentRecord(UploadFields, Base):
    """A validated upload identified by its project and server-issued file ID."""

    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("project_id", "sha256"),
        CheckConstraint("size > 0", name="ck_document_size"),
    )

    project_id: Mapped[str] = mapped_column(Text, primary_key=True)
    stored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DocumentFile(Base):
    """Original bytes kept in a separate table so catalog reads stay small."""

    __tablename__ = "document_files"
    __table_args__ = (
        ForeignKeyConstraint(["project_id", "file_id"], ["documents.project_id", "documents.file_id"]),
    )

    project_id: Mapped[str] = mapped_column(Text, primary_key=True)
    file_id: Mapped[str] = mapped_column(Text, primary_key=True)
    content: Mapped[bytes] = mapped_column(LargeBinary)


class LocalDocument(UploadFields, LocalBase):
    """A local upload whose source is stored on disk."""

    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("sha256"),)

    stored_at: Mapped[str] = mapped_column(Text)
    relative_path: Mapped[str] = mapped_column(Text)


class JobFields:
    """Shared job checkpoints and serialized evidence compatible with existing records."""

    job_id: Mapped[str] = mapped_column(Text, primary_key=True)
    file_id: Mapped[str] = mapped_column(Text)
    options: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, server_default="queued")
    checkpoint: Mapped[str] = mapped_column(Text, server_default="pending")
    attempts: Mapped[int] = mapped_column(server_default="0")
    error: Mapped[str | None] = mapped_column(Text)
    parsed: Mapped[str | None] = mapped_column(Text)
    preprocessed: Mapped[str | None] = mapped_column(Text)
    result: Mapped[str | None] = mapped_column(Text)
    updated: Mapped[float] = mapped_column(Double)


class JobRecord(JobFields, Base):
    """A processing run tied to an upload in the same project."""

    __tablename__ = "jobs"
    __table_args__ = (
        ForeignKeyConstraint(["project_id", "file_id"], ["documents.project_id", "documents.file_id"]),
        CheckConstraint(
            "document_type IN (" + ", ".join(f"'{kind.value}'" for kind in DocumentKind) + ")",
            name="ck_job_document_type",
        ),
        CheckConstraint("status IN ('queued', 'running', 'completed', 'failed')", name="ck_job_status"),
        CheckConstraint(
            "checkpoint IN ('pending', 'parsed', 'preprocessed', 'completed')",
            name="ck_job_checkpoint",
        ),
        CheckConstraint("attempts >= 0", name="ck_job_attempts"),
    )

    project_id: Mapped[str] = mapped_column(Text, primary_key=True)
    document_type: Mapped[str] = mapped_column(Text)


class LocalJob(JobFields, LocalBase):
    """Processing run in a project-local SQLite database."""

    __tablename__ = "jobs"
