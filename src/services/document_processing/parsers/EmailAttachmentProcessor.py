import logging
from collections.abc import Callable
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from langchain_core.documents import Document

from ..ParserFactory import get_parser
from ..UploadValidation import validate_payload
from .EmailParser import open_eml, open_msg


logger = logging.getLogger(f"docnexus.{__name__}")


def load_email_with_attachments(
    file_path: str,
    validate_file: Callable[[str | None, int], tuple[bool, str]],
) -> list[Document]:
    """Parse an email and recursively process its supported attachments.

    Args:
        file_path: Path to an EML or Outlook MSG message.
        validate_file: Callable receiving the reported MIME type and byte length and
            returning an acceptance flag and signal.

    Returns:
        A list beginning with the root message, followed by parsed attachments with
        linked document identifiers and attachment statuses.

    Raises:
        OSError: If the root message cannot be opened.

    Notes:
        Attachments are staged in temporary directories. Individual attachment failures
        are recorded on the parent message and processing continues.
    """
    return _load_email(file_path, file_path, validate_file)


def _load_email(
    file_path: str,
    source: str,
    validate_file: Callable[[str | None, int], tuple[bool, str]],
) -> list[Document]:
    """Parse a message and link its attachment records to a logical source.

    Dispatch by suffix and recurse into EML and MSG attachments. A generated identifier
    based on attachment position replaces the temporary source path in returned
    metadata.

    Args:
        file_path: On-disk path to the message being parsed.
        source: Logical source identifier, including attachment ancestry for nested
            messages.
        validate_file: Callable returning an acceptance flag and signal for a MIME type
            and payload length.

    Returns:
        The message followed by successfully parsed attachments and descendants.

    Raises:
        OSError: If the current message cannot be opened. A parent invocation records
            failures for nested messages.
    """
    open_email = open_eml if Path(file_path).suffix.lower() == ".eml" else open_msg
    email_id = Path(source).name
    with open_email(file_path) as (email, attachments):
        email.metadata.update(source=source, document_id=source)
        documents = [email]

        for index, attachment in enumerate(attachments, start=1):
            entry = email.metadata["attachments"][index - 1]
            extension = PureWindowsPath(attachment.filename or "").suffix.lower()
            if not extension and attachment.content_type == "message/rfc822":
                extension = ".eml"

            try:
                data = attachment.read_bytes()
                if data is None:
                    entry["status"] = "attachment_content_unavailable"
                    logger.warning("Email attachment has no payload email_id=%r attachment=%d", email_id, index)
                    continue

                accepted, signal = validate_file(attachment.content_type, len(data))
                if not accepted:
                    entry["status"] = signal
                    logger.warning(
                        "Email attachment rejected email_id=%r attachment=%d reason=%s",
                        email_id, index, signal,
                    )
                    continue

                attachment_id = f"{source}#attachment-{index}"
                with TemporaryDirectory(prefix="docnexus-attachment-") as directory:
                    path = Path(directory, f"attachment{extension}")
                    parser = get_parser(str(path))
                    if parser is None:
                        entry["status"] = "file_type_not_supported"
                        logger.warning(
                            "Email attachment has no registered parser email_id=%r attachment=%d",
                            email_id, index,
                        )
                        continue

                    path.write_bytes(data)
                    validate_payload(path, attachment.content_type)
                    if extension in {".eml", ".msg"}:
                        parsed = _load_email(str(path), attachment_id, validate_file)
                        linked = parsed[:1]
                    else:
                        parsed = parser.load()
                        linked = parsed
                if not linked:
                    entry["status"] = "processing_failed"
                    logger.warning(
                        "Email attachment produced no documents email_id=%r attachment=%d",
                        email_id, index,
                    )
                    continue

                for document in linked:
                    document.metadata.update(
                        source=attachment_id,
                        document_id=attachment_id,
                        parent_document_id=source,
                        attachment_filename=attachment.filename,
                        attachment_content_type=attachment.content_type,
                    )
                entry.update(document_id=attachment_id, status="processing_success")
                documents.extend(parsed)
            except Exception:
                logger.warning(
                    "Email attachment failed email_id=%r attachment=%d",
                    email_id, index, exc_info=True,
                )
                entry["status"] = "processing_failed"

    logger.debug(
        "Email parsed email_id=%r format=%s attachments=%d documents=%d",
        email_id, email.metadata["format"], len(attachments), len(documents),
    )
    return documents
