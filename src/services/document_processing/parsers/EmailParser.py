import mimetypes
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from functools import partial
from pathlib import PureWindowsPath

import extract_msg
from bs4 import BeautifulSoup
from extract_msg.attachments import EmbeddedMsgAttachment
from langchain_core.documents import Document


@dataclass(frozen=True)
class EmailAttachment:
    filename: str | None
    content_type: str | None
    read_bytes: Callable[[], bytes | None]

    def metadata(self) -> dict:
        return {"filename": self.filename, "content_type": self.content_type}


def _html_body(html: str | bytes) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for element in soup(["script", "style", "noscript"]):
        element.decompose()
    return soup.get_text(separator="\n", strip=True)


def _eml_parts(message, body):
    implicit_attachments = {id(part) for part in message.iter_attachments()}
    for part in message.iter_parts():
        if part is body:
            continue
        if part.get_filename() or part.get_content_disposition() == "attachment":
            yield part
        elif part.get_content_maintype() == "multipart":
            yield from _eml_parts(part, body)
        elif id(part) in implicit_attachments:
            yield part


def _eml_attachment_bytes(part) -> bytes | None:
    payload = part.get_payload(decode=True)
    if payload is not None:
        return payload
    if part.get_content_type() == "message/rfc822" and part.is_multipart():
        return part.get_payload(0).as_bytes(policy=policy.SMTP)
    if part.get_content_maintype() == "multipart":
        return part.as_bytes(policy=policy.SMTP)
    return None


def load_eml(file_path: str) -> list[Document]:
    with open_eml(file_path) as (document, _):
        return [document]


@contextmanager
def open_eml(file_path: str):
    with open(file_path, "rb") as file:
        message = BytesParser(policy=policy.default).parse(file)

    body = message.get_body(preferencelist=("plain", "html"))
    body_type = body.get_content_type() if body is not None else None
    text = ""
    if body is not None:
        try:
            text = body.get_content()
        except LookupError:
            text = body.get_payload(decode=True).decode("utf-8", errors="replace")
        if body_type == "text/html":
            text = _html_body(text)

    attachments = [
        EmailAttachment(
            part.get_filename(),
            part.get_content_type(),
            partial(_eml_attachment_bytes, part),
        )
        for part in _eml_parts(message, body)
    ]
    document = Document(
        page_content=text,
        metadata={
            "source": file_path,
            "format": "eml",
            "subject": str(message.get("Subject", "")),
            "sender": str(message.get("From", "")),
            "recipient": str(message.get("To", "")),
            "date": str(message.get("Date", "")),
            "message_id": str(message.get("Message-ID", "")),
            "content_type": message.get_content_type(),
            "body_content_type": body_type,
            "attachments": [attachment.metadata() for attachment in attachments],
        },
    )
    yield document, attachments


def _msg_attachment_bytes(attachment) -> bytes | None:
    data = getattr(attachment, "data", None)
    return data if isinstance(data, bytes) else None


def _msg_attachment(attachment) -> EmailAttachment:
    filename = attachment.longFilename or attachment.shortFilename
    if isinstance(attachment, EmbeddedMsgAttachment):
        if PureWindowsPath(filename or "").suffix.lower() != ".msg":
            filename = f"{filename or 'attached-message'}.msg"
        return EmailAttachment(filename, "application/vnd.ms-outlook", attachment.data.exportBytes)

    content_type = getattr(attachment, "mimetype", None)
    if not content_type and filename:
        content_type = mimetypes.guess_type(filename)[0]
    return EmailAttachment(filename, content_type, partial(_msg_attachment_bytes, attachment))


def load_msg(file_path: str) -> list[Document]:
    with open_msg(file_path) as (document, _):
        return [document]


@contextmanager
def open_msg(file_path: str):
    with extract_msg.openMsg(file_path) as message:
        text = message.body or ""
        body_type = "text/plain" if text else None
        if not text and message.htmlBody:
            text = _html_body(message.htmlBody)
            body_type = "text/html"

        attachments = [_msg_attachment(attachment) for attachment in message.attachments]
        document = Document(
            page_content=text,
            metadata={
                "source": file_path,
                "format": "msg",
                "subject": message.subject,
                "sender": message.sender,
                "recipient": message.to,
                "date": str(message.date) if message.date is not None else None,
                "content_type": "application/vnd.ms-outlook",
                "body_content_type": body_type,
                "attachments": [attachment.metadata() for attachment in attachments],
            },
        )
        yield document, attachments
