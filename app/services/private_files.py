"""Private implementation files: payment receipts, material and progress evidence, product photos, complaint
attachments.

They are checked by content (not by the name or the browser's claimed type), stored under a random key in private
storage, and served only through short-lived signed links handed to the request's parties and the admin. The
original name is kept for display only, cleaned of paths and control characters.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import time
import unicodedata
import uuid

from app.core.config import Settings

# Content type → (largest size in bytes, extension).
ALLOWED: dict[str, tuple[int, str]] = {
    "image/jpeg": (15 << 20, "jpg"),
    "image/png": (15 << 20, "png"),
    "image/webp": (15 << 20, "webp"),
    "application/pdf": (20 << 20, "pdf"),
    "video/mp4": (100 << 20, "mp4"),
    "video/quicktime": (100 << 20, "mov"),
    "video/webm": (100 << 20, "webm"),
}


class FileRejected(ValueError):
    pass


def sniff(data: bytes) -> str | None:
    """The file's real type from its first bytes (None: not one we accept)."""
    head = data[:64]
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head.startswith(b"%PDF-"):
        return "application/pdf"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "video/webm"
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        return "video/quicktime" if brand == b"qt  " else "video/mp4"
    return None


def clean_name(name: str | None, ext: str) -> str:
    """A display name: no folders, no control or invisible characters, at most 120 characters, the real extension."""
    base = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    base = unicodedata.normalize("NFC", base)
    base = "".join(ch for ch in base if unicodedata.category(ch)[0] not in ("C",))  # control, format (incl. bidi overrides)
    base = re.sub(r"[<>:\"|?*]", "", base).strip(" .")
    stem = base.rsplit(".", 1)[0] if "." in base else base
    return f"{(stem or 'file')[:110]}.{ext}"


def check(data: bytes, filename: str | None) -> tuple[str, str]:
    """(content type, display name) of an acceptable file; FileRejected says why not."""
    if not data:
        raise FileRejected("The file is empty.")
    kind = sniff(data)
    if kind is None:
        raise FileRejected("Only JPG, PNG, WEBP, PDF, MP4, MOV and WEBM files can be attached.")
    limit, ext = ALLOWED[kind]
    if len(data) > limit:
        raise FileRejected(f"The file is larger than {limit >> 20} MB.")
    if kind == "application/pdf" and re.search(rb"/(JavaScript|JS|Launch|EmbeddedFile)\b", data[:2_000_000]):
        raise FileRejected("PDFs with scripts or embedded files cannot be attached.")
    return kind, clean_name(filename, ext)


def storage_key(task_id: str, content_type: str) -> str:
    return f"private/impl/{task_id}/{uuid.uuid4()}.{ALLOWED[content_type][1]}"


def _secret(settings: Settings) -> bytes:
    key = settings.admin_session_secret.get_secret_value() or settings.supabase_service_role_key.get_secret_value()
    if not key:
        raise RuntimeError("No signing secret (ADMIN_SESSION_SECRET or the service role key).")
    return hashlib.sha256(b"private-files." + key.encode()).digest()


def sign(file_id: str, settings: Settings, now: float | None = None) -> tuple[int, str]:
    expires = int((time.time() if now is None else now) + settings.private_link_minutes * 60)
    return expires, hmac.new(_secret(settings), f"{file_id}.{expires}".encode(), hashlib.sha256).hexdigest()


def link_valid(file_id: str, expires: int, signature: str, settings: Settings, now: float | None = None) -> bool:
    if expires < (time.time() if now is None else now):
        return False
    expected = hmac.new(_secret(settings), f"{file_id}.{expires}".encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)
