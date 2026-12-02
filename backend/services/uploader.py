"""
ClipAI — Streaming Video Upload Service
Safely streams user-uploaded MP4, MOV, and WebM videos into backend/downloads/
without loading large files into RAM.

Security & Validation:
- Accepts only .mp4, .mov, .webm extensions and compatible MIME types.
- Prevents path traversal and filename collisions (UUID-suffixed safe names).
- Streams uploads in 1 MB chunks to a unique temporary file.
- Enforces configurable MAX_UPLOAD_MB (default 150 MB for cloud; up to 500 MB locally).
- Validates container magic bytes and verifies a readable video stream via FFprobe.
- Rejects empty, corrupted, fake, audio-only, or too-short (< 20s) files.
- Always deletes temporary files on any failure or cancellation.
- Never overwrites existing files in backend/downloads/.
"""

import json
import logging
import os
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import UploadFile

from services.clipper import (
    DOWNLOADS_DIR,
    calculate_clip_recommendations,
    ffprobe_path,
    format_duration,
)

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
CHUNK_SIZE_BYTES = 1024 * 1024  # 1 MB streaming chunks
DEFAULT_MAX_UPLOAD_MB = 150
MAX_ALLOWED_UPLOAD_MB = 500
MIN_VIDEO_DURATION_SECONDS = 20.0

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".webm"}
ALLOWED_MIME_TYPES = {
    "video/mp4",
    "video/quicktime",
    "video/webm",
    "application/octet-stream",
    "",
}

# ISO Base Media (MP4 / QuickTime MOV) top-level box markers at bytes 4..8
_ISOBMFF_BOX_MARKERS = {
    b"ftyp",
    b"moov",
    b"mdat",
    b"wide",
    b"free",
    b"skip",
    b"pnot",
}
# Matroska / WebM EBML header magic bytes
_EBML_MAGIC = b"\x1a\x45\xdf\xa3"


@dataclass
class UploadResult:
    success: bool
    status_code: int = 200
    filename: Optional[str] = None
    original_filename: Optional[str] = None
    file_size: Optional[int] = None
    content_type: Optional[str] = None
    duration: Optional[float] = None
    duration_formatted: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    recommended_clip_count: Optional[int] = None
    min_clip_count: Optional[int] = None
    max_clip_count: Optional[int] = None
    reason: Optional[str] = None


def get_max_upload_mb() -> int:
    """
    Reads MAX_UPLOAD_MB from the environment, defaulting to 150 MB for cloud
    safety and capping at 500 MB for local development.
    """
    raw = os.getenv("MAX_UPLOAD_MB", "").strip()
    if not raw:
        return DEFAULT_MAX_UPLOAD_MB
    try:
        parsed = int(raw)
    except ValueError:
        logger.warning("Invalid MAX_UPLOAD_MB='%s'; using default %d MB.", raw, DEFAULT_MAX_UPLOAD_MB)
        return DEFAULT_MAX_UPLOAD_MB
    return min(MAX_ALLOWED_UPLOAD_MB, max(1, parsed))


def get_max_upload_bytes() -> int:
    """Returns the maximum allowed upload size in bytes."""
    return get_max_upload_mb() * 1024 * 1024


def validate_upload_filename_and_mime(
    raw_filename: Optional[str],
    content_type: Optional[str],
) -> tuple[bool, str, str]:
    """
    Validates raw filename (blocking path traversal), allowed extension,
    and declared MIME type.

    Returns:
        (is_valid, extension_or_empty, error_reason)
    """
    if not raw_filename or not raw_filename.strip():
        return False, "", "No filename provided."

    if "\x00" in raw_filename:
        return False, "", "Invalid filename."

    # Explicitly reject path traversal or directory components
    if "/" in raw_filename or "\\" in raw_filename or ".." in Path(raw_filename).parts:
        return False, "", "Invalid filename. Directory paths and traversal are not allowed."

    clean_name = Path(raw_filename).name
    if clean_name != raw_filename or clean_name in {".", ".."}:
        return False, "", "Invalid filename."

    ext = Path(clean_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return (
            False,
            "",
            f"Unsupported file type '{ext or 'unknown'}'. Please upload an MP4, MOV, or WebM video.",
        )

    normalized_mime = (content_type or "").split(";")[0].strip().lower()
    if normalized_mime not in ALLOWED_MIME_TYPES:
        return (
            False,
            "",
            f"Unsupported content type '{normalized_mime}'. Allowed video formats: MP4, MOV, WebM.",
        )

    return True, ext, ""


def validate_container_signature(header: bytes, ext: str) -> bool:
    """
    Validates the leading container bytes against the expected file extension.
    Prevents fake/renamed text, image, or executable files from passing.
    """
    if len(header) < 12:
        return False

    if ext in {".mp4", ".mov"}:
        return header[4:8] in _ISOBMFF_BOX_MARKERS

    if ext == ".webm":
        return header.startswith(_EBML_MAGIC)

    return False


def _build_unique_safe_filename(original_filename: str, ext: str) -> str:
    """
    Builds a collision-resistant, filesystem-safe filename in DOWNLOADS_DIR.
    Never overwrites existing files.
    """
    stem = Path(original_filename).stem
    clean = re.sub(r"[^\w\s-]", "", stem).strip()
    clean = re.sub(r"\s+", "_", clean)
    clean = clean.replace("..", "").strip("._-")
    if not clean:
        clean = "uploaded_video"
    base_stem = clean[:50]

    for _ in range(10):
        candidate = f"{base_stem}_{uuid.uuid4().hex[:8]}{ext}"
        if not (DOWNLOADS_DIR / candidate).exists():
            return candidate
    return f"{base_stem}_{uuid.uuid4().hex}{ext}"


def _probe_uploaded_video(filepath: Path, ext: str) -> Dict[str, Any]:
    """
    Validates container integrity, video stream presence, and duration via FFprobe.
    Raises RuntimeError if FFprobe is missing, or ValueError with user-friendly message
    if the file is corrupted, audio-only, mismatched container, or < 20s.
    """
    probe = ffprobe_path()
    if not probe:
        raise RuntimeError("FFprobe is not installed or not found on PATH.")

    proc = subprocess.run(
        [
            probe,
            "-v", "error",
            "-show_entries", "stream=codec_type,width,height,duration",
            "-show_entries", "format=format_name,duration",
            "-of", "json",
            str(filepath),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    if proc.returncode != 0:
        raise ValueError("Uploaded file appears corrupted or is not a readable video.")

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError("Could not parse video metadata from uploaded file.") from exc

    streams = data.get("streams") or []
    format_info = data.get("format") or {}
    format_name = str(format_info.get("format_name", "")).lower()

    # Ensure actual container matches claimed extension
    if ext in {".mp4", ".mov"} and not any(tok in format_name for tok in ("mp4", "mov")):
        raise ValueError(f"File contents do not match the {ext.upper()} video format.")
    if ext == ".webm" and not any(tok in format_name for tok in ("webm", "matroska")):
        raise ValueError("File contents do not match the WebM video format.")

    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    if not video_streams:
        raise ValueError("Uploaded file has no video stream (audio-only files are not supported).")

    primary_video = video_streams[0]
    width = int(primary_video.get("width") or 0)
    height = int(primary_video.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ValueError("Uploaded video stream has invalid dimensions.")

    raw_duration = format_info.get("duration") or primary_video.get("duration")
    if not raw_duration:
        raise ValueError("Could not determine video duration from uploaded file.")

    duration = float(raw_duration)
    if duration < MIN_VIDEO_DURATION_SECONDS:
        raise ValueError(
            f"Video is too short ({int(duration)}s). Minimum {int(MIN_VIDEO_DURATION_SECONDS)} seconds required for shorts."
        )

    rec = calculate_clip_recommendations(duration)
    if not rec["is_supported"]:
        raise ValueError(rec["message"])

    return {
        "duration": round(duration, 2),
        "duration_formatted": format_duration(duration),
        "width": width,
        "height": height,
        "recommended_clip_count": rec["recommended_clip_count"],
        "min_clip_count": rec["min_clip_count"],
        "max_clip_count": rec["max_clip_count"],
    }


async def save_uploaded_video(upload_file: UploadFile) -> UploadResult:
    """
    Streams an uploaded video file to a temporary path in 1 MB chunks, validates
    its size, signature, and FFprobe video stream, and moves it safely into
    backend/downloads/. Always removes temporary files in finally.
    """
    DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
    max_mb = get_max_upload_mb()
    max_bytes = max_mb * 1024 * 1024

    is_valid_meta, ext, err_reason = validate_upload_filename_and_mime(
        upload_file.filename,
        upload_file.content_type,
    )
    if not is_valid_meta:
        return UploadResult(success=False, status_code=422, reason=err_reason)

    original_name = Path(upload_file.filename).name
    temp_path = DOWNLOADS_DIR / f"_temp_upload_{uuid.uuid4().hex[:12]}{ext}"

    total_bytes = 0
    header_bytes = bytearray()
    signature_checked = False

    try:
        with open(temp_path, "wb") as out_fh:
            while True:
                chunk = await upload_file.read(CHUNK_SIZE_BYTES)
                if not chunk:
                    break

                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    logger.warning(
                        "Rejected oversized upload '%s' (> %d MB).",
                        original_name, max_mb,
                    )
                    return UploadResult(
                        success=False,
                        status_code=413,
                        reason=f"Uploaded video exceeds the {max_mb} MB size limit.",
                    )

                if len(header_bytes) < 64:
                    needed = 64 - len(header_bytes)
                    header_bytes.extend(chunk[:needed])

                if not signature_checked and len(header_bytes) >= 12:
                    signature_checked = True
                    if not validate_container_signature(bytes(header_bytes), ext):
                        logger.warning("Rejected file with invalid container signature: %s", original_name)
                        return UploadResult(
                            success=False,
                            status_code=422,
                            reason=f"Invalid {ext.upper()} file header. Please upload a genuine MP4, MOV, or WebM video.",
                        )

                out_fh.write(chunk)

        if total_bytes == 0:
            return UploadResult(
                success=False,
                status_code=422,
                reason="Uploaded file is empty.",
            )

        if not signature_checked and not validate_container_signature(bytes(header_bytes), ext):
            return UploadResult(
                success=False,
                status_code=422,
                reason=f"Invalid or incomplete {ext.upper()} file header.",
            )

        # Verify stream integrity and duration using FFprobe
        try:
            meta = _probe_uploaded_video(temp_path, ext)
        except RuntimeError as runtime_err:
            return UploadResult(success=False, status_code=500, reason=str(runtime_err))
        except ValueError as val_err:
            return UploadResult(success=False, status_code=422, reason=str(val_err))

        final_name = _build_unique_safe_filename(original_name, ext)
        final_path = DOWNLOADS_DIR / final_name

        if final_path.exists():
            return UploadResult(
                success=False,
                status_code=409,
                reason="Destination filename collision. Please try uploading again.",
            )

        shutil.move(str(temp_path), str(final_path))
        logger.info(
            "Saved uploaded video '%s' as '%s' (%d MB, %.1fs, %dx%d).",
            original_name,
            final_name,
            total_bytes // (1024 * 1024),
            meta["duration"],
            meta["width"],
            meta["height"],
        )

        return UploadResult(
            success=True,
            status_code=200,
            filename=final_name,
            original_filename=original_name,
            file_size=total_bytes,
            content_type=(upload_file.content_type or "").split(";")[0].strip().lower() or None,
            duration=meta["duration"],
            duration_formatted=meta["duration_formatted"],
            width=meta["width"],
            height=meta["height"],
            recommended_clip_count=meta["recommended_clip_count"],
            min_clip_count=meta["min_clip_count"],
            max_clip_count=meta["max_clip_count"],
        )

    except Exception as exc:
        logger.error("Unexpected error during upload of '%s': %s", original_name, exc, exc_info=True)
        return UploadResult(
            success=False,
            status_code=500,
            reason="Upload failed unexpectedly while saving the video.",
        )

    finally:
        try:
            await upload_file.close()
        except Exception:
            pass
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception as clean_err:
                logger.warning("Could not delete temp upload file %s: %s", temp_path, clean_err)
