"""
ClipAI — FastAPI Backend
Phase 4: health check + URL validation + downloading + clip cutting.
"""

from contextlib import asynccontextmanager
import importlib.util
import logging
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

from validators.url_validator import validate_url
from services.downloader import download_video, check_ffmpeg, _get_js_runtimes
from services.uploader import save_uploaded_video, get_max_upload_mb
from services.highlight_detector import get_whisper_config
from services.caption_generator import get_ass_font_name
from services.cleanup import (
    get_cleanup_interval_seconds,
    get_clip_ttl_hours,
    get_source_ttl_hours,
    is_auto_cleanup_enabled,
    run_cleanup_if_due,
)
from services.clipper import (
    process_video,
    PROCESSED_DIR,
    DOWNLOADS_DIR,
    ffprobe_path,
    get_ffmpeg_preset,
    get_ffmpeg_threads,
    get_ffmpeg_timeout,
    get_video_details,
    validate_clip_request,
)
from services.task_manager import task_manager

logger = logging.getLogger(__name__)

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://ai-shorts-maker-rouge.vercel.app",
]


def get_cors_origins() -> List[str]:
    """
    Combines default local/Vercel origins with any comma-separated origins
    from the CORS_ORIGINS environment variable (ignoring empty entries).
    """
    origins: List[str] = list(DEFAULT_CORS_ORIGINS)
    raw = os.getenv("CORS_ORIGINS", "").strip()
    if raw:
        for item in raw.split(","):
            origin = item.strip().rstrip("/")
            if origin and origin != "*" and origin not in origins:
                origins.append(origin)
    return origins


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Runs initial TTL cleanup when enabled and stops periodic sweep on shutdown."""
    stop_event = threading.Event()
    cleanup_thread: Optional[threading.Thread] = None

    if is_auto_cleanup_enabled():
        run_cleanup_if_due(force=True)
        interval = get_cleanup_interval_seconds()

        def _cleanup_loop() -> None:
            while not stop_event.wait(interval):
                run_cleanup_if_due(force=False)

        cleanup_thread = threading.Thread(target=_cleanup_loop, daemon=True)
        cleanup_thread.start()

    try:
        yield
    finally:
        stop_event.set()
        if cleanup_thread and cleanup_thread.is_alive():
            cleanup_thread.join(timeout=1.0)


# ── App setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ClipAI Backend",
    description="Backend API for ClipAI — AI Shorts Maker",
    version="0.4.0",
    lifespan=lifespan,
)

# ── CORS ───────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    expose_headers=["Content-Range", "Accept-Ranges", "Content-Length", "Content-Type"],
)


# ── Request / Response models ──────────────────────────────────────────────────
class UrlRequest(BaseModel):
    url: str


class UrlResponse(BaseModel):
    valid: bool
    platform: Optional[str]
    url: str
    reason: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    message: str
    ffmpeg: str
    diagnostics: Dict[str, Any] = Field(default_factory=dict)


class DownloadRequest(BaseModel):
    url: str
    confirmed_permission: bool


class DownloadResponse(BaseModel):
    status: str
    filename: Optional[str] = None
    title: Optional[str] = None
    file_size: Optional[int] = None
    reason: Optional[str] = None


class UploadResponse(BaseModel):
    status: str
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


class ProcessRequest(BaseModel):
    filename: str = Field(
        ...,
        description="Filename of the downloaded video (from POST /download response).",
        examples=["My_Video_dQw4w9WgXcQ.mp4"],
    )
    clip_count: int = Field(
        default=3,
        ge=1,
        le=30,
        description="Number of clips to generate (1–30).",
    )
    clip_duration: int = Field(
        default=25,
        ge=20,
        le=30,
        description="Duration of each clip in seconds (20–30).",
    )
    detection_mode: str = Field(
        default="ai",
        description="Highlight detection mode: 'ai' (default) or 'even'.",
    )
    auto_captions: bool = Field(
        default=True,
        description="Whether to automatically generate and burn subtitles into the clips (default: True).",
    )


class ClipInfo(BaseModel):
    success: bool
    filename: Optional[str] = None
    duration: Optional[int] = None    # seconds
    file_size: Optional[int] = None   # bytes
    reason: Optional[str] = None


class ProcessResponse(BaseModel):
    status: str                        # "success" | "partial" | "error"
    clips: List[ClipInfo] = []
    reason: Optional[str] = None


class ProcessTaskResponse(BaseModel):
    task_id: str
    status: str                        # "queued"
    message: str
    filename: str
    clip_count: int
    clip_duration: int
    detection_mode: str = "ai"
    auto_captions: bool = True


class ProcessStatusResponse(BaseModel):
    task_id: str
    filename: str
    status: str                        # "queued" | "analyzing_highlights" | "processing" | "completed" | "failed"
    progress: int                      # 0 to 100 percentage
    current_clip: int
    total_clips: int
    completed_clips: int
    clips: List[ClipInfo] = []
    error: Optional[str] = None
    created_at: str
    updated_at: str


class VideoInfoResponse(BaseModel):
    filename: str
    is_supported: bool
    message: str
    duration: float
    duration_formatted: str
    width: int
    height: int
    recommended_clip_count: int
    min_clip_count: int
    max_clip_count: int


# ── Routes ─────────────────────────────────────────────────────────────────────

def _get_yt_dlp_version() -> Optional[str]:
    """Returns installed yt-dlp version string without importing heavy internals unnecessarily."""
    try:
        from yt_dlp import version as ydl_version
        return getattr(ydl_version, "__version__", None)
    except Exception:
        return None


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    """Returns backend status, FFmpeg availability, and safe non-sensitive runtime diagnostics."""
    ffmpeg_ok = check_ffmpeg()
    ffmpeg_status = "available" if ffmpeg_ok else "not found - clip processing disabled"
    runtimes = _get_js_runtimes()

    diagnostics: Dict[str, Any] = {
        "ffmpeg_available": ffmpeg_ok,
        "ffprobe_available": ffprobe_path() is not None,
        "yt_dlp_version": _get_yt_dlp_version(),
        "js_runtimes": sorted(runtimes.keys()),
        "curl_cffi_available": importlib.util.find_spec("curl_cffi") is not None,
        "max_upload_mb": get_max_upload_mb(),
        "whisper": get_whisper_config(),
        "ffmpeg_preset": get_ffmpeg_preset(),
        "ffmpeg_threads": get_ffmpeg_threads(),
        "ffmpeg_timeout_sec": get_ffmpeg_timeout(),
        "subtitle_font": get_ass_font_name(),
        "cleanup": {
            "enabled": is_auto_cleanup_enabled(),
            "source_ttl_hours": get_source_ttl_hours(),
            "clip_ttl_hours": get_clip_ttl_hours(),
        },
    }

    return HealthResponse(
        status="ok",
        message="ClipAI backend is running.",
        ffmpeg=ffmpeg_status,
        diagnostics=diagnostics,
    )


@app.post("/validate-url", response_model=UrlResponse, tags=["URL"])
def validate_video_url(body: UrlRequest):
    """Validates a YouTube or Instagram URL without accessing content."""
    if not body.url or not body.url.strip():
        raise HTTPException(status_code=422, detail="URL field is required.")
    result = validate_url(body.url)
    return UrlResponse(
        valid=result.valid,
        platform=result.platform,
        url=result.url,
        reason=result.reason,
    )


@app.post("/download", response_model=DownloadResponse, tags=["Download"])
def download_video_endpoint(body: DownloadRequest):
    """
    Downloads a publicly available YouTube video.
    - confirmed_permission must be true.
    - Max 500 MB. No login, no DRM bypass.
    """
    if not body.confirmed_permission:
        raise HTTPException(
            status_code=403,
            detail="You must confirm you have permission to download this video."
        )
    if not body.url or not body.url.strip():
        raise HTTPException(status_code=422, detail="URL field is required.")

    validation = validate_url(body.url)
    if not validation.valid:
        raise HTTPException(status_code=422, detail=validation.reason or "Invalid URL.")
    if validation.platform != "youtube":
        raise HTTPException(
            status_code=422,
            detail="Only YouTube video downloading is supported at this time."
        )

    result = download_video(validation.url)
    if not result.success:
        return DownloadResponse(status="error", reason=result.reason)

    return DownloadResponse(
        status="success",
        filename=result.filename,
        title=result.title,
        file_size=result.file_size,
    )


@app.post("/upload", response_model=UploadResponse, tags=["Upload"])
async def upload_video_endpoint(
    file: UploadFile = File(...),
    confirmed_permission: bool = Form(False),
):
    """
    Streams an uploaded MP4, MOV, or WebM video into backend/downloads/ for
    shared AI Highlight Detection, Auto Captions, and FFmpeg Shorts rendering.
    - confirmed_permission must be true (HTTP 403 otherwise).
    - Streams in 1 MB chunks up to MAX_UPLOAD_MB (default 150 MB; max 500 MB).
    - Validates signature, video stream, and minimum 20s duration via FFprobe.
    """
    if not confirmed_permission:
        await file.close()
        raise HTTPException(
            status_code=403,
            detail="You must confirm you own or have permission to upload and process this video.",
        )

    result = await save_uploaded_video(file)
    if not result.success:
        raise HTTPException(
            status_code=result.status_code,
            detail=result.reason or "Video upload failed.",
        )

    return UploadResponse(
        status="success",
        filename=result.filename,
        original_filename=result.original_filename,
        file_size=result.file_size,
        content_type=result.content_type,
        duration=result.duration,
        duration_formatted=result.duration_formatted,
        width=result.width,
        height=result.height,
        recommended_clip_count=result.recommended_clip_count,
        min_clip_count=result.min_clip_count,
        max_clip_count=result.max_clip_count,
    )


@app.post("/process", response_model=ProcessTaskResponse, tags=["Process"])
def process_video_endpoint(body: ProcessRequest):
    """
    Submits a video clipping job to the background queue and returns immediately.
    - Pre-flight validates file existence, duration, and non-overlapping timestamps.
    - Rejects invalid requests immediately with HTTP 422 before queuing.
    - Sequential queue: Only ONE FFmpeg job runs at a time; others wait in "queued" status.
    - Use GET /process-status/{task_id} to track live progress.
    """
    safe_name = Path(body.filename).name
    if safe_name != body.filename:
        raise HTTPException(
            status_code=422,
            detail="Invalid filename. Do not include directory paths."
        )

    # Pre-flight validation (file, duration, non-overlapping timestamps)
    is_valid, err_reason = validate_clip_request(
        filename=safe_name,
        clip_count=body.clip_count,
        clip_duration=body.clip_duration,
    )
    if not is_valid:
        raise HTTPException(status_code=422, detail=err_reason)

    if body.detection_mode not in ("ai", "even"):
        raise HTTPException(
            status_code=422,
            detail="Invalid detection_mode. Must be 'ai' or 'even'."
        )

    # Submit task to single-worker in-memory background queue
    task_id = task_manager.submit_task(
        filename=safe_name,
        clip_count=body.clip_count,
        clip_duration=body.clip_duration,
        processor_fn=process_video,
        detection_mode=body.detection_mode,
        auto_captions=body.auto_captions,
    )

    return ProcessTaskResponse(
        task_id=task_id,
        status="queued",
        message="Processing job queued. Only one FFmpeg job runs at a time. Track progress via GET /process-status/{task_id}.",
        filename=safe_name,
        clip_count=body.clip_count,
        clip_duration=body.clip_duration,
        detection_mode=body.detection_mode,
        auto_captions=body.auto_captions,
    )


@app.get("/process-status/{task_id}", response_model=ProcessStatusResponse, tags=["Process"])
def get_process_status_endpoint(task_id: str):
    """
    Returns live progress and results for a background video processing job.
    NOTE: All task states are kept in memory and are lost if the backend server restarts.
    """
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(
            status_code=404,
            detail=f"Task '{task_id}' not found. Either it never existed or the backend was restarted."
        )

    return ProcessStatusResponse(
        task_id=task["task_id"],
        filename=task["filename"],
        status=task["status"],
        progress=task["progress"],
        current_clip=task["current_clip"],
        total_clips=task["total_clips"],
        completed_clips=task["completed_clips"],
        clips=[ClipInfo(**c) for c in task["clips"]],
        error=task["error"],
        created_at=task["created_at"],
        updated_at=task["updated_at"],
    )


@app.get("/clips/{filename}", tags=["Process"])
def download_clip(filename: str, download: bool = False):
    """
    Serves a processed clip as an MP4 file.

    - Default (download=False): Streams the video inline with 'Content-Disposition: inline'
      and 'Accept-Ranges: bytes' for browser <video> player preview and duration detection.
    - download=True: Returns 'Content-Disposition: attachment' for direct file downloading.
    """
    # Reject path traversal
    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=422, detail="Invalid filename.")

    clip_path = PROCESSED_DIR / safe_name
    if not clip_path.exists() or not clip_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Clip '{safe_name}' not found. Run POST /process first."
        )

    disposition_type = "attachment" if download else "inline"

    return FileResponse(
        path=str(clip_path),
        media_type="video/mp4",
        filename=safe_name,
        content_disposition_type=disposition_type,
    )


@app.get("/video-info/{filename}", response_model=VideoInfoResponse, tags=["Video Info"])
def get_video_info_endpoint(filename: str):
    """
    Inspects a video from backend/downloads/ using FFprobe.
    Returns duration, resolution, and non-overlapping clip recommendations.
    """
    # Reject path traversal
    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=422, detail="Invalid filename format.")

    filepath = DOWNLOADS_DIR / safe_name
    if not filepath.exists() or not filepath.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Video '{safe_name}' not found in downloads/ folder."
        )

    try:
        info = get_video_details(filepath)
        return VideoInfoResponse(**info)
    except RuntimeError as re:
        raise HTTPException(status_code=500, detail=str(re))
    except Exception as e:
        raise HTTPException(
            status_code=422,
            detail=f"Could not read video metadata: {str(e)}"
        )



