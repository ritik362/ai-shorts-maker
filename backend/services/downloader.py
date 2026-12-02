"""
ClipAI — Downloader Service
Downloads publicly available YouTube videos using yt-dlp.

Rules:
- Only public YouTube URLs accepted (validated before calling).
- User must confirm they have permission to download.
- Max file size: 500 MB.
- Isolated temporary directory per download job to prevent Windows file locking ([WinError 32]).
- Single fragment download on Windows (concurrent_fragment_downloads = 1).
- Per-video thread-safe lock with double-checked caching to prevent duplicate downloads.
- Reuses verified, complete, non-empty videos without re-downloading.
- Never overwrites or deletes existing valid completed videos.
- No cookies, no passwords, no login details requested, no DRM bypass.
"""

import copy
import os
import re
import sys
import sysconfig
import time
import uuid
import shutil
import logging
import importlib.util
import threading
import subprocess
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, List, Any

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
DOWNLOADS_DIR = Path(__file__).parent.parent / "downloads"
MAX_FILESIZE_BYTES = 500 * 1024 * 1024   # 500 MB hard limit
DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)

PRIMARY_PLAYER_CLIENTS = ["default"]
FALLBACK_PLAYER_CLIENTS = ["tv", "android_vr", "web_embedded", "mweb", "ios"]
DEFAULT_REMOTE_COMPONENTS = {"ejs:github"}
DEFAULT_MAX_VIDEO_HEIGHT = 1080
HEIGHT_FALLBACK_CAPS = (720, 480, 360)

# ── Thread-Safe Per-Video Locks ───────────────────────────────────────────────
_video_locks_guard = threading.Lock()
_video_locks: Dict[str, threading.Lock] = {}


def _get_video_lock(video_id: str) -> threading.Lock:
    """Returns a dedicated thread-safe lock for a specific video ID."""
    with _video_locks_guard:
        if video_id not in _video_locks:
            _video_locks[video_id] = threading.Lock()
        return _video_locks[video_id]


# ── FFmpeg availability check ─────────────────────────────────────────────────
def check_ffmpeg() -> bool:
    """Returns True if ffmpeg is on PATH."""
    return shutil.which("ffmpeg") is not None


# ── Safe filename helper ───────────────────────────────────────────────────────
def safe_filename(title: str, video_id: str) -> str:
    """
    Builds a filesystem-safe filename from the video title + unique video_id.
    - Removes special/unsafe characters.
    - Collapses whitespace to underscores.
    - Caps at 60 chars before the ID suffix.
    - Guarantees uniqueness via video_id.
    """
    clean = re.sub(r"[^\w\s-]", "", title or "video").strip()
    clean = re.sub(r"\s+", "_", clean)
    clean = clean.replace("..", "").strip("._-")
    if not clean:
        clean = "video"
    return f"{clean[:60]}_{video_id}.mp4"


# ── Result dataclass ───────────────────────────────────────────────────────────
@dataclass
class DownloadResult:
    success: bool
    filename: Optional[str] = None
    title: Optional[str] = None
    file_size: Optional[int] = None   # bytes
    reason: Optional[str] = None


# ── Video Integrity & Cache Verification ──────────────────────────────────────
def _is_valid_video_file(filepath: Path) -> bool:
    """
    Verifies that a video file exists, is non-empty, and has a readable stream.
    """
    if not filepath.exists() or not filepath.is_file():
        return False

    try:
        size = filepath.stat().st_size
        if size <= 0:
            return False
    except OSError:
        return False

    probe = shutil.which("ffprobe")
    if probe:
        try:
            res = subprocess.run(
                [
                    probe,
                    "-v", "error",
                    "-select_streams", "v:0",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    str(filepath),
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if res.returncode == 0:
                dur = float(res.stdout.strip())
                return dur > 0
            return False
        except Exception:
            return False

    # Fallback if ffprobe is not installed
    return size > 1024 * 1024


def find_completed_video(video_id: str) -> Optional[Path]:
    """
    Searches DOWNLOADS_DIR for any valid, complete, non-empty video matching video_id.
    Never checks temporary directories.
    """
    if not video_id:
        return None

    # Matches *_{video_id}.mp4 or {video_id}.mp4
    candidates = list(DOWNLOADS_DIR.glob(f"*_{video_id}.mp4")) + list(DOWNLOADS_DIR.glob(f"{video_id}.mp4"))
    for candidate in candidates:
        if candidate.is_file() and not candidate.name.startswith("_temp_"):
            if _is_valid_video_file(candidate):
                return candidate
    return None


# ── Video ID Extractor helper ─────────────────────────────────────────────────
def extract_video_id(url: str) -> Optional[str]:
    """
    Extracts an 11-character YouTube video ID directly from the URL string.
    Works for watch?v=, youtu.be/, shorts/, embed/, etc.
    """
    patterns = [
        r"(?:v=|\/v\/|youtu\.be\/|\/embed\/|\/shorts\/)([\w-]{11})",
        r"^([\w-]{11})$",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


# ── Structured yt-dlp Logger ──────────────────────────────────────────────────
class _YtDlpLogger:
    """
    Captures yt-dlp debug, warning, and error messages so Render/server logs show
    the real per-client extraction diagnostics instead of hiding them.
    """
    def __init__(self, max_entries: int = 30):
        self.warnings: List[str] = []
        self.errors: List[str] = []
        self._max_entries = max_entries

    def debug(self, msg: str) -> None:
        if msg and ("[jsc" in msg or "player api" in msg.lower() or "impersonat" in msg.lower()):
            logger.debug("[yt-dlp] %s", msg)

    def info(self, msg: str) -> None:
        if msg:
            logger.info("[yt-dlp] %s", msg)

    def warning(self, msg: str) -> None:
        if msg:
            if len(self.warnings) < self._max_entries:
                self.warnings.append(msg)
            logger.warning("[yt-dlp] %s", msg)

    def error(self, msg: str) -> None:
        if msg:
            if len(self.errors) < self._max_entries:
                self.errors.append(msg)
            logger.error("[yt-dlp] %s", msg)

    def combined_messages(self) -> List[str]:
        return self.warnings + self.errors


# ── Player Client & JS Runtime Configuration ──────────────────────────────────
def _find_js_runtime(name: str) -> Optional[str]:
    """
    Locates a JavaScript runtime executable (`deno` or `node`) on PATH or inside
    the active Python environment's Scripts/bin directory.
    """
    found = shutil.which(name)
    if found:
        return found

    exe_name = f"{name}.exe" if os.name == "nt" else name
    candidate_dirs = []
    scripts_dir = sysconfig.get_path("scripts")
    if scripts_dir:
        candidate_dirs.append(Path(scripts_dir))
    candidate_dirs.append(Path(sys.executable).resolve().parent)

    for directory in candidate_dirs:
        candidate = directory / exe_name
        if candidate.is_file():
            return str(candidate)
    return None


def _get_js_runtimes() -> Dict[str, Any]:
    """
    Detects installed JavaScript runtimes (Deno, Node.js) on the system.
    Only registers runtimes that actually exist on disk so yt-dlp never gets
    misleading dummy runtime entries when neither binary is installed.
    """
    runtimes: Dict[str, Any] = {}
    deno_path = _find_js_runtime("deno")
    if deno_path:
        runtimes["deno"] = {"path": deno_path}

    node_path = _find_js_runtime("node")
    if node_path:
        runtimes["node"] = {"path": node_path}

    if not runtimes:
        logger.warning(
            "No JavaScript runtime (deno or node) detected on PATH or venv Scripts; "
            "JS-based YouTube challenge solving may be limited."
        )
    return runtimes


def _get_impersonate_target() -> Optional[Any]:
    """
    Returns an ImpersonateTarget('chrome') when curl_cffi is installed so yt-dlp
    can optionally impersonate a browser TLS fingerprint during retries.
    Returns None safely when curl_cffi is not installed.
    """
    if importlib.util.find_spec("curl_cffi") is None:
        return None
    try:
        from yt_dlp.networking.impersonate import ImpersonateTarget
        return ImpersonateTarget.from_str("chrome")
    except Exception as exc:
        logger.debug("Could not initialize impersonate target: %s", exc)
        return None


def _get_base_ydl_opts(
    extra_extractor_clients: Optional[List[str]] = None,
    ydl_logger: Optional[_YtDlpLogger] = None,
    use_impersonate: bool = False,
) -> Dict[str, Any]:
    """
    Builds the base yt-dlp configuration for reliable public YouTube extraction:
    - Forces IPv4 (0.0.0.0) to avoid dynamic/flagged IPv6 ranges that trigger bot checks.
    - Registers detected local JS runtimes (Deno/Node) + EJS remote components.
    - Uses yt-dlp's curated 'default' clients on primary attempt, or explicit fallback clients.
    - Attaches structured logger so per-client warnings surface in server logs.
    - Safely attaches browser TLS impersonation on retries only when curl_cffi is installed.
    """
    clients = extra_extractor_clients or list(PRIMARY_PLAYER_CLIENTS)
    js_runtimes = _get_js_runtimes()

    opts: Dict[str, Any] = {
        "source_address": "0.0.0.0",  # Forces IPv4
        "js_runtimes": js_runtimes,
        "extractor_args": {
            "youtube": {
                "player_client": clients,
            }
        },
    }
    if js_runtimes:
        opts["remote_components"] = set(DEFAULT_REMOTE_COMPONENTS)
    if ydl_logger is not None:
        opts["logger"] = ydl_logger
    if use_impersonate:
        target = _get_impersonate_target()
        if target is not None:
            opts["impersonate"] = target
    return opts


# ── Granular Error Classification ─────────────────────────────────────────────
def classify_youtube_error(
    exc: Exception,
    ydl_warnings: Optional[List[str]] = None,
) -> str:
    """
    Classifies yt-dlp exceptions (and captured per-client warnings) into user-friendly,
    specific error messages without misclassifying bot checks, IP blocks, or network
    issues as private videos.
    """
    error_msg = str(exc)
    diagnostics = " ".join(ydl_warnings) if ydl_warnings else ""
    combined_lower = f"{error_msg} {diagnostics}".lower()

    # 1. Bot verification / CAPTCHA
    if (
        "sign in to confirm you're not a bot" in combined_lower
        or "sign in to confirm you’re not a bot" in combined_lower
        or "confirm you're not a bot" in combined_lower
        or "confirm you’re not a bot" in combined_lower
        or "playercaptchaviewmodel" in combined_lower
        or "captcha challenge" in combined_lower
    ):
        return (
            "YouTube is currently requesting bot verification for this video. "
            "Please wait a few moments and try again."
        )

    # 2. Private video
    if (
        "private video" in combined_lower
        or "this video is private" in combined_lower
        or "video is private" in combined_lower
    ):
        return "This video is private. Only publicly accessible videos can be processed."

    # 3. Login required / Age-restricted / Members-only
    if (
        "sign in to confirm your age" in combined_lower
        or "age-restricted" in combined_lower
        or "members-only" in combined_lower
        or "join this channel" in combined_lower
        or "requires payment" in combined_lower
        or "sign in" in combined_lower
    ):
        return (
            "This video requires signing in (e.g. age-restricted or members-only). "
            "Only publicly accessible videos can be processed."
        )

    # 4. Geo-restricted
    if (
        "not made this video available in your country" in combined_lower
        or "not available in your country" in combined_lower
        or "geo_restricted" in combined_lower
        or "geo-restricted" in combined_lower
        or "georestricted" in combined_lower
    ):
        return "This video is not available in your region due to geographic restrictions."

    # 5. Unavailable / Removed / Terminated / Deleted
    if (
        "video unavailable" in combined_lower
        or "this video is not available" in combined_lower
        or "has been removed" in combined_lower
        or "account associated with this video has been terminated" in combined_lower
        or "copyright claim" in combined_lower
        or "deleted" in combined_lower
        or "unavailable" in combined_lower
    ):
        return "This video is unavailable, deleted, or removed."

    # 6. Rate-limited / HTTP 429
    if (
        "http error 429" in combined_lower
        or "429: too many requests" in combined_lower
        or "too many requests" in combined_lower
        or "rate-limited" in combined_lower
        or "this content isn't available, try again later" in combined_lower
    ):
        return "YouTube request rate limit reached (HTTP 429). Please wait a few moments and try again."

    # 7. Access forbidden / HTTP 403
    if (
        "http error 403" in combined_lower
        or "403: forbidden" in combined_lower
        or "403 forbidden" in combined_lower
    ):
        return (
            "YouTube denied access (HTTP 403 Forbidden). The video may be restricted "
            "or YouTube may be blocking requests from this server."
        )

    # 8. File size limit
    if (
        "file is larger than max-filesize" in combined_lower
        or "larger than max-filesize" in combined_lower
    ):
        return f"Video exceeds the {MAX_FILESIZE_BYTES // (1024 * 1024)} MB size limit."

    # 9. Network connection / DNS / Timeout errors
    if (
        "getaddrinfo failed" in combined_lower
        or "winerror 10060" in combined_lower
        or "timed out" in combined_lower
        or "timeout" in combined_lower
        or "connection refused" in combined_lower
        or "connection reset" in combined_lower
        or "remotedisconnected" in combined_lower
        or "network is unreachable" in combined_lower
        or "failed to establish a new connection" in combined_lower
    ):
        return "Network error connecting to YouTube. Please check your internet connection."

    # 10. Datacenter IP block or player response extraction failure
    if (
        "all player responses are invalid" in combined_lower
        or "your ip is likely being blocked by youtube" in combined_lower
    ):
        return (
            "YouTube blocked player extraction from this server's IP address. "
            "Please try again later or run ClipAI locally."
        )

    if "failed to extract any player response" in combined_lower:
        return (
            "YouTube did not return a playable response for this video "
            "(the server IP may be restricted or extraction clients were blocked)."
        )

    # 11. Generic clean fallback
    clean_err = re.sub(r"[^\w\s:.-]", "", error_msg)[:120].strip()
    return f"Download failed: {clean_err}" if clean_err else "Download failed due to an unexpected error."


def _is_non_retryable_error(
    exc: Exception,
    ydl_messages: Optional[List[str]] = None,
) -> bool:
    """
    Returns True for errors that must NOT trigger fallback-client retries
    (confirmed HTTP 429 rate-limits, HTTP 403 forbidden/blocks, bot checks,
    private/age-gated/geo-restricted/unavailable videos, and file size limits).
    Ordinary temporary network errors return False so retries remain enabled.
    """
    diagnostics = " ".join(ydl_messages) if ydl_messages else ""
    combined_lower = f"{exc} {diagnostics}".lower()

    non_retryable_markers = (
        "http error 429",
        "429: too many requests",
        "too many requests",
        "rate-limited",
        "this content isn't available, try again later",
        "http error 403",
        "403: forbidden",
        "403 forbidden",
        "all player responses are invalid",
        "your ip is likely being blocked by youtube",
        "sign in to confirm you're not a bot",
        "sign in to confirm you’re not a bot",
        "confirm you're not a bot",
        "confirm you’re not a bot",
        "playercaptchaviewmodel",
        "captcha challenge",
        "private video",
        "this video is private",
        "video is private",
        "sign in to confirm your age",
        "age-restricted",
        "members-only",
        "join this channel",
        "requires payment",
        "not made this video available in your country",
        "not available in your country",
        "video unavailable",
        "this video is unavailable",
        "this video is not available",
        "has been removed",
        "account associated with this video has been terminated",
        "file is larger than max-filesize",
        "larger than max-filesize",
    )
    return any(marker in combined_lower for marker in non_retryable_markers)


def _build_format_selector(ffmpeg_ok: bool, max_height: int = DEFAULT_MAX_VIDEO_HEIGHT, strict_cap: bool = False) -> str:
    """
    Builds a yt-dlp format selector capped at `max_height` (1080p default, matching
    9:16 1080x1920 Shorts output) so 4K/1440p streams don't trigger unnecessary >500 MB rejections.
    """
    if ffmpeg_ok:
        if strict_cap:
            return (
                f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
                f"best[height<={max_height}][ext=mp4]/"
                f"bestvideo[height<={max_height}]+bestaudio/"
                f"best[height<={max_height}]"
            )
        return (
            f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
            f"best[height<={max_height}][ext=mp4]/"
            f"bestvideo[height<={max_height}]+bestaudio/"
            f"best[height<={max_height}]/best[ext=mp4]/best"
        )
    if strict_cap:
        return f"best[height<={max_height}][ext=mp4]/best[height<={max_height}]"
    return f"best[height<={max_height}][ext=mp4]/best[ext=mp4]/best"


def _select_fitting_format_in_memory(
    yt_dlp_mod: Any,
    info: Dict[str, Any],
    base_ydl_opts: Dict[str, Any],
    ffmpeg_ok: bool,
    initial_fmt: str,
) -> tuple[Dict[str, Any], str]:
    """
    If the initial (<=1080p) selection exceeds MAX_FILESIZE_BYTES, re-selects a lower
    resolution in-memory (720p -> 480p -> 360p) using the already-extracted formats
    list so no extra YouTube API request is sent.
    """
    filesize = info.get("filesize") or info.get("filesize_approx")
    if not filesize or filesize <= MAX_FILESIZE_BYTES or not info.get("formats"):
        return info, initial_fmt

    stripped_keys = {
        "requested_formats", "requested_downloads", "format_id",
        "format", "filesize", "filesize_approx", "resolution",
    }
    raw_info = {k: v for k, v in info.items() if k not in stripped_keys}

    for cap in HEIGHT_FALLBACK_CAPS:
        candidate_fmt = _build_format_selector(ffmpeg_ok, max_height=cap, strict_cap=True)
        try:
            probe_opts = {
                **base_ydl_opts,
                "format": candidate_fmt,
                "quiet": True,
                "noplaylist": True,
                **({"merge_output_format": "mp4"} if ffmpeg_ok else {}),
            }
            with yt_dlp_mod.YoutubeDL(probe_opts) as ydl:
                selected = ydl.process_ie_result(copy.deepcopy(raw_info), download=False)
            if isinstance(selected, dict):
                sel_size = selected.get("filesize") or selected.get("filesize_approx")
                if sel_size and sel_size <= MAX_FILESIZE_BYTES:
                    logger.info(
                        "Adjusted YouTube format selection to <=%dp (%d MB) to fit %d MB limit.",
                        cap, sel_size // (1024 * 1024), MAX_FILESIZE_BYTES // (1024 * 1024),
                    )
                    return selected, candidate_fmt
        except Exception as exc:
            logger.debug("In-memory %dp fallback check skipped: %s", cap, exc)

    return info, initial_fmt


# ── Core download function ─────────────────────────────────────────────────────
def download_video(url: str) -> DownloadResult:
    """
    Downloads a public YouTube video without requiring cookies or logins:
    - Checks cache before download.
    - Uses per-video thread-safe lock with double-checked re-check.
    - Runs download in an isolated unique temporary directory per job.
    - Single fragment download on Windows to prevent WinError 32.
    - Never overwrites or deletes existing completed videos.
    - Safe retry handling, structured diagnostics, and granular error classification.
    """
    try:
        import yt_dlp
    except ImportError:
        return DownloadResult(success=False, reason="yt-dlp is not installed.")

    # Step 0: Fast URL-based cache check (works even without network call)
    fast_video_id = extract_video_id(url)
    if fast_video_id:
        existing = find_completed_video(fast_video_id)
        if existing:
            logger.info("Found existing valid video from URL parse: %s", existing.name)
            return DownloadResult(
                success=True,
                filename=existing.name,
                title=existing.stem,
                file_size=existing.stat().st_size,
            )

    ffmpeg_ok = check_ffmpeg()
    fmt = _build_format_selector(ffmpeg_ok, max_height=DEFAULT_MAX_VIDEO_HEIGHT)

    # Step 1: Extract info without downloading (fast metadata check + format selection)
    ydl_logger = _YtDlpLogger()
    active_clients = list(PRIMARY_PLAYER_CLIENTS)
    used_impersonate = False

    base_opts = _get_base_ydl_opts(ydl_logger=ydl_logger)
    ydl_info_opts = {
        **base_opts,
        "format": fmt,
        "quiet": True,
        "extract_flat": False,
        "noplaylist": True,
        **({"merge_output_format": "mp4"} if ffmpeg_ok else {}),
    }

    info = None
    try:
        with yt_dlp.YoutubeDL(ydl_info_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        if _is_non_retryable_error(exc, ydl_logger.combined_messages()):
            reason = classify_youtube_error(exc, ydl_warnings=ydl_logger.combined_messages())
            logger.error(
                "Metadata extraction aborted without fallback retry for %s: %s (classified: %s) | recent warnings=%s",
                url, exc, reason, ydl_logger.warnings[-5:],
            )
            return DownloadResult(success=False, reason=reason)

        logger.warning(
            "Primary metadata extraction failed for %s: %s (warnings=%d). Retrying with fallback clients %s...",
            url, exc, len(ydl_logger.warnings), FALLBACK_PLAYER_CLIENTS,
        )
        active_clients = list(FALLBACK_PLAYER_CLIENTS)
        used_impersonate = True
        fallback_opts = {
            **_get_base_ydl_opts(
                extra_extractor_clients=active_clients,
                ydl_logger=ydl_logger,
                use_impersonate=used_impersonate,
            ),
            "format": fmt,
            "quiet": True,
            "extract_flat": False,
            "noplaylist": True,
            **({"merge_output_format": "mp4"} if ffmpeg_ok else {}),
        }
        try:
            time.sleep(1.5)
            with yt_dlp.YoutubeDL(fallback_opts) as ydl:
                info = ydl.extract_info(url, download=False)
        except Exception as retry_exc:
            reason = classify_youtube_error(retry_exc, ydl_warnings=ydl_logger.combined_messages())
            logger.error(
                "Metadata extraction failed after retry for %s: %s | recent warnings=%s",
                url, retry_exc, ydl_logger.warnings[-5:],
            )
            return DownloadResult(success=False, reason=reason)

    if info is None:
        return DownloadResult(
            success=False,
            reason="Could not retrieve video information. The video may be private, deleted, or unavailable."
        )

    active_base_opts = _get_base_ydl_opts(
        extra_extractor_clients=active_clients,
        ydl_logger=ydl_logger,
        use_impersonate=used_impersonate,
    )
    info, fmt = _select_fitting_format_in_memory(
        yt_dlp,
        info,
        active_base_opts,
        ffmpeg_ok,
        fmt,
    )

    video_id = info.get("id") or fast_video_id or "unknown"
    title = info.get("title", "Untitled")
    filesize = info.get("filesize") or info.get("filesize_approx")

    # Pre-flight size check
    if filesize and filesize > MAX_FILESIZE_BYTES:
        return DownloadResult(
            success=False,
            reason=f"Video is too large ({filesize // (1024*1024)} MB). Maximum allowed size is {MAX_FILESIZE_BYTES // (1024*1024)} MB."
        )

    # ── Check 1: Before acquiring lock (with extracted info title) ─────────────
    existing = find_completed_video(video_id)
    if existing:
        logger.info("Found existing valid video for ID %s: %s", video_id, existing.name)
        return DownloadResult(
            success=True,
            filename=existing.name,
            title=title,
            file_size=existing.stat().st_size,
        )

    # ── Acquire per-video lock (concurrent requests for same video will wait) ──
    lock = _get_video_lock(video_id)
    with lock:
        # ── Check 2: Inside lock (in case concurrent thread finished it) ───────
        existing_after_lock = find_completed_video(video_id)
        if existing_after_lock:
            logger.info("Concurrent download finished; reusing valid video: %s", existing_after_lock.name)
            return DownloadResult(
                success=True,
                filename=existing_after_lock.name,
                title=title,
                file_size=existing_after_lock.stat().st_size,
            )

        # ── Setup isolated unique temp directory for this download job ─────────
        job_id = uuid.uuid4().hex[:8]
        job_temp_dir = DOWNLOADS_DIR / f"_temp_{video_id}_{job_id}"
        job_temp_dir.mkdir(parents=True, exist_ok=True)

        ydl_opts = {
            **_get_base_ydl_opts(
                extra_extractor_clients=active_clients,
                ydl_logger=ydl_logger,
                use_impersonate=used_impersonate,
            ),
            "format": fmt,
            "paths": {
                "home": str(job_temp_dir),
                "temp": str(job_temp_dir),
            },
            "outtmpl": {"default": "%(id)s.%(ext)s"},
            "concurrent_fragment_downloads": 1,  # Windows-safe single fragment download
            "windowsfilenames": True,
            "max_filesize": MAX_FILESIZE_BYTES,
            "noplaylist": True,
            "quiet": True,
            "no_warnings": False,
            "ignoreerrors": False,
            "nocheckcertificate": False,
            "geo_bypass": False,
            **({"merge_output_format": "mp4"} if ffmpeg_ok else {}),
        }

        try:
            try:
                # Reuse already-extracted info_dict to avoid duplicate YouTube API extraction
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    if isinstance(info, dict) and info.get("formats"):
                        ydl.process_ie_result(copy.deepcopy(info), download=True)
                    else:
                        ydl.download([url])
            except Exception as exc:
                if _is_non_retryable_error(exc, ydl_logger.combined_messages()):
                    raise

                logger.warning(
                    "Download failed on primary attempt for %s: %s. Retrying with fallback clients %s...",
                    url, exc, FALLBACK_PLAYER_CLIENTS,
                )
                retry_opts = {
                    **ydl_opts,
                    **_get_base_ydl_opts(
                        extra_extractor_clients=list(FALLBACK_PLAYER_CLIENTS),
                        ydl_logger=ydl_logger,
                        use_impersonate=True,
                    ),
                }
                time.sleep(1.5)
                with yt_dlp.YoutubeDL(retry_opts) as ydl:
                    ydl.download([url])

            # Find downloaded file inside job_temp_dir
            matches = list(job_temp_dir.glob(f"{video_id}.*"))
            if not matches:
                matches = [
                    f for f in job_temp_dir.iterdir()
                    if f.is_file() and not f.name.endswith(".part") and not f.name.endswith(".ytdl")
                ]

            if not matches:
                return DownloadResult(
                    success=False,
                    reason="Download completed but file not found in temporary directory."
                )

            temp_file = matches[0]
            final_name = safe_filename(title, video_id)
            final_path = DOWNLOADS_DIR / final_name

            # Condition 2: Never delete or overwrite the only valid completed video
            if final_path.exists():
                if _is_valid_video_file(final_path):
                    logger.info("Final path '%s' already has a valid file; preserving it.", final_name)
                    temp_file.unlink(missing_ok=True)
                    return DownloadResult(
                        success=True,
                        filename=final_name,
                        title=title,
                        file_size=final_path.stat().st_size,
                    )

            # Safely move temp_file to final destination
            shutil.move(str(temp_file), str(final_path))

            # Verify integrity of final moved file
            if not _is_valid_video_file(final_path):
                return DownloadResult(
                    success=False,
                    reason="Downloaded video could not be verified as a valid, readable MP4 file."
                )

            actual_size = final_path.stat().st_size
            logger.info("Successfully downloaded and verified: %s (%d MB)", final_name, actual_size // (1024 * 1024))

            return DownloadResult(
                success=True,
                filename=final_name,
                title=title,
                file_size=actual_size,
            )

        except Exception as exc:
            reason = classify_youtube_error(exc, ydl_warnings=ydl_logger.combined_messages())
            logger.error(
                "Download error for %s: %s (classified: %s) | recent warnings=%s",
                url, exc, reason, ydl_logger.warnings[-5:],
            )
            return DownloadResult(success=False, reason=reason)

        finally:
            # Clean up temporary folder only after completion or safe failure
            try:
                if job_temp_dir.exists():
                    shutil.rmtree(job_temp_dir, ignore_errors=True)
            except Exception as e:
                logger.warning("Could not remove temp dir %s: %s", job_temp_dir, e)
