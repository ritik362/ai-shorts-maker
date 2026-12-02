"""
ClipAI — Safe TTL File Cleanup Service
Manages ephemeral disk usage in backend/downloads/ and backend/processed/
without disturbing active processing jobs, .gitkeep markers, or unrelated files.

Safety rules:
- Separate configurable TTLs:
  - SOURCE_VIDEO_TTL_HOURS (default: 24 hours)
  - GENERATED_CLIP_TTL_HOURS (default: 48 hours)
- Never deletes files associated with queued or active tasks.
- Always preserves .gitkeep, hidden dotfiles, and unrelated non-media user files.
- Supports dry_run=True for safe inspection/testing without deleting anything.
- Catches PermissionError / OSError (e.g., Windows file locks) cleanly per entry.
- Disabled on startup locally by default unless AUTO_CLEANUP_ENABLED=true
  (explicitly enabled in Docker / Render deployment configs).
"""

import logging
import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

logger = logging.getLogger(__name__)

DEFAULT_SOURCE_TTL_HOURS = 24.0
DEFAULT_CLIP_TTL_HOURS = 48.0
DEFAULT_CLEANUP_INTERVAL_MINUTES = 60.0

ACTIVE_TASK_STATUSES = {"queued", "analyzing_highlights", "processing"}
MANAGED_MEDIA_EXTENSIONS = {".mp4", ".mov", ".webm"}
MANAGED_TEMP_EXTENSIONS = {".part", ".ytdl", ".ass", ".wav"}

_cleanup_lock = threading.Lock()
_last_cleanup_monotonic: float = 0.0


@dataclass
class CleanupReport:
    dry_run: bool = False
    scanned_sources: int = 0
    scanned_clips: int = 0
    deleted_sources: List[str] = field(default_factory=list)
    deleted_clips: List[str] = field(default_factory=list)
    would_delete_sources: List[str] = field(default_factory=list)
    would_delete_clips: List[str] = field(default_factory=list)
    skipped_active: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    freed_bytes: int = 0


def _parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid %s='%s'; using default %.1f.", name, raw, default)
        return default


def is_auto_cleanup_enabled() -> bool:
    """
    Returns True only when AUTO_CLEANUP_ENABLED is explicitly enabled.
    Defaults to False so local developer runs preserve existing media.
    """
    raw = os.getenv("AUTO_CLEANUP_ENABLED", "false").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def get_source_ttl_hours() -> float:
    """Returns source video TTL in hours (default 24h; <=0 disables cleanup)."""
    return max(0.0, _parse_float_env("SOURCE_VIDEO_TTL_HOURS", DEFAULT_SOURCE_TTL_HOURS))


def get_clip_ttl_hours() -> float:
    """Returns generated clip TTL in hours (default 48h; <=0 disables cleanup)."""
    return max(0.0, _parse_float_env("GENERATED_CLIP_TTL_HOURS", DEFAULT_CLIP_TTL_HOURS))


def get_cleanup_interval_seconds() -> float:
    """Returns minimum seconds between periodic automatic sweeps."""
    mins = max(1.0, _parse_float_env("CLEANUP_INTERVAL_MINUTES", DEFAULT_CLEANUP_INTERVAL_MINUTES))
    return mins * 60.0


def get_active_task_protection_sets(tm: Optional[Any] = None) -> tuple[Set[str], Set[str]]:
    """
    Collects source filenames, clip filenames, and source stems belonging to
    queued or currently executing tasks so cleanup never touches active files.
    """
    if tm is None:
        from services.task_manager import task_manager
        tm = task_manager

    protected_names: Set[str] = set()
    protected_source_stems: Set[str] = set()

    tasks_snapshot: Iterable[Dict[str, Any]] = ()
    lock = getattr(tm, "_lock", None)
    tasks_dict = getattr(tm, "_tasks", None)

    if lock is not None and isinstance(tasks_dict, dict):
        with lock:
            tasks_snapshot = [dict(t) for t in tasks_dict.values()]
    elif hasattr(tm, "get_active_tasks"):
        tasks_snapshot = tm.get_active_tasks()

    for task in tasks_snapshot:
        if task.get("status") not in ACTIVE_TASK_STATUSES:
            continue
        src_name = task.get("filename")
        if isinstance(src_name, str) and src_name:
            base = Path(src_name).name
            protected_names.add(base)
            stem = Path(base).stem
            if stem:
                protected_source_stems.add(stem)
                protected_source_stems.add(stem[:40])

        for clip in task.get("clips") or []:
            if isinstance(clip, dict):
                clip_name = clip.get("filename")
                if isinstance(clip_name, str) and clip_name:
                    protected_names.add(Path(clip_name).name)

    return protected_names, protected_source_stems


def _is_protected_entry(
    entry: Path,
    is_clip_dir: bool,
    protected_names: Set[str],
    protected_source_stems: Set[str],
) -> bool:
    name = entry.name

    # Never touch dotfiles such as .gitkeep
    if name.startswith("."):
        return True

    # Protect files explicitly referenced by active tasks
    if name in protected_names:
        return True

    # Protect any clip matching an actively processing source video's stem
    if is_clip_dir and protected_source_stems:
        for stem in protected_source_stems:
            if stem and f"_{stem}" in name:
                return True

    # Protect temp intermediates created for active tasks
    if name.startswith("_temp_sub_") and protected_source_stems:
        for stem in protected_source_stems:
            if stem and stem[:15] in name:
                return True

    return False


def _is_managed_cleanup_candidate(entry: Path) -> bool:
    """
    Only manage video media generated/downloaded/uploaded by ClipAI, or stale
    orphan _temp_* artifacts — never arbitrary unrelated user files.
    """
    name = entry.name
    if entry.is_dir():
        return name.startswith("_temp_")

    suffix = entry.suffix.lower()
    if suffix in MANAGED_MEDIA_EXTENSIONS:
        return True
    if name.startswith("_temp_") and suffix in MANAGED_TEMP_EXTENSIONS:
        return True
    return False


def _sweep_directory(
    directory: Path,
    ttl_hours: float,
    is_clip_dir: bool,
    protected_names: Set[str],
    protected_source_stems: Set[str],
    dry_run: bool,
    now_epoch: float,
    report: CleanupReport,
) -> None:
    if ttl_hours <= 0 or not directory.exists() or not directory.is_dir():
        return

    ttl_seconds = ttl_hours * 3600.0

    try:
        entries = list(directory.iterdir())
    except OSError as exc:
        msg = f"Failed to scan directory '{directory.name}': {exc}"
        logger.warning(msg)
        report.errors.append(msg)
        return

    for entry in entries:
        if _is_protected_entry(entry, is_clip_dir, protected_names, protected_source_stems):
            if not entry.name.startswith("."):
                report.skipped_active.append(entry.name)
            continue

        if not _is_managed_cleanup_candidate(entry):
            continue

        if is_clip_dir:
            report.scanned_clips += 1
        else:
            report.scanned_sources += 1

        try:
            stat_res = entry.stat()
        except OSError as exc:
            msg = f"Could not stat '{entry.name}': {exc}"
            logger.warning(msg)
            report.errors.append(msg)
            continue

        age_seconds = max(0.0, now_epoch - stat_res.st_mtime)
        if age_seconds < ttl_seconds:
            continue

        entry_size = stat_res.st_size if entry.is_file() else 0

        if dry_run:
            if is_clip_dir:
                report.would_delete_clips.append(entry.name)
            else:
                report.would_delete_sources.append(entry.name)
            report.freed_bytes += entry_size
            continue

        try:
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()

            if is_clip_dir:
                report.deleted_clips.append(entry.name)
            else:
                report.deleted_sources.append(entry.name)
            report.freed_bytes += entry_size
        except (PermissionError, OSError) as exc:
            msg = f"Skipped locked/unremovable file '{entry.name}': {exc}"
            logger.warning(msg)
            report.errors.append(msg)


def cleanup_stale_files(
    downloads_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    source_ttl_hours: Optional[float] = None,
    clip_ttl_hours: Optional[float] = None,
    dry_run: bool = False,
    active_filenames: Optional[Iterable[str]] = None,
    task_mgr: Optional[Any] = None,
    now_epoch: Optional[float] = None,
) -> CleanupReport:
    """
    Removes stale source videos and generated Shorts exceeding their separate TTLs
    while safeguarding active tasks, .gitkeep, and unrelated files.
    """
    from services.clipper import DOWNLOADS_DIR, PROCESSED_DIR

    target_downloads = Path(downloads_dir) if downloads_dir is not None else DOWNLOADS_DIR
    target_processed = Path(processed_dir) if processed_dir is not None else PROCESSED_DIR
    src_ttl = get_source_ttl_hours() if source_ttl_hours is None else max(0.0, float(source_ttl_hours))
    clp_ttl = get_clip_ttl_hours() if clip_ttl_hours is None else max(0.0, float(clip_ttl_hours))
    current_time = time.time() if now_epoch is None else float(now_epoch)

    protected_names, protected_stems = get_active_task_protection_sets(task_mgr)
    if active_filenames is not None:
        for fname in active_filenames:
            if fname:
                base = Path(fname).name
                protected_names.add(base)
                stem = Path(base).stem
                if stem:
                    protected_stems.add(stem)
                    protected_stems.add(stem[:40])

    report = CleanupReport(dry_run=dry_run)

    with _cleanup_lock:
        _sweep_directory(
            directory=target_downloads,
            ttl_hours=src_ttl,
            is_clip_dir=False,
            protected_names=protected_names,
            protected_source_stems=protected_stems,
            dry_run=dry_run,
            now_epoch=current_time,
            report=report,
        )
        _sweep_directory(
            directory=target_processed,
            ttl_hours=clp_ttl,
            is_clip_dir=True,
            protected_names=protected_names,
            protected_source_stems=protected_stems,
            dry_run=dry_run,
            now_epoch=current_time,
            report=report,
        )

    return report


def run_cleanup_if_due(force: bool = False) -> Optional[CleanupReport]:
    """
    Runs automatic stale file cleanup only if AUTO_CLEANUP_ENABLED=true and the
    cleanup interval has elapsed (or force=True). Safe against all runtime errors.
    """
    global _last_cleanup_monotonic
    if not is_auto_cleanup_enabled():
        return None

    now_mono = time.monotonic()
    interval = get_cleanup_interval_seconds()
    if not force and _last_cleanup_monotonic > 0 and (now_mono - _last_cleanup_monotonic) < interval:
        return None

    try:
        report = cleanup_stale_files(dry_run=False)
        _last_cleanup_monotonic = time.monotonic()
        if report.deleted_sources or report.deleted_clips:
            logger.info(
                "TTL cleanup removed %d source video(s) and %d generated clip(s) (%.2f MB freed).",
                len(report.deleted_sources),
                len(report.deleted_clips),
                report.freed_bytes / (1024 * 1024),
            )
        return report
    except Exception as exc:
        logger.warning("Cleanup sweep encountered an unexpected error: %s", exc)
        return None
