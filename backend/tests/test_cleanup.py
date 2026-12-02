"""
Unit Tests for ClipAI Safe TTL Cleanup Service & Phase 4 Configuration Helpers
"""

import os
import sys
import time
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from services.cleanup import (
    cleanup_stale_files,
    get_clip_ttl_hours,
    get_source_ttl_hours,
    is_auto_cleanup_enabled,
)
from services.caption_generator import (
    LINUX_ASS_FONT_NAME,
    WINDOWS_ASS_FONT_NAME,
    build_ass_content,
    get_ass_font_name,
)
from services.highlight_detector import (
    get_audio_extract_timeout,
    get_whisper_compute_type,
    get_whisper_cpu_threads,
    get_whisper_model_size,
)
from services.clipper import (
    get_ffmpeg_preset,
    get_ffmpeg_threads,
    get_ffmpeg_timeout,
)


from main import get_cors_origins, health_check


class _FakeTaskManager:
    def __init__(self, tasks):
        import threading
        self._lock = threading.Lock()
        self._tasks = tasks


class TestCleanupService(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.downloads = self.root / "downloads"
        self.processed = self.root / "processed"
        self.downloads.mkdir(parents=True, exist_ok=True)
        self.processed.mkdir(parents=True, exist_ok=True)
        (self.downloads / ".gitkeep").write_text("", encoding="utf-8")
        (self.processed / ".gitkeep").write_text("", encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def _create_aged_file(self, directory: Path, name: str, age_hours: float, content: bytes = b"video-data") -> Path:
        path = directory / name
        path.write_bytes(content)
        ts = time.time() - (age_hours * 3600.0)
        os.utime(path, (ts, ts))
        return path

    def test_separate_ttl_for_sources_and_clips(self):
        # 25h source -> expired (>24h); 12h source -> kept
        old_src = self._create_aged_file(self.downloads, "old_src.mp4", age_hours=25.0)
        fresh_src = self._create_aged_file(self.downloads, "fresh_src.mp4", age_hours=12.0)

        # 30h clip -> kept (<48h); 50h clip -> expired (>48h)
        mid_clip = self._create_aged_file(self.processed, "clip_1_mid.mp4", age_hours=30.0)
        old_clip = self._create_aged_file(self.processed, "clip_2_old.mp4", age_hours=50.0)

        unrelated = self._create_aged_file(self.downloads, "user_notes.txt", age_hours=100.0, content=b"keep me")

        report = cleanup_stale_files(
            downloads_dir=self.downloads,
            processed_dir=self.processed,
            source_ttl_hours=24.0,
            clip_ttl_hours=48.0,
            dry_run=False,
            task_mgr=_FakeTaskManager({}),
        )

        self.assertEqual(report.deleted_sources, ["old_src.mp4"])
        self.assertEqual(report.deleted_clips, ["clip_2_old.mp4"])
        self.assertFalse(old_src.exists())
        self.assertTrue(fresh_src.exists())
        self.assertTrue(mid_clip.exists())
        self.assertFalse(old_clip.exists())
        self.assertTrue(unrelated.exists())
        self.assertTrue((self.downloads / ".gitkeep").exists())
        self.assertTrue((self.processed / ".gitkeep").exists())

    def test_dry_run_does_not_delete_files(self):
        old_src = self._create_aged_file(self.downloads, "stale.webm", age_hours=36.0)
        old_clip = self._create_aged_file(self.processed, "clip_1_stale.mp4", age_hours=72.0)

        report = cleanup_stale_files(
            downloads_dir=self.downloads,
            processed_dir=self.processed,
            source_ttl_hours=24.0,
            clip_ttl_hours=48.0,
            dry_run=True,
            task_mgr=_FakeTaskManager({}),
        )

        self.assertTrue(report.dry_run)
        self.assertEqual(report.would_delete_sources, ["stale.webm"])
        self.assertEqual(report.would_delete_clips, ["clip_1_stale.mp4"])
        self.assertEqual(report.deleted_sources, [])
        self.assertEqual(report.deleted_clips, [])
        self.assertTrue(old_src.exists())
        self.assertTrue(old_clip.exists())

    def test_never_deletes_active_task_files_or_matching_clips(self):
        active_src = self._create_aged_file(self.downloads, "active_upload_1234.mp4", age_hours=40.0)
        active_clip = self._create_aged_file(
            self.processed,
            "clip_1_active_upload_1234.mp4",
            age_hours=60.0,
        )
        done_src = self._create_aged_file(self.downloads, "completed_old.mov", age_hours=40.0)

        fake_tm = _FakeTaskManager({
            "t1": {
                "task_id": "t1",
                "filename": "active_upload_1234.mp4",
                "status": "processing",
                "clips": [],
            },
            "t2": {
                "task_id": "t2",
                "filename": "completed_old.mov",
                "status": "completed",
                "clips": [],
            },
        })

        report = cleanup_stale_files(
            downloads_dir=self.downloads,
            processed_dir=self.processed,
            source_ttl_hours=24.0,
            clip_ttl_hours=48.0,
            dry_run=False,
            task_mgr=fake_tm,
        )

        self.assertTrue(active_src.exists())
        self.assertTrue(active_clip.exists())
        self.assertFalse(done_src.exists())
        self.assertIn("active_upload_1234.mp4", report.skipped_active)
        self.assertIn("clip_1_active_upload_1234.mp4", report.skipped_active)
        self.assertEqual(report.deleted_sources, ["completed_old.mov"])

    def test_handles_locked_file_permission_error_safely(self):
        locked_file = self._create_aged_file(self.downloads, "locked_src.mp4", age_hours=40.0)
        normal_file = self._create_aged_file(self.downloads, "normal_src.mp4", age_hours=40.0)

        orig_unlink = Path.unlink

        def guarded_unlink(path_obj, *args, **kwargs):
            if path_obj.name == "locked_src.mp4":
                raise PermissionError("Simulated [WinError 32] file lock")
            return orig_unlink(path_obj, *args, **kwargs)

        with patch.object(Path, "unlink", autospec=True, side_effect=guarded_unlink):
            report = cleanup_stale_files(
                downloads_dir=self.downloads,
                processed_dir=self.processed,
                source_ttl_hours=24.0,
                clip_ttl_hours=48.0,
                dry_run=False,
                task_mgr=_FakeTaskManager({}),
            )

        self.assertEqual(len(report.errors), 1)
        self.assertIn("locked_src.mp4", report.errors[0])
        self.assertEqual(report.deleted_sources, ["normal_src.mp4"])
        self.assertTrue(locked_file.exists())
        self.assertFalse(normal_file.exists())

    def test_env_configuration_helpers(self):
        with patch.dict(os.environ, {
            "AUTO_CLEANUP_ENABLED": "true",
            "SOURCE_VIDEO_TTL_HOURS": "12",
            "GENERATED_CLIP_TTL_HOURS": "72",
            "WHISPER_MODEL_SIZE": "tiny",
            "WHISPER_COMPUTE_TYPE": "int8",
            "WHISPER_CPU_THREADS": "2",
            "AUDIO_EXTRACT_TIMEOUT": "180",
            "FFMPEG_PRESET": "veryfast",
            "FFMPEG_THREADS": "2",
            "FFMPEG_TIMEOUT": "420",
        }, clear=False):
            self.assertTrue(is_auto_cleanup_enabled())
            self.assertEqual(get_source_ttl_hours(), 12.0)
            self.assertEqual(get_clip_ttl_hours(), 72.0)
            self.assertEqual(get_whisper_model_size(), "tiny")
            self.assertEqual(get_whisper_compute_type(), "int8")
            self.assertEqual(get_whisper_cpu_threads(), 2)
            self.assertEqual(get_audio_extract_timeout(), 180)
            self.assertEqual(get_ffmpeg_preset(), "veryfast")
            self.assertEqual(get_ffmpeg_threads(), 2)
            self.assertEqual(get_ffmpeg_timeout(), 420)

    def test_subtitle_font_os_and_override_behavior(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ASS_FONT_NAME", None)
            with patch("services.caption_generator.os.name", "nt"):
                self.assertEqual(get_ass_font_name(), WINDOWS_ASS_FONT_NAME)
            with patch("services.caption_generator.os.name", "posix"):
                self.assertEqual(get_ass_font_name(), LINUX_ASS_FONT_NAME)
                ass_linux = build_ass_content([
                    (0.0, 2.0, "Hello Hinglish dost!"),
                    (2.0, 4.0, "देखो हिंदी पाठ यहाँ है"),
                    (4.0, 6.0, "ਵੇਖੋ ਪੰਜਾਬੀ ਸਬਟਾਈਟਲ"),
                ])
                self.assertIn(f"Style: Default,{LINUX_ASS_FONT_NAME},", ass_linux)
                self.assertIn("देखो हिंदी पाठ यहाँ है", ass_linux)
                self.assertIn("ਵੇਖੋ ਪੰਜਾਬੀ ਸਬਟਾਈਟਲ", ass_linux)

        with patch.dict(os.environ, {"ASS_FONT_NAME": "Noto Sans Devanagari"}, clear=False):
            self.assertEqual(get_ass_font_name(), "Noto Sans Devanagari")

    def test_cors_origins_and_health_diagnostics_safe(self):
        with patch.dict(os.environ, {
            "CORS_ORIGINS": "https://preview.vercel.app/, https://custom.example.com, *",
        }, clear=False):
            origins = get_cors_origins()
            self.assertIn("http://localhost:5173", origins)
            self.assertIn("https://ai-shorts-maker-rouge.vercel.app", origins)
            self.assertIn("https://preview.vercel.app", origins)
            self.assertIn("https://custom.example.com", origins)
            self.assertNotIn("*", origins)

        health = health_check()
        self.assertEqual(health.status, "ok")
        diag = health.diagnostics
        self.assertIn("ffmpeg_available", diag)
        self.assertIn("yt_dlp_version", diag)
        self.assertIn("js_runtimes", diag)
        self.assertIn("curl_cffi_available", diag)
        self.assertIn("max_upload_mb", diag)
        self.assertIn("whisper", diag)
        self.assertIn("cleanup", diag)
        # Verify no host filesystem paths leak in diagnostics
        serialized = str(diag)
        self.assertNotIn(":\\", serialized)
        self.assertNotIn("/Users/", serialized)


if __name__ == "__main__":
    unittest.main()
