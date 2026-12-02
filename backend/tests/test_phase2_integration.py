"""
Phase 2 Integration Test Suite: AI Highlight Detection Pipeline
"""

import os
import shutil
import subprocess
import sys
import unittest
import uuid
from pathlib import Path
from typing import Optional, Tuple
from unittest.mock import patch
from fastapi import HTTPException

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from services.clipper import _calculate_even_starts
from services.task_manager import task_manager
from main import (
    process_video_endpoint,
    download_clip,
    ProcessRequest,
)

DOWNLOADS_DIR = backend_dir / "downloads"
DEFAULT_SAMPLE_VIDEO = "8_Parche_Baani_Sandhu_Gur_Sidhu_Gurneet_Dosanjh_Punjabi_Song_8WWv5_k8D14.mp4"


def _resolve_or_create_sample_video() -> Tuple[Optional[str], Optional[Path]]:
    """
    Returns an existing valid MP4 filename in backend/downloads/, or generates
    a temporary synthetic 30s MP4 (always deleted in cleanup) if none exists.
    """
    preferred = DOWNLOADS_DIR / DEFAULT_SAMPLE_VIDEO
    if preferred.exists():
        return preferred.name, None

    existing = sorted(
        p for p in DOWNLOADS_DIR.glob("*.mp4") if p.is_file() and not p.name.startswith("_temp_")
    )
    if existing:
        return existing[0].name, None

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None, None

    temp_name = f"_temp_phase2_test_{uuid.uuid4().hex[:8]}.mp4"
    temp_path = DOWNLOADS_DIR / temp_name
    cmd = [
        ffmpeg, "-y",
        "-f", "lavfi", "-i", "color=c=black:s=320x240:d=30",
        "-c:v", "libx264", "-t", "30",
        str(temp_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode == 0 and temp_path.exists():
        return temp_name, temp_path
    if temp_path.exists():
        temp_path.unlink()
    return None, None


class TestPhase2Integration(unittest.TestCase):

    def test_even_starts_calculation(self):
        """Verify _calculate_even_starts produces correct non-overlapping timestamps."""
        starts_1 = _calculate_even_starts(clip_count=1, total_duration=100.0, clip_duration=25)
        self.assertEqual(starts_1, [37.5])

        starts_3 = _calculate_even_starts(clip_count=3, total_duration=100.0, clip_duration=25)
        self.assertEqual(len(starts_3), 3)
        self.assertEqual(starts_3, [0.0, 37.5, 75.0])
        # Verify no overlap
        for i in range(len(starts_3) - 1):
            self.assertLessEqual(starts_3[i] + 25, starts_3[i + 1])

    def test_endpoint_detection_mode_validation(self):
        """Verify POST /process accepts 'ai' and 'even', and rejects invalid mode."""
        sample_name, temp_created = _resolve_or_create_sample_video()
        if not sample_name:
            self.skipTest("No sample MP4 available and ffmpeg not found to synthesize one.")

        try:
            with patch.object(task_manager, "submit_task", return_value="test-task-id"):
                # Valid 'ai'
                req_ai = ProcessRequest(filename=sample_name, clip_count=1, clip_duration=25, detection_mode="ai")
                resp_ai = process_video_endpoint(req_ai)
                self.assertEqual(resp_ai.status, "queued")
                self.assertEqual(resp_ai.detection_mode, "ai")

                # Valid 'even'
                req_even = ProcessRequest(filename=sample_name, clip_count=1, clip_duration=25, detection_mode="even")
                resp_even = process_video_endpoint(req_even)
                self.assertEqual(resp_even.status, "queued")
                self.assertEqual(resp_even.detection_mode, "even")

                # Default is 'ai' when omitted
                req_default = ProcessRequest(filename=sample_name, clip_count=1, clip_duration=25)
                resp_default = process_video_endpoint(req_default)
                self.assertEqual(resp_default.detection_mode, "ai")

                # Invalid mode rejected with 422
                with self.assertRaises(HTTPException) as ctx:
                    req_invalid = ProcessRequest.model_construct(
                        filename=sample_name, clip_count=1, clip_duration=25, detection_mode="invalid_mode"
                    )
                    process_video_endpoint(req_invalid)
                self.assertEqual(ctx.exception.status_code, 422)
        finally:
            if temp_created and temp_created.exists():
                temp_created.unlink()

    def test_task_manager_stages_and_tracking(self):
        """Verify task_manager records detection_mode and tracks stages."""
        sample_name = DEFAULT_SAMPLE_VIDEO
        task_id = task_manager.submit_task(
            filename=sample_name,
            clip_count=2,
            clip_duration=25,
            processor_fn=lambda **kw: None,
            detection_mode="ai",
        )
        task = task_manager.get_task(task_id)
        self.assertIsNotNone(task)
        self.assertEqual(task["detection_mode"], "ai")

    def test_clips_preview_and_download_endpoints(self):
        """Verify GET /clips/{filename} works for inline preview and download."""
        processed_dir = backend_dir / "processed"
        clips = list(processed_dir.glob("*.mp4"))
        if not clips:
            self.skipTest("No processed clips present in backend/processed/.")
        clip_name = clips[0].name

        # Preview (download=False)
        prev_resp = download_clip(clip_name, download=False)
        self.assertEqual(prev_resp.status_code, 200)
        self.assertEqual(prev_resp.media_type, "video/mp4")
        self.assertEqual(prev_resp.headers.get("accept-ranges"), "bytes")
        self.assertTrue(prev_resp.headers.get("content-disposition", "").startswith("inline;"))

        # Download (download=True)
        dl_resp = download_clip(clip_name, download=True)
        self.assertEqual(dl_resp.status_code, 200)
        self.assertTrue(dl_resp.headers.get("content-disposition", "").startswith("attachment;"))


if __name__ == "__main__":
    unittest.main()
