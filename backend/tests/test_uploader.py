"""
Unit and Integration Tests for ClipAI Streaming Video Upload Service (Phase 2).
Covers:
1. Valid MP4 upload (mocked FFprobe)
2. Valid MOV upload (mocked FFprobe)
3. Valid WebM upload (mocked FFprobe)
4. Oversized upload returns HTTP 413 (streaming chunk abort)
5. Fake MP4 file returns HTTP 422 (signature check)
6. Empty file rejection (HTTP 422)
7. Corrupted video rejection (FFprobe error -> HTTP 422)
8. Audio-only file rejection (HTTP 422)
9. Video shorter than minimum duration rejection (< 20s -> HTTP 422)
10. Missing permission returns HTTP 403
11. Filename collision prevention (UUID suffix, no overwrite)
12. Path traversal protection
13. Temporary file cleanup after every failure
14. Existing download & processing endpoints remain unaffected + real FFprobe/ASGI upload test
"""

import asyncio
import io
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import HTTPException, UploadFile
from starlette.datastructures import Headers

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from main import (
    DownloadRequest,
    ProcessRequest,
    app,
    download_video_endpoint,
    get_video_info_endpoint,
    process_video_endpoint,
    upload_video_endpoint,
)
from services.clipper import DOWNLOADS_DIR, ffprobe_path, ffmpeg_path, validate_clip_request
from services.uploader import (
    get_max_upload_mb,
    save_uploaded_video,
    validate_container_signature,
    validate_upload_filename_and_mime,
)

# Minimal valid container headers (>= 12 bytes)
MP4_HEADER = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
MOV_HEADER = b"\x00\x00\x00\x14ftypqt  \x20\x05\x03\x00qt  "
WEBM_HEADER = b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\xf7\x81\x01\x42\x82\x84webm"


def _make_upload_file(filename: str, data: bytes, content_type: str = "video/mp4") -> UploadFile:
    headers = Headers({"content-type": content_type})
    return UploadFile(file=io.BytesIO(data), filename=filename, headers=headers)


def _mock_probe_result(
    format_name: str = "mov,mp4,m4a,3gp,3g2,mj2",
    duration: str = "45.0",
    streams=None,
    returncode: int = 0,
):
    if streams is None:
        streams = [{"codec_type": "video", "width": 1920, "height": 1080, "duration": duration}]
    proc = MagicMock()
    proc.returncode = returncode
    proc.stdout = json.dumps({
        "streams": streams,
        "format": {"format_name": format_name, "duration": duration},
    })
    proc.stderr = "corrupted input" if returncode != 0 else ""
    return proc


async def _asgi_post_multipart(
    path: str,
    field_filename: str,
    file_bytes: bytes,
    content_type: str,
    confirmed_permission: str,
) -> tuple[int, dict]:
    """Invokes the FastAPI ASGI app directly with a real multipart/form-data payload."""
    boundary = "----ClipAITestBoundary12345"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="confirmed_permission"\r\n\r\n'
        f"{confirmed_permission}\r\n"
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{field_filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [
            (b"content-type", f"multipart/form-data; boundary={boundary}".encode("ascii")),
            (b"content-length", str(len(body)).encode("ascii")),
        ],
    }

    sent_chunks = False

    async def receive():
        nonlocal sent_chunks
        if not sent_chunks:
            sent_chunks = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    status_code = 500
    response_body = bytearray()

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
        elif message["type"] == "http.response.body":
            response_body.extend(message.get("body", b""))

    await app(scope, receive, send)
    return status_code, json.loads(response_body.decode("utf-8"))


class TestUploaderService(unittest.TestCase):
    def setUp(self):
        self._created_files: list[Path] = []
        self._before_temps = set(DOWNLOADS_DIR.glob("_temp_upload_*"))

    def tearDown(self):
        for path in self._created_files:
            if path.exists():
                path.unlink(missing_ok=True)
        # Verify zero leftover _temp_upload_* files were created during the test
        after_temps = set(DOWNLOADS_DIR.glob("_temp_upload_*"))
        self.assertEqual(
            after_temps - self._before_temps,
            set(),
            f"Leftover temp upload files found: {after_temps - self._before_temps}",
        )

    def test_max_upload_mb_configuration(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAX_UPLOAD_MB", None)
            self.assertEqual(get_max_upload_mb(), 150)

        with patch.dict(os.environ, {"MAX_UPLOAD_MB": "500"}):
            self.assertEqual(get_max_upload_mb(), 500)

        # Clamped to 500 MB max
        with patch.dict(os.environ, {"MAX_UPLOAD_MB": "900"}):
            self.assertEqual(get_max_upload_mb(), 500)

    def test_valid_mp4_mov_webm_uploads(self):
        cases = [
            ("clip.mp4", MP4_HEADER + b"\x00" * 512, "video/mp4", "mov,mp4,m4a,3gp,3g2,mj2", ".mp4"),
            ("clip.mov", MOV_HEADER + b"\x00" * 512, "video/quicktime", "mov,mp4,m4a,3gp,3g2,mj2", ".mov"),
            ("clip.webm", WEBM_HEADER + b"\x00" * 512, "video/webm", "matroska,webm", ".webm"),
        ]
        for fname, payload, mime, fmt_name, expected_ext in cases:
            uf = _make_upload_file(fname, payload, content_type=mime)
            with patch("services.uploader.ffprobe_path", return_value="ffprobe"), patch(
                "services.uploader.subprocess.run", return_value=_mock_probe_result(format_name=fmt_name)
            ):
                res = asyncio.run(save_uploaded_video(uf))
            self.assertTrue(res.success, f"Failed for {fname}: {res.reason}")
            self.assertEqual(res.status_code, 200)
            self.assertTrue(res.filename.endswith(expected_ext))
            saved = DOWNLOADS_DIR / res.filename
            self.assertTrue(saved.exists())
            self._created_files.append(saved)
            self.assertEqual(res.duration, 45.0)
            self.assertEqual(res.width, 1920)
            self.assertEqual(res.height, 1080)

    def test_oversized_upload_returns_413_and_cleans_temp(self):
        # Set 1 MB limit and upload ~1.25 MB
        oversized = MP4_HEADER + b"\x00" * (1300 * 1024)
        uf = _make_upload_file("big.mp4", oversized, content_type="video/mp4")
        with patch.dict(os.environ, {"MAX_UPLOAD_MB": "1"}):
            res = asyncio.run(save_uploaded_video(uf))
        self.assertFalse(res.success)
        self.assertEqual(res.status_code, 413)
        self.assertIn("1 MB", res.reason)

    def test_fake_mp4_returns_422(self):
        fake_data = b"This is plain text pretending to be an MP4 file."
        self.assertFalse(validate_container_signature(fake_data, ".mp4"))
        uf = _make_upload_file("fake.mp4", fake_data, content_type="video/mp4")
        res = asyncio.run(save_uploaded_video(uf))
        self.assertFalse(res.success)
        self.assertEqual(res.status_code, 422)
        self.assertIn("header", res.reason.lower())

    def test_empty_file_rejected(self):
        uf = _make_upload_file("empty.mp4", b"", content_type="video/mp4")
        res = asyncio.run(save_uploaded_video(uf))
        self.assertFalse(res.success)
        self.assertEqual(res.status_code, 422)
        self.assertIn("empty", res.reason.lower())

    def test_corrupted_video_rejected_by_ffprobe(self):
        uf = _make_upload_file("corrupt.mp4", MP4_HEADER + b"\xff" * 200, content_type="video/mp4")
        with patch("services.uploader.ffprobe_path", return_value="ffprobe"), patch(
            "services.uploader.subprocess.run", return_value=_mock_probe_result(returncode=1)
        ):
            res = asyncio.run(save_uploaded_video(uf))
        self.assertFalse(res.success)
        self.assertEqual(res.status_code, 422)
        self.assertIn("corrupted", res.reason.lower())

    def test_audio_only_file_rejected(self):
        uf = _make_upload_file("audio_only.mp4", MP4_HEADER + b"\x00" * 200, content_type="video/mp4")
        audio_streams = [{"codec_type": "audio", "duration": "60.0"}]
        with patch("services.uploader.ffprobe_path", return_value="ffprobe"), patch(
            "services.uploader.subprocess.run",
            return_value=_mock_probe_result(streams=audio_streams, duration="60.0"),
        ):
            res = asyncio.run(save_uploaded_video(uf))
        self.assertFalse(res.success)
        self.assertEqual(res.status_code, 422)
        self.assertIn("no video stream", res.reason.lower())

    def test_short_duration_video_rejected(self):
        uf = _make_upload_file("short.mp4", MP4_HEADER + b"\x00" * 200, content_type="video/mp4")
        with patch("services.uploader.ffprobe_path", return_value="ffprobe"), patch(
            "services.uploader.subprocess.run",
            return_value=_mock_probe_result(duration="12.5"),
        ):
            res = asyncio.run(save_uploaded_video(uf))
        self.assertFalse(res.success)
        self.assertEqual(res.status_code, 422)
        self.assertIn("too short", res.reason.lower())

    def test_missing_permission_returns_403_via_asgi(self):
        status_code, data = asyncio.run(
            _asgi_post_multipart(
                path="/upload",
                field_filename="sample.mp4",
                file_bytes=MP4_HEADER + b"\x00" * 100,
                content_type="video/mp4",
                confirmed_permission="false",
            )
        )
        self.assertEqual(status_code, 403)
        self.assertIn("permission", data["detail"].lower())

    def test_filename_collision_prevention(self):
        payload = MP4_HEADER + b"\x00" * 256
        with patch("services.uploader.ffprobe_path", return_value="ffprobe"), patch(
            "services.uploader.subprocess.run", return_value=_mock_probe_result()
        ):
            r1 = asyncio.run(save_uploaded_video(_make_upload_file("same_name.mp4", payload)))
            r2 = asyncio.run(save_uploaded_video(_make_upload_file("same_name.mp4", payload)))

        self.assertTrue(r1.success and r2.success)
        self.assertNotEqual(r1.filename, r2.filename)
        p1, p2 = DOWNLOADS_DIR / r1.filename, DOWNLOADS_DIR / r2.filename
        self.assertTrue(p1.exists() and p2.exists())
        self._created_files.extend([p1, p2])

    def test_path_traversal_protection(self):
        bad_names = ["../evil.mp4", "..\\evil.mp4", "dir/evil.mp4", "dir\\evil.mp4", "bad\x00.mp4"]
        for bad in bad_names:
            valid, _ext, reason = validate_upload_filename_and_mime(bad, "video/mp4")
            self.assertFalse(valid, f"Expected path traversal rejection for {bad!r}")
            self.assertTrue(reason)

            uf = _make_upload_file(bad, MP4_HEADER + b"\x00" * 100)
            res = asyncio.run(save_uploaded_video(uf))
            self.assertFalse(res.success)
            self.assertEqual(res.status_code, 422)

    def test_temp_cleanup_on_unexpected_read_failure(self):
        broken_file = MagicMock(spec=UploadFile)
        broken_file.filename = "crash.mp4"
        broken_file.content_type = "video/mp4"

        async def broken_read(_size):
            raise IOError("Simulated client disconnect")

        broken_file.read = broken_read
        broken_file.close = MagicMock(return_value=asyncio.sleep(0))

        res = asyncio.run(save_uploaded_video(broken_file))
        self.assertFalse(res.success)
        self.assertEqual(res.status_code, 500)

    def test_real_ffprobe_and_asgi_upload_integration_and_existing_apis(self):
        ffmpeg = ffmpeg_path()
        ffprobe = ffprobe_path()
        if not ffmpeg or not ffprobe:
            self.skipTest("FFmpeg/FFprobe not installed on PATH")

        # Create tiny valid 22s synthetic MP4 using FFmpeg
        tmp_fixture = DOWNLOADS_DIR / "_fixture_22s_test.mp4"
        self._created_files.append(tmp_fixture)
        proc = subprocess.run(
            [
                ffmpeg, "-y",
                "-f", "lavfi", "-i", "color=c=black:s=320x240:d=22",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                str(tmp_fixture),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"FFmpeg fixture failed: {proc.stderr[-300:]}")
        fixture_bytes = tmp_fixture.read_bytes()
        tmp_fixture.unlink(missing_ok=True)

        # Upload via real ASGI FastAPI POST /upload
        status_code, body = asyncio.run(
            _asgi_post_multipart(
                path="/upload",
                field_filename="real_sample.mp4",
                file_bytes=fixture_bytes,
                content_type="video/mp4",
                confirmed_permission="true",
            )
        )
        self.assertEqual(status_code, 200, f"Unexpected upload response: {body}")
        self.assertEqual(body["status"], "success")
        saved_name = body["filename"]
        saved_path = DOWNLOADS_DIR / saved_name
        self.assertTrue(saved_path.exists())
        self._created_files.append(saved_path)
        self.assertGreaterEqual(body["duration"], 20.0)
        self.assertEqual(body["width"], 320)
        self.assertEqual(body["height"], 240)

        # Verify existing GET /video-info/{filename} works seamlessly with uploaded file
        info_resp = get_video_info_endpoint(saved_name)
        self.assertTrue(info_resp.is_supported)
        self.assertEqual(info_resp.filename, saved_name)

        # Verify shared clipping pre-flight and POST /process endpoint accept uploaded file
        ok_clip, clip_err = validate_clip_request(saved_name, clip_count=1, clip_duration=20)
        self.assertTrue(ok_clip, f"validate_clip_request failed for uploaded video: {clip_err}")
        with patch("main.task_manager.submit_task", return_value="test-task-123"):
            proc_resp = process_video_endpoint(
                ProcessRequest(filename=saved_name, clip_count=1, clip_duration=20, detection_mode="ai")
            )
        self.assertEqual(proc_resp.status, "queued")
        self.assertEqual(proc_resp.filename, saved_name)

        # Verify existing POST /download permission guard remains intact
        with self.assertRaises(HTTPException) as ctx:
            download_video_endpoint(
                DownloadRequest(url="https://www.youtube.com/watch?v=jNQXAC9IVRw", confirmed_permission=False)
            )
        self.assertEqual(ctx.exception.status_code, 403)


if __name__ == "__main__":
    unittest.main()
