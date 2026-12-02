"""
Unit tests for backend/services/downloader.py
Tests:
- Granular error classification (bot verification vs private vs login vs network vs unavailable vs rate-limited)
- Configuration verification (IPv4 binding, JS runtimes, player client fallbacks)
- URL extraction and safe filename generation
- Cache hit detection and completed video preservation
"""

import sys
import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from services.downloader import (
    classify_youtube_error,
    _is_non_retryable_error,
    _get_base_ydl_opts,
    _get_js_runtimes,
    _get_impersonate_target,
    _YtDlpLogger,
    PRIMARY_PLAYER_CLIENTS,
    FALLBACK_PLAYER_CLIENTS,
    DEFAULT_REMOTE_COMPONENTS,
    _build_format_selector,
    safe_filename,
    extract_video_id,
    download_video,
    DownloadResult,
)


class TestDownloaderClassification(unittest.TestCase):
    """Verifies that YouTube errors are accurately categorized without misclassifying as private videos."""

    def test_bot_verification_errors(self):
        err1 = Exception("ERROR: [youtube] dQw4w9WgXcQ: Sign in to confirm you're not a bot. This helps protect our community.")
        err2 = Exception("ERROR: [youtube] dQw4w9WgXcQ: Sign in to confirm you’re not a bot.")
        err3 = Exception("YouTube is requiring a captcha challenge before playback. errorScreen playerCaptchaViewModel")

        for err in [err1, err2, err3]:
            res = classify_youtube_error(err)
            self.assertIn("bot verification", res.lower())
            self.assertNotIn("private", res.lower())

    def test_private_video_errors(self):
        err1 = Exception("ERROR: [youtube] dQw4w9WgXcQ: Private video. Sign in if you've been granted access to this video")
        err2 = Exception("This video is private")

        for err in [err1, err2]:
            res = classify_youtube_error(err)
            self.assertIn("private", res.lower())
            self.assertNotIn("bot verification", res.lower())

    def test_login_and_age_gated_errors(self):
        err1 = Exception("ERROR: [youtube] dQw4w9WgXcQ: Sign in to confirm your age. This video may be inappropriate for some users.")
        err2 = Exception("This video is age-restricted and requires sign in.")
        err3 = Exception("Join this channel to get access to members-only perks")

        for err in [err1, err2, err3]:
            res = classify_youtube_error(err)
            self.assertIn("requires signing in", res.lower())
            self.assertNotIn("bot verification", res.lower())

    def test_unavailable_and_deleted_errors(self):
        err1 = Exception("ERROR: [youtube] dQw4w9WgXcQ: Video unavailable")
        err2 = Exception("This video is not available")
        err3 = Exception("This video has been removed by the uploader")

        for err in [err1, err2, err3]:
            res = classify_youtube_error(err)
            self.assertTrue(
                "unavailable" in res.lower() or "removed" in res.lower() or "deleted" in res.lower(),
                f"Unexpected classification for {err}: {res}"
            )
            self.assertNotIn("private", res.lower())

    def test_geo_restricted_errors(self):
        err = Exception("The uploader has not made this video available in your country")
        res = classify_youtube_error(err)
        self.assertIn("geographic", res.lower())
        self.assertNotIn("private", res.lower())

    def test_rate_limit_errors(self):
        err1 = Exception("ERROR: HTTP Error 429: Too Many Requests")
        err2 = Exception("This content isn't available, try again later. The current session has been rate-limited by YouTube")

        for err in [err1, err2]:
            res = classify_youtube_error(err)
            self.assertIn("rate limit", res.lower())
            self.assertNotIn("private", res.lower())

    def test_http_403_errors(self):
        err1 = Exception("ERROR: unable to download API page: HTTP Error 403: Forbidden")
        err2 = Exception("HTTP Error 403: Forbidden")
        for err in [err1, err2]:
            res = classify_youtube_error(err)
            self.assertIn("403", res)
            self.assertNotIn("private", res.lower())

        res_warn = classify_youtube_error(
            Exception("Failed to extract any player response"),
            ydl_warnings=["[youtube] dQw4w9WgXcQ: Unable to download API page: HTTP Error 403: Forbidden"],
        )
        self.assertIn("403", res_warn)
        self.assertNotIn("private", res_warn.lower())

    def test_non_retryable_marker_detection(self):
        self.assertTrue(_is_non_retryable_error(Exception("HTTP Error 429: Too Many Requests")))
        self.assertTrue(_is_non_retryable_error(Exception("HTTP Error 403: Forbidden")))
        self.assertTrue(
            _is_non_retryable_error(
                Exception("Failed to extract any player response"),
                ydl_messages=["Unable to download API page: HTTP Error 429: Too Many Requests"],
            )
        )
        self.assertFalse(_is_non_retryable_error(Exception("The read operation timed out")))
        self.assertFalse(_is_non_retryable_error(Exception("Connection reset by peer")))

    def test_network_connection_errors(self):
        err1 = Exception("<urllib3.connection.HTTPSConnection>: Failed to establish a new connection: [Errno 11001] getaddrinfo failed")
        err2 = Exception("Connection refused: [WinError 10060] The connection timed out")

        for err in [err1, err2]:
            res = classify_youtube_error(err)
            self.assertIn("network error", res.lower())
            self.assertNotIn("private", res.lower())

    def test_size_limit_errors(self):
        err = Exception("File is larger than max-filesize (550000000 > 524288000)")
        res = classify_youtube_error(err)
        self.assertIn("size limit", res.lower())

    def test_player_response_failure_and_ip_block(self):
        err1 = Exception("ERROR: [youtube] dQw4w9WgXcQ: Failed to extract any player response")
        res1 = classify_youtube_error(err1)
        self.assertIn("playable response", res1.lower())
        self.assertNotIn("private", res1.lower())

        err2 = Exception("All player responses are invalid. Your IP is likely being blocked by Youtube")
        res2 = classify_youtube_error(err2)
        self.assertIn("blocked", res2.lower())
        self.assertNotIn("private", res2.lower())

    def test_warnings_prioritize_underlying_cause(self):
        err = Exception("ERROR: [youtube] dQw4w9WgXcQ: Failed to extract any player response")
        warnings = ["[youtube] dQw4w9WgXcQ: Sign in to confirm you're not a bot."]
        res = classify_youtube_error(err, ydl_warnings=warnings)
        self.assertIn("bot verification", res.lower())


class TestDownloaderConfiguration(unittest.TestCase):
    """Verifies that yt-dlp is configured with IPv4, detected JS runtimes, client fallbacks, and logger."""

    def test_get_js_runtimes(self):
        runtimes = _get_js_runtimes()
        self.assertIsInstance(runtimes, dict)
        # Node.js is installed on this Windows PC
        self.assertIn("node", runtimes)
        self.assertIn("path", runtimes["node"])

    @patch("services.downloader._find_js_runtime", return_value=None)
    def test_get_js_runtimes_empty_when_missing(self, _mock_find):
        runtimes = _get_js_runtimes()
        self.assertEqual(runtimes, {})

    def test_get_base_ydl_opts(self):
        ydl_logger = _YtDlpLogger()
        opts = _get_base_ydl_opts(ydl_logger=ydl_logger, use_impersonate=True)
        self.assertEqual(opts.get("source_address"), "0.0.0.0")  # Force IPv4
        self.assertIn("js_runtimes", opts)
        self.assertIn("node", opts["js_runtimes"])
        self.assertEqual(opts.get("remote_components"), set(DEFAULT_REMOTE_COMPONENTS))
        self.assertIs(opts.get("logger"), ydl_logger)
        self.assertEqual(opts["extractor_args"]["youtube"]["player_client"], PRIMARY_PLAYER_CLIENTS)

    @patch("services.downloader.importlib.util.find_spec", return_value=None)
    def test_impersonate_skipped_safely_when_curl_cffi_missing(self, _mock_spec):
        self.assertIsNone(_get_impersonate_target())
        opts = _get_base_ydl_opts(use_impersonate=True)
        self.assertNotIn("impersonate", opts)

    def test_ytdlp_logger_captures_warnings_and_errors(self):
        ydl_logger = _YtDlpLogger(max_entries=3)
        ydl_logger.warning("warn 1")
        ydl_logger.warning("warn 2")
        ydl_logger.error("err 1")
        self.assertEqual(ydl_logger.warnings, ["warn 1", "warn 2"])
        self.assertEqual(ydl_logger.errors, ["err 1"])
        self.assertEqual(ydl_logger.combined_messages(), ["warn 1", "warn 2", "err 1"])

    def test_safe_filename(self):
        fn = safe_filename("A Crazy Video! (1080p) / Best Moments", "dQw4w9WgXcQ")
        self.assertTrue(fn.endswith("_dQw4w9WgXcQ.mp4"))
        self.assertNotIn("/", fn)
        self.assertNotIn("!", fn)
        self.assertNotIn("(", fn)

    def test_extract_video_id(self):
        self.assertEqual(extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ"), "dQw4w9WgXcQ")
        self.assertEqual(extract_video_id("https://youtu.be/dQw4w9WgXcQ"), "dQw4w9WgXcQ")
        self.assertEqual(extract_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ"), "dQw4w9WgXcQ")
        self.assertEqual(extract_video_id("dQw4w9WgXcQ"), "dQw4w9WgXcQ")


class TestDownloaderCache(unittest.TestCase):
    """Verifies caching and retry classification behavior."""

    @patch("services.downloader.find_completed_video")
    def test_cached_video_returns_without_network(self, mock_find):
        mock_file = MagicMock(spec=Path)
        mock_file.name = "Test_Video_dQw4w9WgXcQ.mp4"
        mock_file.stem = "Test_Video_dQw4w9WgXcQ"
        mock_stat = MagicMock()
        mock_stat.st_size = 1234567
        mock_file.stat.return_value = mock_stat
        mock_find.return_value = mock_file

        res = download_video("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        self.assertTrue(res.success)
        self.assertEqual(res.filename, "Test_Video_dQw4w9WgXcQ.mp4")
        self.assertEqual(res.file_size, 1234567)

    @patch("services.downloader.time.sleep")
    @patch("services.downloader.find_completed_video", return_value=None)
    @patch("yt_dlp.YoutubeDL")
    def test_no_fallback_retry_on_http_429(self, mock_ydl_cls, _mock_find, mock_sleep):
        seen_clients = []

        def side_effect(opts):
            seen_clients.append(opts["extractor_args"]["youtube"]["player_client"])
            instance = MagicMock()
            instance.__enter__.return_value = instance
            opts["logger"].warning("[youtube] abcdefghijk: Unable to download API page: HTTP Error 429: Too Many Requests")
            instance.extract_info.side_effect = Exception("Failed to extract any player response")
            return instance

        mock_ydl_cls.side_effect = side_effect
        res = download_video("https://www.youtube.com/watch?v=abcdefghijk")

        self.assertFalse(res.success)
        self.assertEqual(seen_clients, [PRIMARY_PLAYER_CLIENTS])
        mock_sleep.assert_not_called()
        self.assertIn("rate limit", res.reason.lower())

    @patch("services.downloader.time.sleep")
    @patch("services.downloader.find_completed_video", return_value=None)
    @patch("yt_dlp.YoutubeDL")
    def test_no_fallback_retry_on_http_403(self, mock_ydl_cls, _mock_find, mock_sleep):
        seen_clients = []

        def side_effect(opts):
            seen_clients.append(opts["extractor_args"]["youtube"]["player_client"])
            instance = MagicMock()
            instance.__enter__.return_value = instance
            opts["logger"].warning("[youtube] abcdefghijk: Unable to download API page: HTTP Error 403: Forbidden")
            instance.extract_info.side_effect = Exception("Failed to extract any player response")
            return instance

        mock_ydl_cls.side_effect = side_effect
        res = download_video("https://www.youtube.com/watch?v=abcdefghijk")

        self.assertFalse(res.success)
        self.assertEqual(seen_clients, [PRIMARY_PLAYER_CLIENTS])
        mock_sleep.assert_not_called()
        self.assertIn("403", res.reason)

    @patch("services.downloader.time.sleep")
    @patch("services.downloader.find_completed_video", return_value=None)
    @patch("yt_dlp.YoutubeDL")
    def test_temporary_network_failure_triggers_fallback_clients_retry(self, mock_ydl_cls, _mock_find, mock_sleep):
        seen_clients = []

        def side_effect(opts):
            seen_clients.append(opts["extractor_args"]["youtube"]["player_client"])
            instance = MagicMock()
            instance.__enter__.return_value = instance
            instance.extract_info.side_effect = Exception("The read operation timed out")
            return instance

        mock_ydl_cls.side_effect = side_effect
        res = download_video("https://www.youtube.com/watch?v=abcdefghijk")

        self.assertFalse(res.success)
        self.assertEqual(seen_clients, [PRIMARY_PLAYER_CLIENTS, FALLBACK_PLAYER_CLIENTS])
        mock_sleep.assert_called_once()
        self.assertIn("network error", res.reason.lower())

    @patch("services.downloader.time.sleep")
    @patch("services.downloader._is_valid_video_file", return_value=True)
    @patch("services.downloader.find_completed_video", return_value=None)
    @patch("yt_dlp.YoutubeDL")
    def test_download_reuses_extracted_info_without_duplicate_extract(
        self, mock_ydl_cls, _mock_find, _mock_valid, mock_sleep
    ):
        instances = []

        def side_effect(opts):
            instance = MagicMock()
            instance.__enter__.return_value = instance
            if "paths" not in opts:
                instance.extract_info.return_value = {
                    "id": "abcdefghijk",
                    "title": "Sample Video",
                    "filesize": 2048,
                    "formats": [{"format_id": "18"}],
                }
            else:
                temp_dir = Path(opts["paths"]["home"])
                (temp_dir / "abcdefghijk.mp4").write_bytes(b"fake-mp4-data")
            instances.append(instance)
            return instance

        mock_ydl_cls.side_effect = side_effect
        res = None
        try:
            res = download_video("https://www.youtube.com/watch?v=abcdefghijk")

            self.assertTrue(res.success)
            self.assertEqual(res.filename, "Sample_Video_abcdefghijk.mp4")
            self.assertEqual(res.file_size, len(b"fake-mp4-data"))
            self.assertEqual(len(instances), 2)
            instances[0].extract_info.assert_called_once()
            instances[1].process_ie_result.assert_called_once()
            instances[1].download.assert_not_called()
            mock_sleep.assert_not_called()
        finally:
            if res and res.filename:
                (backend_dir / "downloads" / res.filename).unlink(missing_ok=True)

    @patch("services.downloader.time.sleep")
    @patch("services.downloader.find_completed_video", return_value=None)
    @patch("yt_dlp.YoutubeDL")
    def test_no_fallback_retry_on_download_phase_403(self, mock_ydl_cls, _mock_find, mock_sleep):
        seen_clients = []

        def side_effect(opts):
            seen_clients.append(opts["extractor_args"]["youtube"]["player_client"])
            instance = MagicMock()
            instance.__enter__.return_value = instance
            if "paths" not in opts:
                instance.extract_info.return_value = {
                    "id": "abcdefghijk",
                    "title": "Sample Video",
                    "filesize": 2048,
                    "formats": [{"format_id": "18"}],
                }
            else:
                instance.process_ie_result.side_effect = Exception("HTTP Error 403: Forbidden")
            return instance

        mock_ydl_cls.side_effect = side_effect
        res = download_video("https://www.youtube.com/watch?v=abcdefghijk")

        self.assertFalse(res.success)
        self.assertEqual(seen_clients, [PRIMARY_PLAYER_CLIENTS, PRIMARY_PLAYER_CLIENTS])
        mock_sleep.assert_not_called()
        self.assertIn("403", res.reason)

    def test_format_selector_caps_at_1080p_and_downscales_oversized(self):
        fmt_ffmpeg = _build_format_selector(ffmpeg_ok=True)
        self.assertIn("height<=1080", fmt_ffmpeg)
        fmt_no_ffmpeg = _build_format_selector(ffmpeg_ok=False)
        self.assertIn("height<=1080", fmt_no_ffmpeg)

    @patch("services.downloader.time.sleep")
    @patch("services.downloader._is_valid_video_file", return_value=True)
    @patch("services.downloader.find_completed_video", return_value=None)
    @patch("yt_dlp.YoutubeDL")
    def test_oversized_1080p_downselects_720p_in_memory(
        self, mock_ydl_cls, _mock_find, _mock_valid, mock_sleep
    ):
        seen_formats = []

        def side_effect(opts):
            seen_formats.append(opts.get("format", ""))
            instance = MagicMock()
            instance.__enter__.return_value = instance
            if opts.get("noplaylist") and "paths" not in opts:
                if "height<=1080" in opts.get("format", ""):
                    instance.extract_info.return_value = {
                        "id": "abcdefghijk",
                        "title": "Long 4K Video",
                        "filesize": 700 * 1024 * 1024,
                        "formats": [{"format_id": "137"}, {"format_id": "136"}],
                    }
                else:
                    instance.process_ie_result.return_value = {
                        "id": "abcdefghijk",
                        "title": "Long 4K Video",
                        "filesize": 180 * 1024 * 1024,
                        "formats": [{"format_id": "136"}],
                    }
            else:
                temp_dir = Path(opts["paths"]["home"])
                (temp_dir / "abcdefghijk.mp4").write_bytes(b"fake-720p-mp4")
            return instance

        mock_ydl_cls.side_effect = side_effect
        res = None
        try:
            res = download_video("https://www.youtube.com/watch?v=abcdefghijk")
            self.assertTrue(res.success)
            self.assertEqual(res.filename, "Long_4K_Video_abcdefghijk.mp4")
            self.assertTrue(any("height<=720" in f for f in seen_formats))
            mock_sleep.assert_not_called()
        finally:
            if res and res.filename:
                (backend_dir / "downloads" / res.filename).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
