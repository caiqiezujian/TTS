"""Real local HTTP/Range tests for reproducible reference library restoration."""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
from pathlib import Path
import re
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import soundfile as sf


SPEC = importlib.util.spec_from_file_location("voice_download", Path(__file__).resolve().parents[1] / "scripts" / "download_public_voices.py")
downloader = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(downloader)


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        waveform = (np.sin(np.arange(4800) * 2 * np.pi * 220 / 48000) * .1).astype(np.float32)
        stream = io.BytesIO()
        sf.write(stream, np.stack([waveform, waveform], axis=-1), 48000, format="WAV", subtype="PCM_16")
        self.source = stream.getvalue()
        self.expected = downloader.convert_audio(self.source)
        samples, rate = sf.read(io.BytesIO(self.expected), dtype="int16")
        self.assertEqual(rate, 24000)
        self.pcm_hash = hashlib.sha256(np.asarray(samples, dtype="<i2").tobytes()).hexdigest()
        zipped = io.BytesIO()
        with zipfile.ZipFile(zipped, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("voices/source.wav", self.source)
            archive.writestr("unrelated.bin", bytes(1024 * 1024))
        self.archive = zipped.getvalue()
        self.requests = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                owner.requests.append((self.path, self.headers.get("Range")))
                content = owner.archive if self.path in {"/archive.zip", "/ignore-range.zip"} else owner.source
                if self.path == "/bad.wav":
                    content = b"not the locked source"
                range_header = self.headers.get("Range")
                if range_header and self.path != "/ignore-range.zip":
                    match = re.fullmatch(r"bytes=(\d+)-(\d+)", range_header)
                    start, end = map(int, match.groups())
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(content)}")
                    content = content[start:end + 1]
                else:
                    self.send_response(200)
                self.send_header("Content-Length", str(len(content)))
                self.send_header("ETag", '"fixed-fixture"')
                self.end_headers()
                self.wfile.write(content)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temp.cleanup()

    def entry(self):
        return {"voice_id": "en/test", "relative_audio": "en/test.wav", "language": "English",
                "transcript": "This is a reference.", "source_url": self.base + "/source.wav",
                "source_sha256": downloader.sha256(self.source), "output_sha256": downloader.sha256(self.expected),
                "output_pcm_sha256": self.pcm_hash, "output_frames": 2400}

    def lock(self, entry):
        path = self.directory / "lock.json"
        path.write_text(json.dumps({"schema_version": 1, "target_sample_rate": 24000, "voices": [entry]}), encoding="utf-8")
        return path

    def test_http_conversion_resume_and_offline_verify(self):
        root = self.directory / "voices"
        lock = self.lock(self.entry())
        result = downloader.run_import(lock, root)
        self.assertEqual(result["downloaded"], 1)
        self.assertEqual((root / "en/test.txt").read_bytes(), b"This is a reference.\n")
        count = len(self.requests)
        with patch.object(downloader, "_request_bytes", side_effect=AssertionError("network must not be used")):
            self.assertEqual(downloader.run_import(lock, root)["skipped"], 1)
            self.assertEqual(downloader.run_import(lock, root, verify_only=True)["verified"], 1)
        self.assertEqual(count, len(self.requests))

    def test_range_zip_member_roundtrip_and_range_required(self):
        url = self.base + "/archive.zip"
        extracted = downloader.fetch_zip_member(url, "voices/source.wav", len(self.archive))
        self.assertEqual(extracted, self.source)
        self.assertTrue(all(header is not None for path, header in self.requests if path == "/archive.zip"))
        with self.assertRaisesRegex(ValueError, "honor HTTP Range"):
            downloader.fetch_zip_member(self.base + "/ignore-range.zip", "voices/source.wav", len(self.archive))

    def test_hash_failure_uses_next_mirror(self):
        entry = self.entry()
        entry["source"] = {"type": "http", "urls": [self.base + "/bad.wav", self.base + "/source.wav"],
                           "sha256": entry["source_sha256"]}
        self.assertEqual(downloader.fetch_source(entry), self.source)
        self.assertEqual([path for path, _ in self.requests], ["/bad.wav", "/source.wav"])

    def test_locked_zip_offsets_skip_central_directory_and_check_member_name(self):
        with zipfile.ZipFile(io.BytesIO(self.archive)) as archive:
            info = archive.getinfo("voices/source.wav")
        locked = {key: getattr(info, key) for key in ("header_offset", "compress_size", "file_size", "compress_type", "flag_bits")}
        locked["crc32"] = info.CRC
        with patch.object(downloader, "_archive_index", side_effect=AssertionError("must not load central directory")):
            actual = downloader.fetch_zip_member(self.base + "/archive.zip", info.filename, len(self.archive), locked)
        self.assertEqual(actual, self.source)
        with self.assertRaisesRegex(ValueError, "expected member"):
            downloader.fetch_zip_member(self.base + "/archive.zip", "wrong.wav", len(self.archive), locked)

    def test_wrong_source_or_conversion_hash_never_installs(self):
        root = self.directory / "voices"
        entry = self.entry()
        entry["source_sha256"] = "0" * 64
        result = downloader.run_import(self.lock(entry), root)
        self.assertEqual(result["failed"], 1)
        self.assertFalse((root / "en/test.wav").exists())
        entry = self.entry()
        entry["output_pcm_sha256"] = "0" * 64
        result = downloader.run_import(self.lock(entry), root)
        self.assertEqual(result["failed"], 1)
        self.assertFalse((root / "en/test.wav").exists())

    def test_existing_custom_audio_or_transcript_never_overwritten(self):
        root = self.directory / "voices"
        target = root / "en/test.wav"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"custom voice must survive")
        entry = self.entry()
        result = downloader.run_import(self.lock(entry), root)
        self.assertEqual(result["failed"], 1)
        self.assertEqual(target.read_bytes(), b"custom voice must survive")
        target.unlink()
        transcript = target.with_suffix(".txt")
        transcript.write_text("Custom transcript.", encoding="utf-8")
        result = downloader.run_import(self.lock(entry), root)
        self.assertEqual(result["failed"], 1)
        self.assertEqual(transcript.read_text(), "Custom transcript.")
        self.assertFalse(target.exists())

    def test_unsafe_paths_and_duplicate_ids_rejected_before_download(self):
        for path in ("../outside.wav", "/absolute.wav", "D:/outside.wav", "en\\outside.wav"):
            entry = self.entry()
            entry["relative_audio"] = path
            with self.assertRaises(ValueError):
                downloader.load_lock(self.lock(entry), self.directory / "voices")
        path = self.lock(self.entry())
        value = json.loads(path.read_text())
        value["voices"].append(dict(value["voices"][0]))
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            downloader.load_lock(path, self.directory / "voices")
        self.assertFalse(self.requests)

    def test_pcm_hash_accepts_header_only_difference_and_checks_transcript(self):
        entry = self.entry()
        entry["output_sha256"] = "0" * 64
        # PCM is the portable identity; a different WAV header hash is allowed.
        downloader._check_audio(self.expected, entry, 24000)
        root = self.directory / "voices"
        target = root / "en/test.wav"
        target.parent.mkdir(parents=True)
        target.write_bytes(self.expected)
        target.with_suffix(".txt").write_bytes(b"This is a reference.\r\n")
        result = downloader.run_import(self.lock(entry), root, verify_only=True)
        self.assertEqual(result["verified"], 1)


if __name__ == "__main__":
    unittest.main()
