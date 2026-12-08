"""Small local fixtures exercise MUSAN download/resume and safe tar extraction."""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import threading
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("musan_download", Path(__file__).resolve().parents[1] / "add_back/download_musan.py")
downloader = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(downloader)


def make_tar(extra=()):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for category in ("noise", "music", "speech"):
            contents = b"small waveform fixture " + category.encode()
            member = tarfile.TarInfo(f"musan/{category}/source/test.wav")
            member.size = len(contents)
            archive.addfile(member, io.BytesIO(contents))
        license_text = b"Preserve the original source license"
        member = tarfile.TarInfo("musan/noise/source/LICENSE")
        member.size = len(license_text)
        archive.addfile(member, io.BytesIO(license_text))
        for name, kind in extra:
            member = tarfile.TarInfo(name)
            member.type = kind
            if kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                member.linkname = "../../outside"
            if kind == tarfile.REGTYPE:
                member.size = 1
                archive.addfile(member, io.BytesIO(b"x"))
            else:
                archive.addfile(member)
    return stream.getvalue()


class ExtractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.archive = self.root / "fixture.tar.gz"
        self.archive.write_bytes(make_tar())

    def tearDown(self):
        self.temp.cleanup()

    def test_verified_install_preserves_original_license_and_records_provenance(self):
        expected = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        provenance = downloader.verify_archive(self.archive, expected)
        destination = self.root / "prepared"
        result = downloader.extract_archive(self.archive, destination, {"url": "fixture", **provenance})
        self.assertEqual(result["files_by_category"], {"noise": 1, "music": 1, "speech": 1})
        self.assertEqual((destination / "noise/source/LICENSE").read_bytes(), b"Preserve the original source license")
        self.assertEqual(json.loads((destination / ".download-provenance.json").read_text())["sha256"], expected)
        self.assertFalse(list(self.root.glob(".musan-extract-*")))
        original = (destination / "noise/source/test.wav").read_bytes()
        with self.assertRaisesRegex(FileExistsError, "already exists"):
            downloader.extract_archive(self.archive, destination, provenance)
        self.assertEqual((destination / "noise/source/test.wav").read_bytes(), original)

    def test_checksum_mismatch_rejected(self):
        for kind in ("sha256", "md5"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "checksum mismatch"):
                downloader.verify_archive(self.archive, **{"expected_" + kind: "0" * (64 if kind == "sha256" else 32)})

    def test_unsafe_members_are_never_published(self):
        cases = [("../outside", tarfile.REGTYPE), ("/outside", tarfile.REGTYPE),
                 ("musan/noise/../../outside", tarfile.REGTYPE),
                 ("C:/outside", tarfile.REGTYPE), ("musan/noise\\outside", tarfile.REGTYPE),
                 ("musan/link", tarfile.SYMTYPE), ("musan/hard", tarfile.LNKTYPE),
                 ("musan/device", tarfile.CHRTYPE), ("musan/fifo", tarfile.FIFOTYPE),
                 ("musan/noise/source/test.wav", tarfile.REGTYPE),
                 ("musan/noise/source/TEST.wav", tarfile.REGTYPE),
                 ("musan/.download-provenance.json", tarfile.REGTYPE),
                 ("./musan/.download-provenance.json", tarfile.REGTYPE)]
        destination = self.root / "prepared"
        for name, kind in cases:
            self.archive.write_bytes(make_tar([(name, kind)]))
            with self.subTest(name=name), self.assertRaises((ValueError, OSError)):
                downloader.extract_archive(self.archive, destination, {})
            self.assertFalse(destination.exists())
            self.assertFalse(list(self.root.glob(".musan-extract-*")))
        self.assertFalse((self.root / "outside").exists())

    def test_incomplete_structure_is_not_published(self):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            member = tarfile.TarInfo("musan/noise/only.wav")
            member.size = 1
            archive.addfile(member, io.BytesIO(b"x"))
        self.archive.write_bytes(stream.getvalue())
        with self.assertRaisesRegex(ValueError, "complete MUSAN"):
            downloader.extract_archive(self.archive, self.root / "prepared", {})
        self.assertFalse((self.root / "prepared").exists())

    def test_existing_destination_fails_before_network(self):
        destination = self.root / "existing"
        destination.mkdir()
        with patch.object(downloader, "urlopen", side_effect=AssertionError("must not download")):
            with self.assertRaisesRegex(FileExistsError, "no download"):
                downloader.main(["--dest", str(destination)])


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.payload = make_tar()
        self.sha256 = hashlib.sha256(self.payload).hexdigest()
        self.archive = self.root / "cached.tar.gz"
        self.requests = []
        self.fail_once = True
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                range_header = self.headers.get("Range")
                owner.requests.append((self.path, range_header, self.headers.get("If-Range")))
                start = int(range_header.split("=")[1].split("-")[0]) if range_header else 0
                if start == len(owner.payload):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(owner.payload)}")
                    self.end_headers()
                    return
                resume = bool(range_header) and self.path != "/ignore"
                if resume:
                    self.send_response(206)
                    declared_start = start + 1 if self.path == "/bad-range" else start
                    self.send_header("Content-Range", f"bytes {declared_start}-{len(owner.payload) - 1}/{len(owner.payload)}")
                else:
                    self.send_response(200)
                    start = 0
                content = owner.payload[start:]
                self.send_header("Content-Length", str(len(content)))
                self.send_header("ETag", '"changed"' if self.path == "/changed" else '"fixed-fixture"')
                self.end_headers()
                if self.path == "/interrupt" and owner.fail_once:
                    owner.fail_once = False
                    self.wfile.write(content[:len(content) // 2])
                    self.wfile.flush()
                    self.close_connection = True
                else:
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

    def partial(self, route, length):
        path = self.archive.with_name(self.archive.name + ".part")
        path.write_bytes(self.payload[:length])
        metadata = {"url": self.base + route, "expected_sha256": self.sha256,
                    "expected_md5": None, "etag": '"fixed-fixture"'}
        self.archive.with_name(self.archive.name + ".part.json").write_text(json.dumps(metadata))
        return path

    def test_interrupted_download_resumes_and_verified_cache_needs_no_network(self):
        url = self.base + "/interrupt"
        with self.assertRaises(OSError):
            downloader.download_archive(url, self.archive, self.sha256)
        partial = self.archive.with_name(self.archive.name + ".part")
        size = partial.stat().st_size
        self.assertGreater(size, 0)
        self.assertFalse(self.archive.exists())
        result = downloader.download_archive(url, self.archive, self.sha256)
        self.assertEqual(self.requests[-1][1:], (f"bytes={size}-", '"fixed-fixture"'))
        self.assertEqual(result["sha256"], self.sha256)
        self.assertEqual(self.archive.read_bytes(), self.payload)
        self.assertFalse(partial.exists())
        with patch.object(downloader, "urlopen", side_effect=AssertionError("cache should avoid network")):
            self.assertEqual(downloader.download_archive(url, self.archive, self.sha256), result)

    def test_server_ignoring_range_restarts_without_appending(self):
        self.partial("/ignore", 17)
        downloader.download_archive(self.base + "/ignore", self.archive, self.sha256)
        self.assertEqual(self.archive.read_bytes(), self.payload)

    def test_wrong_content_range_preserves_partial_and_does_not_publish(self):
        path = self.partial("/bad-range", 17)
        with self.assertRaisesRegex(ValueError, "Content-Range"):
            downloader.download_archive(self.base + "/bad-range", self.archive, self.sha256)
        self.assertEqual(path.read_bytes(), self.payload[:17])
        self.assertFalse(self.archive.exists())

    def test_complete_partial_requires_pinned_digest_to_recover_416(self):
        self.partial("/complete", len(self.payload))
        result = downloader.download_archive(self.base + "/complete", self.archive, self.sha256)
        self.assertEqual(result["sha256"], self.sha256)
        self.assertEqual(self.archive.read_bytes(), self.payload)

    def test_changed_etag_cannot_be_appended_to_existing_partial(self):
        path = self.partial("/changed", 17)
        with self.assertRaisesRegex(ValueError, "changed ETag"):
            downloader.download_archive(self.base + "/changed", self.archive, self.sha256)
        self.assertEqual(path.read_bytes(), self.payload[:17])
        self.assertFalse(self.archive.exists())

    def test_different_url_does_not_reuse_partial_bytes(self):
        self.partial("/old", 17)
        downloader.download_archive(self.base + "/new", self.archive, self.sha256)
        self.assertIsNone(self.requests[-1][1])
        self.assertEqual(self.archive.read_bytes(), self.payload)

    def test_checksum_failure_keeps_partial_without_promoting_cache(self):
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            downloader.download_archive(self.base + "/data", self.archive, "0" * 64)
        self.assertFalse(self.archive.exists())
        self.assertTrue(self.archive.with_name(self.archive.name + ".part").exists())


if __name__ == "__main__":
    unittest.main()
