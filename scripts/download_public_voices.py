#!/usr/bin/env python3
"""Restore the checked reference library from pinned, hashed public sources.

Audio stays local. The committed lock records source bytes and normalized PCM
hashes. ZIP sources use HTTP Range and never download the whole archive.
"""
from __future__ import annotations

import argparse
import binascii
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import struct
import sys
import tempfile
import threading
import time
from urllib.parse import urlparse
import zipfile
import zlib

import numpy as np
import soundfile as sf


PROJECT = Path(__file__).resolve().parents[1]
MAX_AUDIO_BYTES = 64 * 1024 * 1024
_LOCAL = threading.local()
_ARCHIVES = {}
_ARCHIVE_LOCK = threading.Lock()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def normalized_text(text):
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def _session():
    import requests
    if not hasattr(_LOCAL, "session"):
        _LOCAL.session = requests.Session()
        _LOCAL.session.headers.update({"User-Agent": "Qwen-TTS-reference-importer/1", "Accept-Encoding": "identity"})
    return _LOCAL.session


def _request_bytes(url, *, byte_range=None, expected_size=None, etag=None, limit=MAX_AUDIO_BYTES):
    if urlparse(url).scheme not in {"http", "https"}:
        raise ValueError("Only public HTTP(S) source URLs are supported")
    headers = {}
    if byte_range is not None:
        start, end = byte_range
        headers["Range"] = f"bytes={start}-{end}"
        if etag and not etag.startswith("W/"):
            headers["If-Range"] = etag
    failure = None
    for attempt in range(3):
        try:
            with _session().get(url, headers=headers, timeout=(12, 90), stream=True) as response:
                if byte_range is not None:
                    # Never consume a full ZIP response if a server ignores Range.
                    if response.status_code != 206:
                        raise ValueError(f"Archive server must honor HTTP Range (got {response.status_code})")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not match or (int(match[1]), int(match[2])) != byte_range:
                        raise ValueError("Unexpected HTTP Content-Range")
                    total = int(match[3])
                    if expected_size is not None and total != expected_size:
                        raise ValueError("Archive size changed from the locked source")
                else:
                    response.raise_for_status()
                    total = None
                stated = response.headers.get("Content-Length")
                if stated and int(stated) > limit:
                    raise ValueError("Source response exceeds the import size limit")
                content = bytearray()
                for block in response.iter_content(256 * 1024):
                    content.extend(block)
                    if len(content) > limit:
                        raise ValueError("Source response exceeds the import size limit")
                if byte_range is not None and len(content) != byte_range[1] - byte_range[0] + 1:
                    raise ValueError("Incomplete HTTP range response")
                return bytes(content), total, response.headers.get("ETag")
        except ValueError:
            raise
        except Exception as exc:
            failure = exc
            if attempt < 2:
                time.sleep(attempt + 1)
    raise RuntimeError(f"Download failed for {url}: {failure}")


class HTTPRangeFile(io.RawIOBase):
    """Small seekable view used by zipfile to read the central directory."""

    def __init__(self, url, size=None):
        super().__init__()
        self.url = url
        probe, discovered_size, self.etag = _request_bytes(url, byte_range=(0, 0), expected_size=size)
        self.size = discovered_size
        self.position = 0
        self._cache_start, self._cache = 0, probe

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        position = offset if whence == io.SEEK_SET else self.position + offset if whence == io.SEEK_CUR else self.size + offset
        if whence not in (io.SEEK_SET, io.SEEK_CUR, io.SEEK_END) or position < 0:
            raise ValueError("Invalid archive seek")
        self.position = position
        return position

    def read(self, size=-1):
        size = self.size - self.position if size < 0 else min(size, self.size - self.position)
        if size <= 0:
            return b""
        if size > MAX_AUDIO_BYTES:
            raise ValueError("ZIP central directory exceeds the supported metadata limit")
        start = self.position
        cache_end = self._cache_start + len(self._cache)
        if not (self._cache_start <= start and start + size <= cache_end):
            end = min(self.size, start + max(size, 128 * 1024)) - 1
            self._cache, _, _ = _request_bytes(self.url, byte_range=(start, end), expected_size=self.size,
                                              etag=self.etag, limit=MAX_AUDIO_BYTES)
            self._cache_start = start
        self.position += size
        offset = start - self._cache_start
        return self._cache[offset:offset + size]


def _archive_index(url, size):
    key = (url, size)
    with _ARCHIVE_LOCK:
        if key not in _ARCHIVES:
            with HTTPRangeFile(url, size) as remote:
                with zipfile.ZipFile(remote) as archive:
                    infos = {info.filename: info for info in archive.infolist()}
                _ARCHIVES[key] = (infos, remote.size, remote.etag)
        return _ARCHIVES[key]


def fetch_zip_member(url, member, size=None, entry_info=None):
    """Read one member with independent Range requests, safe across threads."""
    if entry_info is not None:
        # Pinned member offsets avoid fetching a multi-MB central directory on
        # every restored machine. The full member hash still verifies identity.
        if not isinstance(size, int) or size <= 0:
            raise ValueError("Locked ZIP offsets require a positive archive_size")
        info = zipfile.ZipInfo(member)
        for key in ("header_offset", "compress_size", "file_size", "compress_type", "flag_bits"):
            value = entry_info[key]
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid locked ZIP {key}")
            setattr(info, key, value)
        info.CRC = int(entry_info["crc32"])
        archive_size, etag = size, None
    else:
        infos, archive_size, etag = _archive_index(url, size)
        info = infos.get(member)
    if info is None or info.is_dir():
        raise ValueError(f"ZIP member not found: {member}")
    if info.flag_bits & 1 or info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
        raise ValueError("Encrypted or unsupported ZIP compression")
    if not 0 < info.file_size <= MAX_AUDIO_BYTES or info.compress_size > MAX_AUDIO_BYTES:
        raise ValueError("ZIP member exceeds the audio size limit")
    header, _, _ = _request_bytes(url, byte_range=(info.header_offset, info.header_offset + 29),
                                  expected_size=archive_size, etag=etag)
    fields = struct.unpack("<4s5H3I2H", header)
    if fields[0] != b"PK\x03\x04" or fields[3] != info.compress_type:
        raise ValueError("Invalid ZIP local header")
    name, _, _ = _request_bytes(url, byte_range=(info.header_offset + 30, info.header_offset + 29 + fields[-2]),
                                expected_size=archive_size, etag=etag)
    if name.decode("utf-8" if fields[2] & 0x800 else "cp437") != member:
        raise ValueError("Locked ZIP offset does not point to the expected member")
    start = info.header_offset + 30 + fields[-2] + fields[-1]
    compressed, _, _ = _request_bytes(url, byte_range=(start, start + info.compress_size - 1),
                                      expected_size=archive_size, etag=etag)
    if info.compress_type == zipfile.ZIP_STORED:
        content = compressed
    else:
        decoder = zlib.decompressobj(-15)
        content = decoder.decompress(compressed, MAX_AUDIO_BYTES + 1)
        if len(content) > MAX_AUDIO_BYTES or not decoder.eof:
            raise ValueError("Invalid or oversized deflated ZIP member")
    if len(content) != info.file_size or binascii.crc32(content) & 0xffffffff != info.CRC:
        raise ValueError("ZIP member size/CRC verification failed")
    return content


def source_spec(entry):
    source = dict(entry.get("source", {}))
    member = source.get("member", entry.get("archive_member"))
    urls = source.get("urls") or entry.get("source_urls")
    if not urls:
        urls = [source.get("url"), entry.get("download_url"), entry.get("source_url")]
    if isinstance(urls, str):
        urls = [urls]
    urls = list(dict.fromkeys(url for url in urls if url))
    return {"type": source.get("type", "zip_member" if member else "http"), "urls": urls,
            "member": member, "size": source.get("size", entry.get("archive_size")),
            "entry": source.get("entry", entry.get("archive_entry")),
            "sha256": source.get("sha256", entry.get("source_sha256", entry.get("source_audio_sha256")))}


def fetch_source(entry):
    source = source_spec(entry)
    failures = []
    for url in source["urls"]:
        try:
            if source["type"] in {"zip", "zip_member"}:
                content = fetch_zip_member(url, source["member"], source["size"], source["entry"])
            elif source["type"] in {"http", "http_audio"}:
                content, _, _ = _request_bytes(url)
            else:
                raise ValueError(f"Unsupported source type: {source['type']}")
            if sha256(content) != source["sha256"]:
                raise ValueError("Downloaded source SHA256 differs from the locked bytes")
            return content
        except Exception as exc:
            failures.append(f"{url}: {exc}")
    raise RuntimeError("All source locations failed: " + "; ".join(failures))


def convert_audio(source_bytes, sample_rate=24000):
    from scipy.signal import resample_poly
    wave, original_rate = sf.read(io.BytesIO(source_bytes), dtype="float32", always_2d=True)
    if not wave.size or not np.isfinite(wave).all() or original_rate <= 0:
        raise ValueError("Invalid source waveform")
    wave = wave.mean(axis=1)
    if original_rate != sample_rate:
        common = math.gcd(int(original_rate), sample_rate)
        wave = resample_poly(wave, sample_rate // common, int(original_rate) // common)
    if not np.isfinite(wave).all() or float(np.max(np.abs(wave))) < 1e-7:
        raise ValueError("Converted waveform is invalid or silent")
    output = io.BytesIO()
    sf.write(output, wave, sample_rate, format="WAV", subtype="PCM_16")
    return output.getvalue()


def _check_audio(blob, entry, target_rate):
    info = sf.info(io.BytesIO(blob))
    if info.samplerate != target_rate or info.channels != 1 or info.subtype != "PCM_16" or info.frames <= 0:
        raise ValueError("Audio must be nonempty mono PCM16 at the locked sample rate")
    expected_frames = entry.get("output_frames", entry.get("frames"))
    if expected_frames is not None and info.frames != int(expected_frames):
        raise ValueError("Output frame count differs from lock")
    pcm, _ = sf.read(io.BytesIO(blob), dtype="int16", always_2d=False)
    pcm_hash = sha256(np.asarray(pcm, dtype="<i2").tobytes())
    if entry.get("output_pcm_sha256"):
        if pcm_hash != entry["output_pcm_sha256"]:
            raise ValueError("Output PCM SHA256 differs; use the pinned requirements-voices.txt conversion environment")
    elif sha256(blob) != entry["output_sha256"]:
        raise ValueError("Output file SHA256 differs from lock")
    return {"frames": info.frames, "sample_rate": info.samplerate, "output_pcm_sha256": pcm_hash}


def load_lock(path, root):
    manifest = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("voices"), list) or not manifest["voices"]:
        raise ValueError("Expected schema_version=1 with a nonempty voices array")
    rate = manifest.get("target_sample_rate", 24000)
    if type(rate) is not int or rate != 24000:
        raise ValueError("This importer targets 24000 Hz")
    identifiers, targets = set(), set()
    root = Path(root).resolve()
    for entry in manifest["voices"]:
        relative = entry.get("relative_audio", "")
        part = PurePosixPath(relative)
        if (not relative or "\\" in relative or ":" in relative or part.is_absolute()
                or ".." in part.parts or part.suffix != ".wav"):
            raise ValueError(f"Unsafe relative_audio: {relative!r}")
        target = (root / relative).resolve()
        if root not in target.parents:
            raise ValueError("Target escapes voices root through a symlink")
        identifier = entry.get("voice_id")
        if not identifier or identifier in identifiers or relative in targets:
            raise ValueError("Duplicate or missing voice ID / target path")
        identifiers.add(identifier)
        targets.add(relative)
        if not isinstance(entry.get("transcript"), str) or not normalized_text(entry["transcript"]):
            raise ValueError(f"Missing transcript: {identifier}")
        source = source_spec(entry)
        if not source["urls"] or any(urlparse(url).scheme not in {"http", "https"} for url in source["urls"]):
            raise ValueError(f"Missing valid source URL: {identifier}")
        for digest in (source["sha256"], entry.get("output_pcm_sha256") or entry.get("output_sha256")):
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError(f"Missing valid source/output hash: {identifier}")
    return manifest


def _write_new_file(path, content):
    """Atomic, no-clobber install. An arbitrary existing custom voice is preserved."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".voice-import-", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def process_entry(entry, root, target_rate, verify_only=False):
    audio = Path(root) / entry["relative_audio"]
    transcript = audio.with_suffix(".txt")
    wanted_text = normalized_text(entry["transcript"])
    if transcript.exists() and normalized_text(transcript.read_text(encoding="utf-8-sig")) != wanted_text:
        raise ValueError(f"Existing transcript differs; refusing overwrite: {transcript}")
    if audio.exists():
        details = _check_audio(audio.read_bytes(), entry, target_rate)
        status = "verified" if verify_only else "skipped"
    else:
        if verify_only:
            raise FileNotFoundError(f"Missing audio: {audio}")
        output = convert_audio(fetch_source(entry), target_rate)
        details = _check_audio(output, entry, target_rate)
        _write_new_file(audio, output)
        status = "downloaded"
    if not transcript.exists():
        if verify_only:
            raise FileNotFoundError(f"Missing transcript: {transcript}")
        _write_new_file(transcript, (wanted_text + "\n").encode("utf-8"))
    return {"voice_id": entry["voice_id"], "status": status, "audio": str(audio), **details}


def run_import(manifest_path, root, *, verify_only=False, workers=4):
    if type(workers) is not int or workers < 1 or workers > 32:
        raise ValueError("workers must be between 1 and 32")
    root = Path(root).resolve()
    manifest = load_lock(manifest_path, root)
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_entry, entry, root, manifest.get("target_sample_rate", 24000), verify_only): entry
                   for entry in manifest["voices"]}
        for future in as_completed(futures):
            entry = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"voice_id": entry["voice_id"], "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    return {"total": len(results), **{name: sum(row["status"] == name for row in results)
                                     for name in ("downloaded", "skipped", "verified", "failed")},
            "results": sorted(results, key=lambda row: row["voice_id"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT / "voices" / "public_voices.lock.json")
    parser.add_argument("--root", type=Path, default=PROJECT / "voices")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true", help="Verify local WAV and transcript hashes without network access")
    args = parser.parse_args(argv)
    result = run_import(args.manifest, args.root, verify_only=args.verify_only, workers=args.workers)
    print(json.dumps({key: value for key, value in result.items() if key != "results"}, ensure_ascii=False, indent=2))
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
