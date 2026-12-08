#!/usr/bin/env python3
"""Download and safely install the official MUSAN corpus (standard library only).

The archive is approximately 11 GB. This command never runs implicitly during
augmentation. Keep its source LICENSE/ANNOTATIONS files with the recordings.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import sys
import tarfile
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


OFFICIAL_URL = "https://www.openslr.org/resources/17/musan.tar.gz"
# Published by OpenSLR, not a checksum guessed from a mirror:
# https://www.openslr.org/resources/17/checksum.md5
OFFICIAL_MD5 = "0c472d4fc0c5141eca47ad1ffeb2a7df"
CHUNK_BYTES = 1024 * 1024


@contextmanager
def _lock(path):
    """An OS lock is released after a crash; leftover lock files are harmless."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        handle.seek(0)
        if not handle.read(1):
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        handle.close()
        raise RuntimeError(f"Another MUSAN preparation is using {path}") from error
    try:
        yield
    finally:
        handle.close()


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def verify_archive(path, expected_sha256=None, expected_md5=None):
    """Always record SHA256; check optional pinned digests before extraction."""
    hashes = {"sha256": hashlib.sha256(), "md5": hashlib.md5()}
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            for digest in hashes.values():
                digest.update(chunk)
    values = {name: digest.hexdigest() for name, digest in hashes.items()}
    for name, expected in (("sha256", expected_sha256), ("md5", expected_md5)):
        if expected is not None and values[name] != expected.lower():
            raise ValueError(f"{name.upper()} checksum mismatch for {path}: expected {expected}, got {values[name]}")
    return {**values, "bytes": Path(path).stat().st_size}


def download_archive(url, archive, expected_sha256=None, expected_md5=None, timeout=60):
    """Resume a matching partial archive; reject incorrectly ranged responses."""
    archive = Path(archive).resolve()
    archive.parent.mkdir(parents=True, exist_ok=True)
    with _lock(archive.with_name(archive.name + ".lock")):
        if archive.exists():
            return verify_archive(archive, expected_sha256, expected_md5)
        partial = archive.with_name(archive.name + ".part")
        metadata_path = archive.with_name(archive.name + ".part.json")
        identity = {"url": url, "expected_sha256": expected_sha256, "expected_md5": expected_md5}
        previous = {}
        if metadata_path.is_file():
            try:
                previous = json.loads(metadata_path.read_text(encoding="utf-8"))
                if not isinstance(previous, dict):
                    previous = {}
            except (ValueError, OSError):
                pass
        offset = partial.stat().st_size if partial.is_file() else 0
        # Unidentified partial data must never be appended to a different URL.
        if any(previous.get(key) != value for key, value in identity.items()):
            offset = 0
        validator = previous.get("etag") or previous.get("last_modified")
        if offset and not (validator or expected_sha256 or expected_md5):
            offset = 0
        headers = {"User-Agent": "TTS-MUSAN-preparation/1", "Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
            if validator:
                headers["If-Range"] = validator
        try:
            response = urlopen(Request(url, headers=headers), timeout=timeout)
        except HTTPError as error:
            # A previous download may have completed just before a connection
            # failure. Only a pinned digest can promote a 416 partial safely.
            complete = re.fullmatch(r"bytes \*/(\d+)", error.headers.get("Content-Range", ""))
            if error.code == 416 and offset and complete and int(complete[1]) == offset and (expected_sha256 or expected_md5):
                result = verify_archive(partial, expected_sha256, expected_md5)
                os.replace(partial, archive)
                metadata_path.unlink(missing_ok=True)
                return result
            raise
        with response:
            status = response.status
            content_length = response.headers.get("Content-Length")
            expected_bytes = int(content_length) if content_length is not None else None
            if expected_bytes is not None and expected_bytes < 0:
                raise ValueError("Invalid negative HTTP Content-Length")
            if status == 206:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if not match:
                    raise ValueError("Resume response lacks a valid Content-Range")
                start, end, total = map(int, match.groups())
                if start != offset or end < start or end + 1 != total:
                    raise ValueError(f"Incorrect Content-Range for resume at byte {offset}")
                if expected_bytes is not None and expected_bytes != end - start + 1:
                    raise ValueError("Content-Length disagrees with Content-Range")
                if offset and previous.get("etag") and response.headers.get("ETag") != previous["etag"]:
                    raise ValueError("The server changed ETag while returning partial content; refusing to append")
                if offset and not previous.get("etag") and previous.get("last_modified") and response.headers.get("Last-Modified") != previous["last_modified"]:
                    raise ValueError("The server changed Last-Modified while returning partial content; refusing to append")
                expected_bytes = end - start + 1
                mode = "ab" if offset else "wb"
            elif status == 200:
                # If a server ignores Range/If-Range, replace the partial data.
                offset = 0
                mode = "wb"
            else:
                raise ValueError(f"Unexpected HTTP status {status}")
            etag = response.headers.get("ETag")
            if etag and etag.startswith("W/"):
                etag = None
            _atomic_json(metadata_path, {**identity, "etag": etag,
                                         "last_modified": response.headers.get("Last-Modified")})
            received = 0
            last_progress = time.monotonic()
            with partial.open(mode) as handle:
                while True:
                    chunk = response.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    handle.write(chunk)
                    received += len(chunk)
                    if time.monotonic() - last_progress >= 10:
                        print(f"[download] {(offset + received) / (1024 ** 3):.2f} GiB received", file=sys.stderr, flush=True)
                        last_progress = time.monotonic()
                handle.flush()
                os.fsync(handle.fileno())
            if expected_bytes is not None and received != expected_bytes:
                raise OSError(f"Incomplete download: received {received} of {expected_bytes} bytes; rerun to resume")
        result = verify_archive(partial, expected_sha256, expected_md5)
        os.replace(partial, archive)
        metadata_path.unlink(missing_ok=True)
        return result


def _member_parts(member):
    name = member.name
    parts = PurePosixPath(name).parts
    if (not name or "\\" in name or PurePosixPath(name).is_absolute()
            or PureWindowsPath(name).drive or ".." in parts or not parts or parts[0] != "musan"
            or any(":" in part or any(ord(char) < 32 for char in part) for part in parts)):
        raise ValueError(f"Unsafe archive path: {name!r}")
    if not (member.isfile() or member.isdir()) or member.issparse():
        raise ValueError(f"Unsupported archive member (links/devices are forbidden): {name!r}")
    if "/".join(parts).casefold() == "musan/.download-provenance.json":
        raise ValueError("Archive uses a reserved provenance filename")
    return parts


def extract_archive(archive, destination, provenance):
    """Extract ordinary files into a sibling temporary directory, then publish."""
    destination = Path(destination).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _lock(destination.parent / ("." + destination.name + ".install.lock")):
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Destination already exists; no files overwritten: {destination}. Use it directly or select a new --dest.")
        temporary = Path(tempfile.mkdtemp(prefix=".musan-extract-", dir=destination.parent)).resolve()
        seen = {}
        counts = {"noise": 0, "music": 0, "speech": 0}
        try:
            # Streaming avoids decompressing the full 11 GB twice. Validation
            # happens before each write, and no result is published on failure.
            with tarfile.open(archive, "r|gz") as source:
                for member in source:
                    parts = _member_parts(member)
                    key = "/".join(parts).casefold()
                    if key in seen:
                        raise ValueError(f"Duplicate archive member: {member.name!r}")
                    for index in range(1, len(parts)):
                        ancestor = "/".join(parts[:index]).casefold()
                        if seen.get(ancestor) == "file":
                            raise ValueError(f"Archive path is below a regular file: {member.name!r}")
                    seen[key] = "directory" if member.isdir() else "file"
                    target = temporary.joinpath(*parts)
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        stream = source.extractfile(member)
                        if stream is None:
                            raise ValueError(f"Archive member has no readable content: {member.name!r}")
                        with stream, target.open("xb") as handle:
                            shutil.copyfileobj(stream, handle, CHUNK_BYTES)
                        if target.stat().st_size != member.size:
                            raise ValueError(f"Truncated archive member: {member.name!r}")
                        if len(parts) >= 3 and parts[1] in counts and target.suffix.lower() == ".wav":
                            counts[parts[1]] += 1
            if not all(counts.values()):
                raise ValueError("Expected a complete MUSAN archive with WAVs under musan/noise, musan/music, and musan/speech")
            result = {"schema_version": 1, **provenance, "files_by_category": counts,
                      "installed_utc": datetime.now(timezone.utc).isoformat()}
            root = temporary / "musan"
            _atomic_json(root / ".download-provenance.json", result)
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Destination appeared during extraction: {destination}")
            root.rename(destination)
            return result
        finally:
            # Only delete the exact temporary directory created in this call.
            if temporary.parent == destination.parent.resolve() and temporary.name.startswith(".musan-extract-"):
                shutil.rmtree(temporary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", required=True, help="Final MUSAN directory, e.g. /data/yb/datasets/musan; must not exist")
    parser.add_argument("--archive", type=Path, help="Use an already downloaded official musan.tar.gz without network access")
    parser.add_argument("--url", default=OFFICIAL_URL, help="Archive URL (default: official OpenSLR)")
    parser.add_argument("--sha256", help="Optional expected archive SHA256")
    parser.add_argument("--timeout", type=float, default=60, help="HTTP socket timeout in seconds")
    args = parser.parse_args(argv)
    if args.sha256 and not re.fullmatch(r"[0-9a-fA-F]{64}", args.sha256):
        parser.error("--sha256 must contain exactly 64 hexadecimal characters")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    destination = Path(args.dest).expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Destination already exists; no download or overwrite performed: {destination}. Set background.root to this directory if it is already prepared.")
    expected_md5 = OFFICIAL_MD5 if args.url == OFFICIAL_URL else None
    print("MUSAN is approximately 11 GB compressed; archive and extracted WAVs both require disk space.", flush=True)
    if args.archive:
        archive = args.archive.expanduser().resolve(strict=True)
        metadata = verify_archive(archive, args.sha256, expected_md5)
    else:
        cache_key = hashlib.sha256(args.url.encode("utf-8")).hexdigest()[:16]
        archive = destination.parent / ".musan-download" / (cache_key + ".tar.gz")
        print(f"Downloading/resuming {args.url}\nCache: {archive}", flush=True)
        metadata = download_archive(args.url, archive, args.sha256, expected_md5, args.timeout)
    result = extract_archive(archive, destination, {"url": args.url, "archive": str(archive), **metadata,
                                                  "verified_md5": expected_md5, "verified_sha256": args.sha256})
    print(json.dumps({"destination": str(destination), **result}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, tarfile.TarError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
