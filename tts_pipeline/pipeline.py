from __future__ import annotations

import filecmp
import importlib
import json
import multiprocessing as mp
import os
import queue
import re
import shutil
import signal
import tempfile
import time
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from pathlib import Path, PurePosixPath

from .progress import Rate, duration
from .storage import Ledger, RunLock, atomic_json


def build_batches(jobs, batch_size):
    # Similar estimated duration together; voice-local ordering also improves reuse.
    ordered = sorted(jobs, key=lambda j: (j["language"], len(j["text"]) // (48 if j["language"] == "Chinese" else 160), j["voice_id"], len(j["text"])))
    return [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]


def _write_audio(item, directory):
    import numpy as np
    import soundfile as sf

    if item.get("truncated") is not False:
        raise ValueError("Generation truncated or termination could not be verified")
    audio = np.asarray(item["audio"], dtype=np.float32)
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Expected a nonempty, finite mono waveform")
    if float(np.max(np.abs(audio))) < 1e-7:
        raise ValueError("Generated waveform is entirely silent")
    sample_rate = int(item["sample_rate"])
    if sample_rate <= 0:
        raise ValueError("Invalid sample rate")
    path = Path(directory) / (item["job_id"] + ".wav")
    temporary = path.with_suffix(".wav.tmp")
    sf.write(str(temporary), audio, sample_rate, format="WAV", subtype="PCM_16")
    os.replace(temporary, path)
    return {"job_id": item["job_id"], "path": str(path), "frames": len(audio),
            "sample_rate": sample_rate, "bytes": path.stat().st_size}


def _worker(index, gpu, config, voices, inbox, events, backend_factory):
    # No CUDA/torch/numpy import is allowed before these per-process settings.
    if os.name != "nt":
        os.setsid()  # vLLM descendants can be reaped as one process group on abort.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["TTS_VOICE_OFFSET"] = str(index * len(voices) // len(config["runtime"]["gpus"]))
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(config["runtime"]["cpu_threads_per_worker"])
    backend = None
    writer = None
    try:
        module_name, class_name = backend_factory.split(":", 1)
        backend = getattr(importlib.import_module(module_name), class_name)(config, voices)
        writer = ThreadPoolExecutor(max_workers=config["runtime"]["writer_threads_per_worker"])
        writes = deque()
        max_writes = config["engine"]["batch_size"] * 2
        directory = Path(config["output"]["dir"]) / "segments"

        def save(item):
            try:
                result = _write_audio(item, directory)
                events.put({"type": "result", "worker": index, "ok": True, **result})
            except Exception as exc:
                events.put({"type": "result", "worker": index, "ok": False,
                            "job_id": item["job_id"], "error": f"{type(exc).__name__}: {exc}"})

        events.put({"type": "ready", "worker": index})
        while True:
            jobs = inbox.get()
            if jobs is None:
                break
            # Bound host audio buffers; overlap disk I/O with subsequent generation.
            while writes and (writes[0].done() or len(writes) >= max_writes):
                writes.popleft().result()
            try:
                items = list(backend.generate(jobs))
                expected = {job["job_id"] for job in jobs}
                returned = [item["job_id"] for item in items]
                if len(returned) != len(expected) or set(returned) != expected:
                    raise RuntimeError("Backend outputs do not match the submitted job IDs")
                for item in items:
                    writes.append(writer.submit(save, item))
                # Release references while writes own only bounded waveform buffers.
                del items
            except Exception as exc:
                for job in jobs:
                    events.put({"type": "result", "worker": index, "ok": False,
                                "job_id": job["job_id"], "error": f"{type(exc).__name__}: {exc}"})
            events.put({"type": "ready", "worker": index})
    except BaseException:
        events.put({"type": "fatal", "worker": index, "error": traceback.format_exc()})
        raise
    finally:
        if writer is not None:
            writer.shutdown(wait=True)
        if backend is not None and hasattr(backend, "close"):
            backend.close()


def _stop_workers(processes, inboxes, graceful):
    if graceful:
        for inbox in inboxes:
            try:
                inbox.put_nowait(None)
            except queue.Full:
                pass
        deadline = time.monotonic() + 20
        for process in processes:
            process.join(timeout=max(0, deadline - time.monotonic()))
    for process in processes:
        if process.is_alive():
            if os.name != "nt":
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            else:
                process.terminate()
    for process in processes:
        process.join(timeout=3)
        # Also reap orphan engines if the worker already exited unexpectedly.
        if os.name != "nt":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif process.is_alive():
            process.kill()
        process.join(timeout=3)
    for inbox in inboxes:
        inbox.cancel_join_thread()
        inbox.close()


def _generate(config, plan, ledger, backend_factory, merges):
    pending_ids = ledger.pending_ids()
    jobs_by_id = {job["job_id"]: job for job in plan["jobs"]}
    batch_size = config["engine"]["batch_size"]
    jobs_left = [job for job in plan["jobs"] if job["job_id"] in pending_ids]
    # Keep length bucketing, but don't send every short ending in the corpus
    # ahead of every long opening. A few dispatch rounds still fill all GPUs.
    window = (4 * batch_size * len(config["runtime"]["gpus"])
              if config["input"].get("format") == "terms_jsonl" else max(1, len(jobs_left)))
    pending = deque(batch for i in range(0, len(jobs_left), window)
                    for batch in build_batches(jobs_left[i:i + window], batch_size))
    if not pending:
        return {"audio_seconds": 0.0, "generation_seconds": 0.0, "startup_seconds": 0.0}
    used_voice_ids = {jobs_by_id[job_id]["voice_id"] for job_id in pending_ids}
    used_voices = [voice for voice in plan["voices"] if voice["id"] in used_voice_ids]
    ctx = mp.get_context("spawn")
    events = ctx.Queue()
    processes, inboxes = [], []
    gpus = config["runtime"]["gpus"][:min(len(config["runtime"]["gpus"]), len(pending))]
    if config["input"].get("format") == "terms_jsonl":
        print(f"[generate] {len(pending_ids)} pending segments in {len(pending)} batches, "
              f"starting GPU workers on {gpus}", flush=True)
    idle, initialized, outstanding = set(), set(), {}
    dispatched_at = {}
    total_audio_seconds = 0.0
    completed = 0
    start = time.monotonic()
    last_progress = start
    rate = Rate()
    interval = config["runtime"].get("progress_seconds", 10)
    resumed = len(jobs_by_id) - len(pending_ids)
    first_dispatch = None
    last_completion = None
    graceful = False
    try:
        for index, gpu in enumerate(gpus):
            inbox = ctx.Queue(maxsize=1)
            process = ctx.Process(target=_worker, args=(index, gpu, config, used_voices, inbox, events, backend_factory), name=f"tts-gpu-{gpu}")
            process.start()
            inboxes.append(inbox)
            processes.append(process)
        while pending or outstanding:
            for index in sorted(idle.copy()):
                if not pending:
                    break
                jobs = pending.popleft()
                ledger.start(jobs)
                now = time.monotonic()
                if first_dispatch is None:
                    first_dispatch = now
                    rate.update(now, 0, len(pending_ids))
                for job in jobs:
                    outstanding[job["job_id"]] = (index, now)
                dispatched_at[index] = now
                inboxes[index].put(jobs)
                idle.remove(index)
            try:
                event = events.get(timeout=0.01 if merges.ready else 0.25)
            except queue.Empty:
                event = None
            now = time.monotonic()
            previous_completed = completed
            if event:
                index = event["worker"]
                if event["type"] == "fatal":
                    raise RuntimeError(f"GPU worker {gpus[index]} failed:\n{event['error']}")
                if event["type"] == "ready":
                    initialized.add(index)
                    idle.add(index)
                    dispatched_at.pop(index, None)
                elif event["type"] == "result":
                    last_completion = now
                    job_id = event["job_id"]
                    if job_id not in outstanding:
                        raise RuntimeError(f"Unexpected or duplicate completion: {job_id}")
                    outstanding.pop(job_id)
                    if event["ok"]:
                        ledger.succeed(event)
                        total_audio_seconds += event["frames"] / event["sample_rate"]
                        completed += 1
                    else:
                        retry = ledger.fail(job_id, event["error"], config["runtime"]["max_retries"])
                        print(f"[{ 'retry' if retry else 'failed' }] {job_id}: {event['error']}", flush=True)
                        if retry:
                            # Isolate a bad/oversized sample; avoid rerunning its good peers.
                            pending.append([jobs_by_id[job_id]])
                        else:
                            completed += 1
                    if completed != previous_completed:
                        merges.terminal(jobs_by_id[job_id], event)
            first_audio = merges.poll()
            for index, process in enumerate(processes):
                if process.exitcode is not None:
                    raise RuntimeError(f"GPU worker {gpus[index]} exited unexpectedly (code {process.exitcode}); rerun to resume")
                if index not in initialized and now - start > config["engine"]["init_timeout"]:
                    raise TimeoutError(f"GPU {gpus[index]} initialization timed out")
                if index in dispatched_at and now - dispatched_at[index] > config["runtime"]["batch_timeout"]:
                    raise TimeoutError(f"GPU {gpus[index]} batch timed out")
            if outstanding and now - min(value[1] for value in outstanding.values()) > config["runtime"]["batch_timeout"]:
                raise TimeoutError("Generation/audio writing timed out; progress was saved")
            if (now - last_progress >= interval or first_audio or completed == len(pending_ids)
                    or (completed == 1 and not previous_completed)):
                elapsed = now - start
                speed, eta = rate.update(now, completed, len(pending_ids)) if first_dispatch is not None else (0, None)
                done = resumed + completed
                print(f"[progress] segments={done}/{len(jobs_by_id)} ({done/len(jobs_by_id):.1%}) "
                      f"failed_segments={merges.failed_segments} {merges.status()} "
                      f"gpu_ready={len(initialized)}/{len(gpus)} inflight={len(outstanding)} "
                      f"speed={speed:.2f} seg/s generation_eta={duration(eta)} elapsed={duration(elapsed)} "
                      f"throughput={total_audio_seconds/max(elapsed,.001):.2f} audio-s/s", flush=True)
                last_progress = now
        graceful = True
    finally:
        _stop_workers(processes, inboxes, graceful)
        events.cancel_join_thread()
        events.close()
    return {"audio_seconds": total_audio_seconds,
            "generation_seconds": max(0.0, (last_completion or start) - (first_dispatch or start)),
            "startup_seconds": (first_dispatch or start) - start}


def _audio_directory(config):
    root = Path(config["output"]["dir"]).resolve()
    subdir = config["output"].get("audio_subdir", "audio")
    if (not isinstance(subdir, str) or "\\" in subdir or ":" in subdir
            or PurePosixPath(subdir).is_absolute() or ".." in PurePosixPath(subdir).parts):
        raise ValueError("output.audio_subdir must be a safe relative directory or an empty string")
    if PurePosixPath(subdir).parts and PurePosixPath(subdir).parts[0].casefold() == "segments":
        raise ValueError("output.audio_subdir cannot use the internal segments directory")
    directory = (root / subdir).resolve()
    if directory != root and root not in directory.parents:
        raise ValueError("Output audio directory escapes output.dir through a symlink")
    return directory


def _audio_path(record, config):
    filename = record.get("output_filename", record["id"] + ".wav")
    if (not isinstance(filename, str) or not filename.endswith(".wav")
            or filename in {".wav", "..wav"} or filename[-1:] in {".", " "}
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', filename)
            or len(filename.encode("utf-8")) > 255):
        raise ValueError(f"Unsafe output_filename: {filename!r}")
    if filename.split(".", 1)[0].upper() in {
            "CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
            *(f"LPT{i}" for i in range(1, 10))}:
        raise ValueError(f"Unsafe output_filename: {filename!r}")
    directory = _audio_directory(config)
    path = directory / filename
    if path.is_symlink() or path.resolve().parent != directory:
        raise ValueError(f"Output audio path is a symlink or escapes its directory: {path}")
    return path


def _check_output_targets(config, plan):
    """Fail before generation on collisions or unowned existing audio files."""
    output = Path(config["output"]["dir"])
    if config["input"].get("format") == "terms_jsonl":
        for name in ("with_audio.jsonl", "with_audio.json", "with_audio.partial.jsonl"):
            export = output / name
            if export.is_symlink() or (export.exists() and (
                    not export.is_file() or not (output / "state.sqlite3").is_file()
                    or not (output / "plan.json").is_file())):
                raise ValueError(f"Refusing to replace an unowned result file: {export}; use a different output.dir")
    targets = {}
    for record in plan["records"]:
        target = _audio_path(record, config)
        key = str(target).casefold()
        if key in targets:
            raise ValueError(f"Duplicate output audio filename: {target.name}")
        targets[key] = (record, target)
    existing = [(record, path) for record, path in targets.values() if path.exists()]
    if not existing:
        return
    previous_path = output / "plan.json"
    if not (output / "state.sqlite3").is_file() or not previous_path.is_file():
        raise ValueError(f"Output audio already exists and is not owned by this run: {existing[0][1]}; use a different output.dir")
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    if previous.get("fingerprint") != plan["fingerprint"]:
        raise ValueError("Input/model/voice/generation settings changed. Use a different output.dir; existing results were not overwritten.")
    known = {row["id"]: row.get("output_filename", row["id"] + ".wav")
             for row in previous.get("records", [])}
    for record, path in existing:
        if not path.is_file() or known.get(record["id"]) != path.name:
            raise ValueError(f"Output audio already exists and is not owned by this record: {path}")


def _copy_record(source, destination):
    """Publish a byte-for-byte copy without sharing writable inodes across runs."""
    path = Path(source["path"])

    def check_source():
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (source["size"], source["mtime_ns"]):
            raise RuntimeError(f"Previous WAV changed after planning: {path}")

    check_source()
    if destination.exists() and filecmp.cmp(path, destination, shallow=False):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".tts-copy-", suffix=".wav.tmp", dir=destination.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        shutil.copyfile(path, temporary)
        check_source()
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _assemble_record(record, rows, config):
    import soundfile as sf

    destination = _audio_path(record, config)
    metadata = {key: record[key] for key in (
        "id", "source_id", "text", "language", "voice_id", "source_audio", "sentence_index",
        "translation_lang", "source_start_ms", "source_end_ms", "source_speaker",
        "action", "matched_term", "pause_ms") if key in record}
    metadata["output_filename"] = destination.name
    if "reuse_audio" in record:
        source = record["reuse_audio"]
        _copy_record(source, destination)
        return {**metadata, "status": "success", "audio": str(destination), "reused_from": source["path"],
                "sample_rate": source["sample_rate"], "frames": source["frames"], "segments": 0,
                "duration_seconds": source["frames"] / source["sample_rate"]}
    failed = [job_id for job_id in record["job_ids"] if rows[job_id]["status"] != "success"]
    if failed:
        return {**metadata, "status": "failed", "failed_job_ids": failed}
    pieces = [rows[job_id] for job_id in record["job_ids"]]
    rates = {piece["sample_rate"] for piece in pieces}
    if len(rates) != 1:
        return {**metadata, "status": "failed", "error": "Segment sample rates disagree"}
    sample_rate = rates.pop()
    gaps = record.get("pause_ms", [config["output"]["gap_ms"]] * (len(pieces) - 1))
    gap_frames = [round(sample_rate * gap / 1000) for gap in gaps]
    expected_frames = sum(piece["frames"] for piece in pieces) + sum(gap_frames)
    valid = False
    if destination.exists():
        try:
            info = sf.info(str(destination))
            valid = (info.frames == expected_frames and info.samplerate == sample_rate and info.channels == 1
                     and destination.stat().st_mtime_ns >= max(Path(piece["path"]).stat().st_mtime_ns for piece in pieces))
        except (OSError, RuntimeError):
            pass
    if not valid:
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(prefix=".tts-merge-", suffix=".wav.tmp", dir=destination.parent)
        os.close(fd)
        temporary = Path(temporary_name)
        try:
            with sf.SoundFile(str(temporary), "w", samplerate=sample_rate, channels=1, format="WAV", subtype="PCM_16") as target:
                for index, piece in enumerate(pieces):
                    if index and gap_frames[index-1]:
                        _write_silence(target, gap_frames[index-1])
                    with sf.SoundFile(piece["path"]) as source:
                        for block in source.blocks(blocksize=65536, dtype="int16"):
                            target.write(block)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return {**metadata, "status": "success", "audio": str(destination), "sample_rate": sample_rate,
            "frames": expected_frames, "duration_seconds": expected_frames / sample_rate, "segments": len(pieces)}


def _write_silence(target, frames):
    import numpy as np
    while frames:
        count = min(frames, 65536)
        target.write(np.zeros(count, dtype=np.int16))
        frames -= count


class _RecordMerges:
    """Queue a record once all its segments are terminal, including on resume."""

    def __init__(self, config, plan, ledger, pool, live):
        self.config = config
        self.pool = pool
        self.live = live
        self.records = plan["records"]
        self.by_id = {rec["id"]: rec for rec in self.records}
        self.pieces = ledger.finished_rows()
        self.failed_segments = sum(row["status"] == "failed" for row in self.pieces.values())
        self.remaining = {}
        self.ready = deque()
        self.active = set()
        self.results = {}
        self.success = 0
        for rec in self.records:
            count = sum(key not in self.pieces for key in rec["job_ids"])
            self.remaining[rec["id"]] = count
            if not count:
                self.ready.append(rec)
        self.poll()

    def terminal(self, job, event):
        rid = job["record_id"]
        if event["ok"]:
            piece = {key: event[key] for key in ("path", "frames", "sample_rate")}
            piece["status"] = "success"
        else:
            piece = {"status": "failed"}
            self.failed_segments += 1
        self.pieces[job["job_id"]] = piece
        self.remaining[rid] -= 1
        if self.remaining[rid] == 0:
            # Avoid queueing a fresh recording behind thousands of old WAVs.
            self.ready.appendleft(self.by_id[rid])

    def poll(self):
        before = self.success
        for future in tuple(self.active):
            if future.done():
                self.active.remove(future)
                result = future.result()
                self.results[result["id"]] = result
                self.success += result["status"] == "success"
                if self.live is not None:
                    self.live.write(_term_line(self.by_id[result["id"]], result) + "\n")
        while self.ready and len(self.active) < 2 * self.config["runtime"]["merge_threads"]:
            record = self.ready.popleft()
            # The coordinator alone owns SQLite. Workers receive a snapshot
            # containing only the closed, atomically published segment files.
            rows = {key: self.pieces.pop(key) for key in record["job_ids"]}
            self.active.add(self.pool.submit(_assemble_record, record, rows, self.config))
        return before == 0 and self.success > 0

    def status(self):
        return (f"audio={self.success}/{len(self.records)} "
                f"failed_records={len(self.results)-self.success} merging={len(self.active)+len(self.ready)}")

    def finish(self):
        interval = self.config["runtime"].get("progress_seconds", 10)
        last = time.monotonic()
        print(f"[merge] {self.status()}", flush=True)
        while self.active or self.ready:
            wait(self.active, timeout=interval, return_when=FIRST_COMPLETED)
            self.poll()
            if time.monotonic() - last >= interval:
                print(f"[merge] {self.status()}", flush=True)
                last = time.monotonic()
        print(f"[merge] {self.status()} writing manifests", flush=True)
        return [self.results[record["id"]] for record in self.records]


def _term_line(source, result):
    audio = result["audio"] if result["status"] == "success" else None
    return json.dumps({**source["input_row"], "audio": audio}, ensure_ascii=False)


def _export_terms(output, planned, assembled, *, array=False):
    """Publish in input order, preserving failed rows without dangling paths."""
    destination = output / ("with_audio.json" if array else "with_audio.jsonl")
    descriptor, name = tempfile.mkstemp(prefix=".terms-", suffix=".tmp", dir=output)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            if len(planned) != len(assembled):
                raise RuntimeError("Cannot export terms: result count differs from input count")
            if array:
                handle.write("[\n")
            for index, (source, result) in enumerate(zip(planned, assembled)):
                if result["id"] != source["id"]:
                    raise RuntimeError("Cannot export terms: mismatched input and output IDs")
                handle.write(_term_line(source, result))
                handle.write(",\n" if array and index + 1 < len(planned) else "\n")
            if array:
                handle.write("]\n")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return str(destination.resolve())


def run_pipeline(config, plan, backend_factory="tts_pipeline.backend:TTSBackend"):
    output = Path(config["output"]["dir"])
    _audio_directory(config)
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with RunLock(output / ".run.lock"):
        _check_output_targets(config, plan)
        ledger = Ledger(output / "state.sqlite3", plan["fingerprint"], plan["jobs"], config["runtime"].get("retry_failed", True))
        try:
            (output / "segments").mkdir(exist_ok=True)
            _audio_directory(config).mkdir(parents=True, exist_ok=True)
            atomic_json(output / "config.resolved.json", config)
            atomic_json(output / "voices.json", plan["voices"])
            if "voice_report" in plan:
                atomic_json(output / "voice_report.json", {**plan["voice_report"], "rejected": plan["rejected"]})
            atomic_json(output / "plan.json", {"fingerprint": plan["fingerprint"], "records": plan["records"], "jobs": plan["jobs"]})
            recovered = ledger.recover_outputs()
            if recovered:
                print(f"[resume] Regenerating {recovered} missing/invalid segments", flush=True)
            terms = config["input"].get("format") == "terms_jsonl"
            partial = output / "with_audio.partial.jsonl"
            if terms:
                # Rebuild from the ledger on resume; never append stale rows.
                partial.unlink(missing_ok=True)
            live_output = partial.open("x", encoding="utf-8", buffering=1) if terms else nullcontext()
            with live_output as live, ThreadPoolExecutor(max_workers=config["runtime"]["merge_threads"]) as pool:
                merges = _RecordMerges(config, plan, ledger, pool, live)
                timing = _generate(config, plan, ledger, backend_factory, merges)
                records = merges.finish()
            new_audio = timing["audio_seconds"]
            rows = ledger.rows()
            temporary = output / "manifest.jsonl.tmp"
            with temporary.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            os.replace(temporary, output / "manifest.jsonl")
            failures = [row for row in rows.values() if row["status"] != "success"]
            atomic_json(output / "failures.json", failures)
            if terms:
                output_jsonl = _export_terms(output, plan["records"], records)
                output_json = _export_terms(output, plan["records"], records, array=True)
                partial.unlink(missing_ok=True)
            elapsed = time.monotonic() - start
            summary = {"success_segments": sum(row["status"] == "success" for row in rows.values()),
                       "failed_segments": len(failures), "success_records": sum(rec["status"] == "success" for rec in records),
                       "failed_records": sum(rec["status"] != "success" for rec in records),
                       "new_audio_seconds": new_audio, "wall_seconds": elapsed,
                       "audio_seconds_per_wall_second": new_audio / max(elapsed, .001),
                       "generation_seconds": timing["generation_seconds"], "startup_seconds": timing["startup_seconds"],
                       "generation_audio_seconds_per_second": new_audio / max(timing["generation_seconds"], .001),
                       "output_dir": str(output), "fingerprint": plan["fingerprint"]}
            if terms:
                summary["output_jsonl"] = output_jsonl
                summary["output_json"] = output_json
            if "incremental" in plan:
                summary["incremental"] = plan["incremental"]
            for name in ("glossary", "voice_report"):
                if name in plan:
                    summary[name] = plan[name]
            atomic_json(output / "summary.json", summary)
            return summary
        finally:
            ledger.close()
