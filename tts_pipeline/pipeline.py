from __future__ import annotations

import importlib
import json
import multiprocessing as mp
import os
import queue
import signal
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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


def _generate(config, plan, ledger, backend_factory):
    pending_ids = ledger.pending_ids()
    jobs_by_id = {job["job_id"]: job for job in plan["jobs"]}
    pending = deque(build_batches([jobs_by_id[job_id] for job_id in pending_ids], config["engine"]["batch_size"]))
    if not pending:
        return {"audio_seconds": 0.0, "generation_seconds": 0.0, "startup_seconds": 0.0}
    used_voice_ids = {jobs_by_id[job_id]["voice_id"] for job_id in pending_ids}
    used_voices = [voice for voice in plan["voices"] if voice["id"] in used_voice_ids]
    ctx = mp.get_context("spawn")
    events = ctx.Queue()
    processes, inboxes = [], []
    gpus = config["runtime"]["gpus"][:min(len(config["runtime"]["gpus"]), len(pending))]
    idle, initialized, outstanding = set(), set(), {}
    dispatched_at = {}
    total_audio_seconds = 0.0
    completed = 0
    start = time.monotonic()
    last_progress = start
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
                for job in jobs:
                    outstanding[job["job_id"]] = (index, now)
                dispatched_at[index] = now
                inboxes[index].put(jobs)
                idle.remove(index)
            try:
                event = events.get(timeout=0.25)
            except queue.Empty:
                event = None
            now = time.monotonic()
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
            for index, process in enumerate(processes):
                if process.exitcode is not None:
                    raise RuntimeError(f"GPU worker {gpus[index]} exited unexpectedly (code {process.exitcode}); rerun to resume")
                if index not in initialized and now - start > config["engine"]["init_timeout"]:
                    raise TimeoutError(f"GPU {gpus[index]} initialization timed out")
                if index in dispatched_at and now - dispatched_at[index] > config["runtime"]["batch_timeout"]:
                    raise TimeoutError(f"GPU {gpus[index]} batch timed out")
            if outstanding and now - min(value[1] for value in outstanding.values()) > config["runtime"]["batch_timeout"]:
                raise TimeoutError("Generation/audio writing timed out; progress was saved")
            if now - last_progress >= config["runtime"].get("progress_seconds", 10):
                elapsed = now - start
                print(f"[progress] completed={completed}/{len(pending_ids)} inflight={len(outstanding)} batches_waiting={len(pending)} audio={total_audio_seconds/3600:.3f}h throughput={total_audio_seconds/max(elapsed,.001):.2f} audio-s/s", flush=True)
                last_progress = now
        graceful = True
    finally:
        _stop_workers(processes, inboxes, graceful)
        events.cancel_join_thread()
        events.close()
    return {"audio_seconds": total_audio_seconds,
            "generation_seconds": max(0.0, (last_completion or start) - (first_dispatch or start)),
            "startup_seconds": (first_dispatch or start) - start}


def _assemble_record(record, rows, config):
    import numpy as np
    import soundfile as sf

    metadata = {key: record[key] for key in ("id", "source_id", "text", "language", "voice_id") if key in record}
    failed = [job_id for job_id in record["job_ids"] if rows[job_id]["status"] != "success"]
    if failed:
        return {**metadata, "status": "failed", "failed_job_ids": failed}
    pieces = [rows[job_id] for job_id in record["job_ids"]]
    rates = {piece["sample_rate"] for piece in pieces}
    if len(rates) != 1:
        return {**metadata, "status": "failed", "error": "Segment sample rates disagree"}
    sample_rate = rates.pop()
    gap = round(sample_rate * config["output"]["gap_ms"] / 1000)
    expected_frames = sum(piece["frames"] for piece in pieces) + gap * (len(pieces) - 1)
    destination = Path(config["output"]["dir"]) / "audio" / (record["id"] + ".wav")
    valid = False
    if destination.exists():
        try:
            info = sf.info(str(destination))
            valid = (info.frames == expected_frames and info.samplerate == sample_rate and info.channels == 1
                     and destination.stat().st_mtime_ns >= max(Path(piece["path"]).stat().st_mtime_ns for piece in pieces))
        except (OSError, RuntimeError):
            pass
    if not valid:
        temporary = destination.with_suffix(".wav.tmp")
        with sf.SoundFile(str(temporary), "w", samplerate=sample_rate, channels=1, format="WAV", subtype="PCM_16") as target:
            for index, piece in enumerate(pieces):
                if index and gap:
                    _write_silence(target, gap)
                with sf.SoundFile(piece["path"]) as source:
                    for block in source.blocks(blocksize=65536, dtype="int16"):
                        target.write(block)
        os.replace(temporary, destination)
    return {**metadata, "status": "success", "audio": str(destination), "sample_rate": sample_rate,
            "frames": expected_frames, "duration_seconds": expected_frames / sample_rate, "segments": len(pieces)}


def _write_silence(target, frames):
    import numpy as np
    while frames:
        count = min(frames, 65536)
        target.write(np.zeros(count, dtype=np.int16))
        frames -= count


def run_pipeline(config, plan, backend_factory="tts_pipeline.backend:TTSBackend"):
    output = Path(config["output"]["dir"])
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with RunLock(output / ".run.lock"):
        ledger = Ledger(output / "state.sqlite3", plan["fingerprint"], plan["jobs"], config["runtime"].get("retry_failed", True))
        try:
            (output / "segments").mkdir(exist_ok=True)
            (output / "audio").mkdir(exist_ok=True)
            atomic_json(output / "config.resolved.json", config)
            atomic_json(output / "voices.json", plan["voices"])
            atomic_json(output / "plan.json", {"fingerprint": plan["fingerprint"], "records": plan["records"], "jobs": plan["jobs"]})
            recovered = ledger.recover_outputs()
            if recovered:
                print(f"[resume] Regenerating {recovered} missing/invalid segments", flush=True)
            timing = _generate(config, plan, ledger, backend_factory)
            new_audio = timing["audio_seconds"]
            rows = ledger.rows()
            # A regenerated segment invalidates any previous merged file even if
            # the new waveform happens to have exactly the same duration.
            with ThreadPoolExecutor(max_workers=config["runtime"]["merge_threads"]) as pool:
                records = list(pool.map(lambda rec: _assemble_record(rec, rows, config), plan["records"]))
            temporary = output / "manifest.jsonl.tmp"
            with temporary.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            os.replace(temporary, output / "manifest.jsonl")
            failures = [row for row in rows.values() if row["status"] != "success"]
            atomic_json(output / "failures.json", failures)
            elapsed = time.monotonic() - start
            summary = {"success_segments": sum(row["status"] == "success" for row in rows.values()),
                       "failed_segments": len(failures), "success_records": sum(rec["status"] == "success" for rec in records),
                       "failed_records": sum(rec["status"] != "success" for rec in records),
                       "new_audio_seconds": new_audio, "wall_seconds": elapsed,
                       "audio_seconds_per_wall_second": new_audio / max(elapsed, .001),
                       "generation_seconds": timing["generation_seconds"], "startup_seconds": timing["startup_seconds"],
                       "generation_audio_seconds_per_second": new_audio / max(timing["generation_seconds"], .001),
                       "output_dir": str(output), "fingerprint": plan["fingerprint"]}
            atomic_json(output / "summary.json", summary)
            return summary
        finally:
            ledger.close()
