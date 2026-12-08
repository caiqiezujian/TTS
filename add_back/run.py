#!/usr/bin/env python3
"""Config-driven folder-to-folder background augmentation."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import time

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from add_back.progress import Progress


# 相对于脚本定位配置，从其他工作目录调用时也读取同一份配置。
DEFAULT_CONFIG = Path(__file__).resolve().with_name("config.yaml")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".metadata-", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def output_lock(path):
    with path.open("a+b") as handle:
        handle.seek(0)
        if not handle.read(1):
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another add_back process is using {path.parent}") from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _resume_result(record, state, output, fingerprint):
    import soundfile as sf
    from add_back.audio import file_hash, safe_destination
    if not state.is_file():
        return None
    try:
        saved = json.loads(state.read_text(encoding="utf-8"))
        result = saved["result"]
        if (saved["fingerprint"] != fingerprint or result["status"] != "success"
                or result["id"] != record["id"] or result["relative_output"] != record["relative_output"]):
            return None
        destination = safe_destination(output, record["relative_output"])
        info = sf.info(str(destination))
        if (info.frames != record["frames"] or info.samplerate != record["sample_rate"]
                or info.channels != record["channels"] or destination.stat().st_size != result["bytes"]
                or file_hash(destination) != result["sha256"]):
            return None
        return {**result, "audio": str(destination)}
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return None


def run(config, plan, progress=None):
    if progress is None:
        progress = lambda *args, **kwargs: None
    progress("workers", "loading CPU audio libraries", force=True)
    # Limit numerical library thread pools before importing NumPy/SciPy or spawning.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    from add_back.audio import initialize, process_record, safe_destination

    output = Path(config["output"]["dir"]).resolve()
    progress("output", f"checking output directory: {output}", force=True)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with output_lock(output / ".add_back.lock"):
        internal = output / ".add_back"
        plan_path = internal / "plan.json"
        if internal.is_symlink() or (internal / "state").is_symlink():
            raise ValueError("Output metadata directory cannot be a symlink")
        if plan_path.exists():
            previous = json.loads(plan_path.read_text(encoding="utf-8"))
            if previous.get("fingerprint") != plan["fingerprint"]:
                raise ValueError("Input/background/settings changed; use a different output.dir. Existing files were preserved.")
        elif any(path.name != ".add_back.lock" for path in output.iterdir()):
            raise ValueError("output.dir is nonempty and is not owned by this run; choose a new directory")
        total = len(plan["records"])
        for index, record in enumerate(plan["records"]):
            progress("output", f"checked={index}/{total}; file={record['relative_output']}")
            path = safe_destination(output, record["relative_output"])
            if path.exists() and not path.is_file():
                raise ValueError(f"Output destination is not a file: {path}")
        progress("plan", f"writing processing plan: {plan_path}", force=True)
        atomic_json(plan_path, plan)
        atomic_json(internal / "config.resolved.json", config)
        state_root = internal / "state"
        state_root.mkdir(exist_ok=True)
        results, pending = {}, []
        progress("resume", f"checking completed outputs; total={total}; resume={config['output']['resume']}", force=True)
        for index, record in enumerate(plan["records"]):
            progress("resume", f"checked={index}/{total}; valid={len(results)}; pending={len(pending)}; file={record['relative_output']}")
            state = state_root / (record["id"] + ".json")
            saved = _resume_result(record, state, output, plan["fingerprint"]) if config["output"]["resume"] else None
            if saved is None:
                pending.append(record)
            else:
                results[record["id"]] = saved
        skipped = len(results)
        progress("resume", f"checked={total}/{total}; valid={skipped}; pending={len(pending)}", force=True)
        completed = 0
        if pending:
            workers = min(config["runtime"]["workers"], len(pending))
            iterator = iter(pending)
            progress("workers", f"starting {workers} CPU worker processes; pending={len(pending)}", force=True)
            processing_started = last_completion = time.monotonic()
            failed = 0
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                     initializer=initialize, initargs=(config, plan["pools"])) as pool:
                futures = {}

                def submit_next():
                    record = next(iterator, None)
                    if record is not None:
                        futures[pool.submit(process_record, record)] = record

                def report_mixing(force=False):
                    now = time.monotonic()
                    oldest = next(iter(futures.values()), None)
                    detail = (f"completed={completed}/{len(pending)}; success={completed - failed}; failed={failed}; "
                              f"resumed={skipped}; in_flight={len(futures)}; "
                              f"files_per_second={completed / max(now - processing_started, 0.001):.2f}; "
                              f"since_last_completion={now - last_completion:.1f}s")
                    if oldest is not None:
                        detail += f"; oldest_unfinished={oldest['relative_input']}"
                    progress("mixing", detail, force=force)

                for _ in range(workers * 2):
                    submit_next()
                report_mixing(force=True)
                while futures:
                    done, _ = wait(futures, timeout=config["runtime"].get("progress_interval_seconds", 5.0),
                                   return_when=FIRST_COMPLETED)
                    if not done:
                        report_mixing()
                    for future in done:
                        record = futures.pop(future)
                        result = future.result()
                        atomic_json(state_root / (record["id"] + ".json"),
                                    {"fingerprint": plan["fingerprint"], "result": result})
                        results[record["id"]] = result
                        completed += 1
                        last_completion = time.monotonic()
                        if result["status"] != "success":
                            failed += 1
                            print(f"[failed] {record['relative_input']}: {result['error']}", file=sys.stderr, flush=True)
                        submit_next()
                        report_mixing(force=(completed == 1 or completed % config["runtime"]["progress_every"] == 0
                                             or completed == len(pending)))
                progress("workers", "all tasks returned; closing worker processes", force=True)
        progress("finish", f"writing manifest and summary; total={total}; processed={completed}; resumed={skipped}", force=True)
        ordered = [results[record["id"]] for record in plan["records"]]
        descriptor, name = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=output)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                for result in ordered:
                    handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            os.replace(temporary, output / "manifest.jsonl")
        finally:
            temporary.unlink(missing_ok=True)
        successes = [row for row in ordered if row["status"] == "success"]
        summary = {"total": len(ordered), "success": len(successes), "failed": len(ordered) - len(successes),
                   "processed": completed, "skipped": skipped,
                   "audio_seconds": sum(row["duration_seconds"] for row in successes),
                   "wall_seconds": time.monotonic() - started, "output_dir": str(output),
                   "fingerprint": plan["fingerprint"]}
        atomic_json(output / "summary.json", summary)
        progress("finish", f"success={summary['success']}; failed={summary['failed']}; output={output}", force=True)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Add quiet backgrounds from a recursive audio library using YAML configuration")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML configuration (default: add_back/config.yaml beside this script)")
    parser.add_argument("--input-dir", help="Override input.dir from the configuration")
    parser.add_argument("--output-dir", help="Override output.dir from the configuration")
    parser.add_argument("--background-dir", help="Override background.root from the configuration")
    parser.add_argument("--workers", type=int, help="Override the number of CPU worker processes")
    parser.add_argument("--dry-run", action="store_true", help="Check audio headers/configuration and show paths; do not write audio")
    args = parser.parse_args(argv)
    with Progress() as progress:
        progress("startup", f"pid={os.getpid()}; python={sys.executable}; config={args.config}", force=True)
        return execute(args, progress)


def execute(args, progress):
    # Announce startup before importing SoundFile/YAML or touching large folders.
    progress("config", f"loading configuration and audio header libraries: {args.config}", force=True)
    from add_back.data import load_config, prepare, validate

    config = load_config(args.config)
    for field in ("input", "output"):
        value = getattr(args, field + "_dir")
        if value:
            config[field]["dir"] = str(Path(value).expanduser().resolve())
    if args.workers is not None:
        config["runtime"]["workers"] = args.workers
    if args.background_dir:
        config["background"]["root"] = str(Path(args.background_dir).expanduser().resolve())
    validate(config)
    progress.set_interval(config["runtime"].get("progress_interval_seconds", 5.0))
    plan = prepare(config, progress=progress)
    print(json.dumps({"config": str(Path(args.config).resolve()),
                      "records": len(plan["records"]), "workers": config["runtime"]["workers"],
                      "background_files": {name: len(rows) for name, rows in plan["pools"].items()},
                      "background_root": config["background"]["root"],
                      "background_layout": config["background"].get("layout", "musan"),
                      "short_audio": config["background"].get("short_audio", "repeat"),
                      "snr_db": {name: config["background"]["categories"][name]["snr_db"] for name in plan["pools"]},
                      "output": config["output"]["dir"], "fingerprint": plan["fingerprint"],
                      "output_examples": [{"input": row["path"],
                                           "audio": str(Path(config["output"]["dir"]) / row["relative_output"])}
                                          for row in plan["records"][:5]]}, ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        progress("finish", "dry-run complete; no output audio written", force=True)
        return 0
    summary = run(config, plan, progress=progress)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Interrupted; rerun the same command to resume completed files.", file=sys.stderr)
        sys.exit(130)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
