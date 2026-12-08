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

from add_back.data import load_config, prepare, validate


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


def run(config, plan):
    # Limit numerical library thread pools before importing NumPy/SciPy or spawning.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    from add_back.audio import initialize, process_record, safe_destination

    output = Path(config["output"]["dir"]).resolve()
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
        for record in plan["records"]:
            path = safe_destination(output, record["relative_output"])
            if path.exists() and not path.is_file():
                raise ValueError(f"Output destination is not a file: {path}")
        atomic_json(plan_path, plan)
        atomic_json(internal / "config.resolved.json", config)
        state_root = internal / "state"
        state_root.mkdir(exist_ok=True)
        results, pending = {}, []
        for record in plan["records"]:
            state = state_root / (record["id"] + ".json")
            saved = _resume_result(record, state, output, plan["fingerprint"]) if config["output"]["resume"] else None
            if saved is None:
                pending.append(record)
            else:
                results[record["id"]] = saved
        skipped = len(results)
        completed = 0
        if pending:
            workers = min(config["runtime"]["workers"], len(pending))
            iterator = iter(pending)
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                     initializer=initialize, initargs=(config, plan["pools"])) as pool:
                futures = {}

                def submit_next():
                    record = next(iterator, None)
                    if record is not None:
                        futures[pool.submit(process_record, record)] = record

                for _ in range(workers * 2):
                    submit_next()
                while futures:
                    done, _ = wait(futures, return_when=FIRST_COMPLETED)
                    for future in done:
                        record = futures.pop(future)
                        result = future.result()
                        atomic_json(state_root / (record["id"] + ".json"),
                                    {"fingerprint": plan["fingerprint"], "result": result})
                        results[record["id"]] = result
                        completed += 1
                        if result["status"] != "success":
                            print(f"[failed] {record['relative_input']}: {result['error']}", flush=True)
                        if completed % config["runtime"]["progress_every"] == 0 or completed == len(pending):
                            print(f"[progress] {completed}/{len(pending)} processed; {skipped} resumed", flush=True)
                        submit_next()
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
    plan = prepare(config)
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
        return 0
    summary = run(config, plan)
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
