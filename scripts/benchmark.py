#!/usr/bin/env python3
"""Measure real model throughput on a fixed sample; never invent GPU estimates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tts_pipeline.config import load_config
from tts_pipeline.data import prepare_jobs
from tts_pipeline.storage import atomic_json


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Sweep per-GPU concurrency on the same texts and voices")
    parser.add_argument("--config", default=str(root / "config.yaml"))
    parser.add_argument("--gpus", default="0", help="Start with one GPU; repeat with 0,1,2,3,4,5,6,7 for scaling")
    parser.add_argument("--batches", default="4,8,16,32")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--output-dir", default=str(root / "outputs" / "benchmarks"))
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("--samples must be positive")
    batches = [int(item) for item in args.batches.split(",")]
    if not batches or any(size <= 0 for size in batches):
        parser.error("--batches must contain positive integers")
    config = load_config(args.config)
    plan = prepare_jobs(config)
    # Include both languages when the input is sorted by language.
    pools = {lang: [rec for rec in plan["records"] if rec["language"] == lang] for lang in ("Chinese", "English")}
    selected = []
    for index in range(max(map(len, pools.values()))):
        for pool in pools.values():
            if index < len(pool) and len(selected) < args.samples:
                selected.append(pool[index])
        if len(selected) >= args.samples:
            break
    destination = Path(args.output_dir).resolve() / time.strftime("%Y%m%d-%H%M%S")
    destination.mkdir(parents=True, exist_ok=False)
    samples = destination / "samples.jsonl"
    with samples.open("w", encoding="utf-8") as handle:
        for record in selected:
            handle.write(json.dumps({"id": record["source_id"], "text": record["text"],
                                     "language": record["language"], "voice_id": record["voice_id"]}, ensure_ascii=False) + "\n")
    config["input"]["path"] = str(samples)
    config["input"]["format"] = "jsonl"
    # Benchmark samples are normalized flat text rows, even for translation input.
    config["output"]["naming"] = "hash"
    config["runtime"]["gpus"] = [int(item) for item in args.gpus.split(",")]
    results = []
    for batch_size in batches:
        config["engine"]["batch_size"] = batch_size
        config["output"]["dir"] = str(destination / f"batch-{batch_size}")
        config_path = destination / f"config-{batch_size}.yaml"
        config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        with (destination / f"batch-{batch_size}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, str(root / "run.py"), "--config", str(config_path)], stdout=log, stderr=subprocess.STDOUT)
        summary_path = Path(config["output"]["dir"]) / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        entry = {"batch_size": batch_size, "exit_code": result.returncode, **summary}
        results.append(entry)
        atomic_json(destination / "results.json", results)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
    passed = [entry for entry in results if entry["exit_code"] == 0 and entry.get("new_audio_seconds", 0) > 0]
    if passed:
        best = max(passed, key=lambda entry: entry["audio_seconds_per_wall_second"])
        print(f"Best end-to-end throughput in this sweep: batch_size={best['batch_size']}; results: {destination}")
    else:
        print(f"No successful configuration; inspect logs in {destination}", file=sys.stderr)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
