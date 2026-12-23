#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from tts_pipeline.config import load_config, validate_config


def environment_report():
    versions = {}
    for name in ("vllm", "vllm-omni", "torch", "transformers", "numpy", "soundfile"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    report = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "versions": versions}
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"], text=True, capture_output=True, timeout=15)
        report["gpus"] = result.stdout.strip() or result.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        report["gpus"] = str(exc)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Qwen3-TTS offline multi-GPU batch generation")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--input", help="Override input.path (relative to the current working directory)")
    parser.add_argument("--previous", help="Previous terms JSON/JSONL with audio paths, relative to the current directory")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs/voices and show plan; no model load or output write")
    parser.add_argument("--check-env", action="store_true", help="Print installed versions and visible GPU inventory")
    parser.add_argument("--gpus", help="Override runtime GPU indices, e.g. 0,1,2,3,4,5,6,7")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--reference-dir", help="Override voices.root with a directory of reference recordings")
    parser.add_argument("--limit", type=int, help="Plan the first N records; use a separate output directory for trials")
    parser.add_argument("--trial", choices=("spaced", "separated"),
                        help="Try one row per configured trial term, in a separate output folder")
    parser.add_argument("--output-dir", help="Use a separate output directory for a different benchmark/model")
    args = parser.parse_args(argv)
    if args.check_env:
        print(json.dumps(environment_report(), ensure_ascii=False, indent=2))
        return 0
    config = load_config(args.config)
    if args.input:
        config["input"]["path"] = str((Path.cwd() / Path(args.input).expanduser()).resolve())
    if args.previous:
        config["input"]["previous_path"] = str(Path(args.previous).expanduser().resolve())
    if args.gpus:
        config["runtime"]["gpus"] = [int(item) for item in args.gpus.split(",")]
    if args.batch_size is not None:
        config["engine"]["batch_size"] = args.batch_size
    if args.reference_dir:
        config["voices"].update(root=str(Path(args.reference_dir).expanduser().resolve()), manifest=None)
    if args.limit is not None:
        config["input"]["limit"] = args.limit
    if args.output_dir:
        config["output"]["dir"] = str((Path.cwd() / Path(args.output_dir).expanduser()).resolve())
    if args.trial:
        if args.limit or not config["input"].get("trial_terms") or not config["text"].get("workbook"):
            parser.error("--trial requires text.workbook and input.trial_terms, without --limit")
        config["input"]["sample_terms"] = config["input"]["trial_terms"]
        config["text"]["spelling_style"] = args.trial
        config["output"]["dir"] += "-trial-" + args.trial
    validate_config(config)
    from tts_pipeline.data import prepare_jobs
    terms = config["input"].get("format") == "terms_jsonl"
    if terms:
        print(f"[prepare] input={config['input']['path']} output={config['output']['dir']}", file=sys.stderr, flush=True)
        if config["input"].get("previous_path"):
            print(f"[prepare] checking previous audio from {config['input']['previous_path']}", file=sys.stderr, flush=True)
    plan = prepare_jobs(config)
    audio_root = Path(config["output"]["dir"]) / config["output"].get("audio_subdir", "audio")
    examples = [{"audio": str(audio_root / rec.get("output_filename", rec["id"] + ".wav")),
                 "language": rec["language"], "voice_id": rec["voice_id"],
                 **{key: rec[key] for key in ("source_audio", "sentence_index") if key in rec}}
                for rec in plan["records"][:5]]
    if terms:
        for rec, example in zip(plan["records"], examples):
            example.update(input_line=rec["input_line"], term=rec["input_row"].get(config["input"].get("term_field", "术语")),
                           segments=len(rec["job_ids"]))
            if "action" in rec:
                example["action"] = rec["action"]
                if "matched_term" in rec:
                    example["matched_term"] = rec["matched_term"]
        if args.dry_run:
            # Show exactly what will be sent to the model without dumping an
            # entire corpus. The original text stays untouched in with_audio.jsonl.
            for example in examples:
                if example["segments"]:
                    count = min(5, example["segments"])
                    example["spoken_segments_preview"] = [job["text"] for job in plan["jobs"][:count]]
                    break
    print(json.dumps({"records": len(plan["records"]), "segments": len(plan["jobs"]), "voices": len(plan["voices"]),
                      "gpus": config["runtime"]["gpus"], "batch_size_per_gpu": config["engine"]["batch_size"],
                      "model": config["model"]["path"], "output": config["output"]["dir"],
                      **({"output_jsonl": str(Path(config["output"]["dir"]) / "with_audio.jsonl")} if terms else {}),
                      **({"incremental": plan["incremental"]} if "incremental" in plan else {}),
                      **{k: plan[k] for k in ("glossary", "voice_report") if k in plan},
                      "output_examples": examples,
                      "fingerprint": plan["fingerprint"]}, ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return 0
    if not plan["jobs"]:
        from tts_pipeline.pipeline import run_pipeline
        summary = run_pipeline(config, plan)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 1 if summary["failed_records"] else 0
    if platform.system() != "Linux":
        raise RuntimeError("GPU inference requires Linux. On this machine use --dry-run or run the CPU tests.")
    if not (3, 10) <= sys.version_info[:2] < (3, 14):
        raise RuntimeError("Pinned vLLM/vLLM-Omni require Python >=3.10,<3.14; use scripts/setup_env.sh")
    for package in ("vllm", "vllm-omni"):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"{package} is missing; run bash scripts/setup_env.sh") from exc
        if version.split("+")[0] != "0.18.0":
            raise RuntimeError(f"This release requires {package}==0.18.0; found {version}")
    from tts_pipeline.model_identity import materialize_model
    materialize_model(config, plan)
    config["_environment"] = environment_report()
    print(json.dumps(config["_environment"], ensure_ascii=False, indent=2), flush=True)
    from tts_pipeline.pipeline import run_pipeline
    summary = run_pipeline(config, plan)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if summary["failed_records"] else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Interrupted; rerun the same command to resume.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
