from __future__ import annotations

import hashlib
import json
from pathlib import Path


def materialize_model(config, plan):
    """Download once in the coordinator; include the resolved weights in resume identity."""
    source = str(config["model"]["path"])
    path = Path(source)
    if not path.is_dir():
        if path.is_absolute() or source.startswith("."):
            raise FileNotFoundError(f"Local model directory does not exist: {source}")
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(repo_id=source, revision=config["model"].get("revision") or None))
    path = path.resolve()
    if not (path / "config.json").is_file():
        raise ValueError(f"Missing model config.json: {path}")
    weights = sorted(path.glob("*.safetensors"))
    if not weights or not (path / "speech_tokenizer").is_dir():
        raise ValueError(f"Expected Qwen3-TTS Base weights and speech_tokenizer/ in {path}")
    metadata = []
    # Snapshot commit directory identifies immutable hub weights. For a local
    # model, size+mtime detects normal replacements without rereading GB per run.
    for file in sorted(path.rglob("*")):
        if not file.is_file() or file.suffix not in {".json", ".safetensors"}:
            continue
        stat = file.stat()
        entry = {"file": file.relative_to(path).as_posix(), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if file.suffix == ".json":
            entry["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        metadata.append(entry)
    identity = {"source": source, "resolved": str(path), "files": metadata}
    config["model"]["path"] = str(path)
    config["_resolved_model"] = identity
    plan["fingerprint"] = hashlib.sha256(json.dumps({"inputs": plan["fingerprint"], "model": identity}, sort_keys=True).encode()).hexdigest()
