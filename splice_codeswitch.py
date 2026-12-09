"""Build code-switch WAVs and timestamped transcripts for Fourth recast_1s."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

from codeswitch.audio import render
from codeswitch.annotation_batch import annotate_manifest
from codeswitch.plan import assign_modes, canonical_language, load_jobs


# 运行前在这里填写服务器路径，然后在仓库根目录运行 python splice_codeswitch.py。
ORIGINAL_JSONL = Path("/data/datasets/timestamped.jsonl")       # recast_1s 之前的完整时间戳标注
TRANSLATIONS_JSONL = Path("/data/datasets/translations.jsonl")  # 含 sentences 和译文的 JSONL
TTS_ANNOTATIONS_JSONL = Path("/data/datasets/tts_timestamped.jsonl")  # 每个 TTS WAV 的分块标注；仅拼音频可填 None
TTS_AUDIO_DIR = Path("/data/TTS")  # 只读 源语种/原音频名_textN.wav，如 de/clip_text1.wav
OUTPUT_AUDIO_DIR = Path("/data/augmented/codeswitch_wavs")      # 新 WAV 目录
EXISTING_SPLICE_MANIFEST = None  # 已拼好时填 Path("/data/datasets/codeswitch_wavs.splice.jsonl")
WORKERS = 4
SEED = 42
QUOTA_UNIT = "tts"  # "tts" 按匹配句数分配；"rows" 按原录音条数分配
INSERTION_PERCENT = 50  # 各源语种插入式占比（%）；其余使用替换式


FIRST_AUDIO = re.compile(r'^\s*\{\s*"audios"\s*:\s*')
DECODER = json.JSONDecoder()


def source_key(path, base):
    # Match full paths. Different recordings can have the same basename.
    return os.path.normcase(os.path.normpath(os.path.join(base, path.replace("\\", "/"))))


def clean_text(text):
    plain = re.sub(r"<[^<>]+>", "", text)
    return " ".join(unicodedata.normalize("NFC", plain).split())


def source_parts(record):
    parts = []
    if not record.get("timestamps"):
        raise ValueError("原始记录缺少 timestamps")
    for unit in record["timestamps"]:
        for part in unit.get("spans") or [unit]:
            start, end = part["start_ms"], part["end_ms"]
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                raise ValueError("原始标注时间区间无效")
            text = part.get("text_plain", part.get("source_text", part.get("text")))
            if not isinstance(text, str):
                raise ValueError("原始标注片段缺少正文")
            parts.append((start, end, text, part.get("language", unit.get("language")),
                          part.get("speaker", unit.get("speaker"))))
    return parts


def check_edit(edit, parts):
    left, right = edit["start_ms"], edit["end_ms"]
    covered = [p for p in parts if p[0] < right and p[1] > left]
    if not covered:
        return "候选区间没有对应原文"
    if any(start < left or end > right for start, end, *_ in covered):
        return "候选切点落在已有语音标注内部"
    if any(lang and canonical_language(lang) != edit["source_language"] for _, _, _, lang, _ in covered):
        return "候选区间包含其他语种"
    if any(spk and edit.get("speaker") and spk != edit["speaker"] for *_, spk in covered):
        return "候选区间包含其他说话人"
    if edit.get("source_text") and clean_text(edit["source_text"]) != clean_text("".join(p[2] for p in covered)):
        return "候选原文与完整标注不符"
    return None


def validate_sources(jobs, original_jsonl, translations, issues):
    wanted = {source_key(j["source_audio"], translations.parent): j for j in jobs}
    found, ready = set(), {}
    with original_jsonl.open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                # Most source rows start with audios and contain large nested timestamps.
                # Decode the entire row only when its recording is needed.
                first = FIRST_AUDIO.match(line)
                record = None
                if first:
                    audios, _ = DECODER.raw_decode(line, first.end())
                else:
                    record = json.loads(line)
                    audios = record.get("audios")
                if not isinstance(audios, list) or len(audios) != 1 or not isinstance(audios[0], str):
                    continue
                key = source_key(audios[0], original_jsonl.parent)
                if key not in wanted:
                    continue
                if key in found:
                    ready.pop(key, None)
                    raise ValueError("完整标注中同一音频出现多次")
                found.add(key)
                job = wanted[key]
                parts = source_parts(record if record is not None else json.loads(line))
                edits = []
                for edit in job["edits"]:
                    reason = check_edit(edit, parts)
                    if reason:
                        issues.append({"source_audio": audios[0], "sentence_index": edit["sentence_index"],
                                       "original_jsonl_line": number, "reason": reason,
                                       "status": "annotation_review"})
                        # Sentence times are the edit instructions. Keep enough
                        # evidence to reconcile their labels during alignment.
                        edit = dict(edit, annotation_review=reason)
                    edits.append(edit)
                if edits:
                    ready[key] = dict(job, edits=sorted(edits, key=lambda e: e["start_ms"]),
                                      original_jsonl_line=number, source_path=str(original_jsonl.parent / audios[0].replace("\\", "/")))
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                issues.append({"original_jsonl_line": number, "reason": str(error)})
    for key in sorted(wanted.keys() - found):
        issues.append({"source_audio": wanted[key]["source_audio"], "reason": "在完整标注中未匹配到原录音"})
    return list(ready.values())


def render_job(job, mode, output):
    source = Path(job["source_path"])
    try:
        # Immutable names keep earlier manifests usable if the inputs or edit plan change.
        identity = [1, mode, str(source), job["edits"]]
        for path in [source] + [Path(e["tts_audio"]) for e in job["edits"]]:
            stat = path.stat()
            identity.append([stat.st_size, stat.st_mtime_ns])
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str,
                                           ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
        destination = output / f"{mode}_{digest}.wav"
        row = render(source, job["edits"], mode, destination)
        row.update(source_audio=job["source_audio"], resolved_source_audio=str(source.resolve()),
                   source_language=job["source_language"],
                   original_jsonl_line=job["original_jsonl_line"], mode=mode)
        return row, None
    except (ValueError, RuntimeError, OSError) as error:
        return None, {"source_audio": job["source_audio"], "mode": mode, "reason": str(error)}


def write_line(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False, default=str) + "\n")


def run(original_jsonl, translations, tts_dir, output, *, seed=SEED, workers=WORKERS,
        quota_unit=QUOTA_UNIT, insertion_percent=INSERTION_PERCENT):
    if workers < 1 or quota_unit not in {"tts", "rows"}:
        raise ValueError("WORKERS 须为正整数，QUOTA_UNIT 须为 'tts' 或 'rows'")
    original_jsonl, translations, tts_dir, output = (p.resolve() for p in
                                                      (original_jsonl, translations, tts_dir, output))
    if output == tts_dir or output.is_relative_to(tts_dir):
        raise ValueError("新音频目录须位于 TTS 输入目录之外")
    output.mkdir(parents=True, exist_ok=True)
    manifest = original_jsonl.parent / f"{output.name}.splice.jsonl"
    rejected = manifest.with_suffix(".issues.jsonl")
    if {manifest, rejected} & {original_jsonl, translations}:
        raise ValueError("清单路径与输入 JSONL 冲突")
    jobs, issues = load_jobs(translations, tts_dir)
    print(f"已匹配 {len(jobs)} 条原录音，开始核对完整标注", flush=True)
    jobs = validate_sources(jobs, original_jsonl, translations, issues)
    modes = assign_modes(jobs, seed, quota_unit=quota_unit, insertion_percent=insertion_percent)
    rows, edits = Counter(), Counter()
    with tempfile.NamedTemporaryFile(dir=manifest.parent, delete=False, mode="w", encoding="utf-8") as stage:
        temporary = Path(stage.name)
    try:
        with temporary.open("w", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=workers) as pool:
            for n, (row, issue) in enumerate(pool.map(
                    lambda j: render_job(j, modes[j["source_audio"]], output), jobs), 1):
                if issue:
                    issues.append(issue)
                else:
                    row["original_jsonl"] = str(original_jsonl)
                    write_line(handle, row)
                    group = row["source_language"], row["mode"]
                    rows[group] += 1
                    edits[group] += sum(piece["kind"] == "tts" for piece in row["pieces"])
                if n % 100 == 0:
                    print(f"拼接 {n}/{len(jobs)}，成功 {sum(rows.values())}", flush=True)
        with rejected.open("w", encoding="utf-8") as handle:
            for issue in issues:
                write_line(handle, issue)
        if not rows:
            raise ValueError(f"未生成可用 WAV，详见 {rejected}")
        os.replace(temporary, manifest)
    finally:
        temporary.unlink(missing_ok=True)
    for key in sorted(rows):
        print(f"{key[0]} {key[1]}: {rows[key]} 条新录音，{edits[key]} 个 TTS 位置")
    for mode in ("replacement", "insertion"):
        print(f"全语种 {mode}: {sum(n for (_, m), n in edits.items() if m == mode)} 个 TTS 位置")
    print(f"清单 {manifest}\n异常记录 {len(issues)} 条，见 {rejected}")
    return manifest


def main():
    if TTS_ANNOTATIONS_JSONL is not None and not TTS_ANNOTATIONS_JSONL.is_file():
        sys.exit(f"找不到 TTS 细分时间戳文件，请核对 TTS_ANNOTATIONS_JSONL：{TTS_ANNOTATIONS_JSONL}")
    if EXISTING_SPLICE_MANIFEST is None:
        planned = ORIGINAL_JSONL.resolve().parent / f"{OUTPUT_AUDIO_DIR.resolve().name}.splice.jsonl"
        produced = {planned, planned.with_suffix(".issues.jsonl"), planned.with_suffix(".timestamped.jsonl"),
                    planned.with_suffix(".timestamped.issues.jsonl")}
        inputs = (ORIGINAL_JSONL, TRANSLATIONS_JSONL, TTS_ANNOTATIONS_JSONL)
        if any(p is not None and p.resolve() in produced for p in inputs):
            sys.exit("输入文件路径与自动生成的拼接或标注清单冲突，请核对顶部路径")
        manifest = run(ORIGINAL_JSONL, TRANSLATIONS_JSONL, TTS_AUDIO_DIR, OUTPUT_AUDIO_DIR)
    else:
        manifest = Path(EXISTING_SPLICE_MANIFEST)
    if TTS_ANNOTATIONS_JSONL is None:
        return 0
    timestamped = manifest.with_suffix(".timestamped.jsonl")
    rejected = manifest.with_suffix(".timestamped.issues.jsonl")
    kept, failed = annotate_manifest(manifest, ORIGINAL_JSONL, TTS_ANNOTATIONS_JSONL, timestamped, rejected)
    print(f"完整标注 {kept} 条：{timestamped}\n标注异常 {failed} 条：{rejected}")
    return 0 if kept else 1


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit("请在脚本顶部配置路径和参数，然后运行 python splice_codeswitch.py")
    sys.exit(main())
