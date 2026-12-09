"""第二步。按匹配 JSON 混音，输出 WAV 和可交给 Fourth recast_1s 的时间戳 JSONL。"""
from pathlib import Path

from codeswitch.overlap_audio import build


MATCH_JSON = Path("/data/augmented/speech_overlap/matches.json")
WAV_DIR = Path("/data/augmented/speech_overlap/wavs")
TIMESTAMPED_JSONL = Path("/data/augmented/speech_overlap/timestamped.jsonl")
ISSUES_JSONL = Path("/data/augmented/speech_overlap/rejected.jsonl")
FOREGROUND_ADVANTAGE_DB = 16.0  # 重叠时的目标前景优势；底轨另做低通并按短时响度压低重音
WORKERS = 4


if __name__ == "__main__":
    build(MATCH_JSON, WAV_DIR, TIMESTAMPED_JSONL, ISSUES_JSONL, FOREGROUND_ADVANTAGE_DB, WORKERS)
