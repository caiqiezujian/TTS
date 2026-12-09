"""第一步。在预重铸时间戳 JSONL 中寻找跨语种重叠位置，输出匹配 JSON。"""
from pathlib import Path

from codeswitch.overlap import atomic_json, plan


# 修改这里的绝对路径即可，不需要命令行参数。
SOURCE_JSONL = Path("/data/yb/Code/OmniCommit/Fourth/datasets/timestamps/All_data/timestamps_filter.interleaved.jsonl")
EXCLUDED_JSONL = Path("/data/datasets/already_processed.jsonl")  # 改为已经处理过的数据集；目录可以不同
MATCH_JSON = Path("/data/augmented/speech_overlap/matches.json")

# 键的顺序是（重叠时转录的前景语种，重叠后继续转录的底轨语种）。
LANGUAGES = ("zh", "en", "ko", "ja", "ru", "pt", "es", "fr", "de")
MATCHES_PER_DIRECTION = 600
DIRECTION_TARGETS = {
    (front, base): MATCHES_PER_DIRECTION
    for front in LANGUAGES for base in LANGUAGES if front != base
}
SEED = 42
SAMPLED_RECORDINGS_PER_LANGUAGE = 2500
LIMITS = {
    "duration_ms": [3000, 7000],        # 允许其中任意可对齐的整数毫秒长度
    "edge_padding_ms": 250,             # 窗首、窗尾最多各带多长的标注间隙
    "min_simultaneous_fraction": 0.50,  # 双轨标注语音交集占整个窗口的比例
    "max_resume_gap_ms": 1000,          # 底轨下一段起声最晚距重叠结束 1 秒
    "resume_window_ms": 4000,
    "min_resume_speech_ms": 2000,       # 后面 4 秒内至少 2 秒底轨有语音标注
}


def main():
    if len({p.resolve() for p in (SOURCE_JSONL, EXCLUDED_JSONL, MATCH_JSON)}) != 3:
        raise ValueError("完整数据集、排除数据集和输出清单需要分别配置到三个路径")
    manifest = plan(SOURCE_JSONL, DIRECTION_TARGETS, SEED, SAMPLED_RECORDINGS_PER_LANGUAGE, LIMITS,
                    excluded_jsonl=EXCLUDED_JSONL)
    atomic_json(MATCH_JSON, manifest)
    audit = manifest["candidate_filter"]
    print(f"排除清单 {audit['exclusion_unique_names']:,} 个文件名，在完整集命中 "
          f"{audit['exclusion_names_found']:,} 个，共排除 {audit['excluded_rows']:,} 行。")
    print(f"排除后单语条数 {audit['monolingual_by_language']}。")
    print(f"匹配 {len(manifest['matches'])} 对。各方向缺额见 directions，源记录异常见 source_issues。{MATCH_JSON}")


if __name__ == "__main__":
    main()
