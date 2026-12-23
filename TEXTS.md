# 中文术语合成服务器运行指南

压缩包自带数据、词表、配置和运行代码。解压到独立目录，进入包含 `run.py` 的目录。模型、Python 环境和参考录音放在服务器上。已有项目环境时只需补装 Excel 读取依赖。

```bash
source /data/yb/vens/qwen3-tts/bin/activate
python3 -m pip install openpyxl==3.1.5
```

如需在新 Linux GPU 容器中从头安装，可用 `python3 -m venv --system-site-packages /data/yb/vens/qwen3-tts`，激活后运行 `bash scripts/setup_env.sh`。已有可用环境请跳过这步。

## 1. 编辑 configs/texts.yaml

| 字段 | 使用方法 |
| --- | --- |
| `voices.root` | 填入可以用于合成的中文录音目录，支持嵌套目录。请把输出和参考库分开。 |
| `model.path` | 默认使用本地 Qwen3-TTS-12Hz-1.7B-Base。 |
| `output.dir` | 首次使用单独的新目录。原始文本和录音不改写。 |
| `runtime.gpus` | 默认四卡 0–3，八卡可填 `[0,1,2,3,4,5,6,7]`。每卡默认 16 段。 |
| `input.path`、`text.workbook` | 随包文件默认已配置好。相对路径以 YAML 所在目录为准。 |

输入每行一个对象。程序读 `text`，用 `term` 确定目标术语，保留包括 `id` 在内的原字段。文件名按输入物理行号生成，重复的 id 不会覆盖音频。

## 2. 预检并试听

```bash
bash scripts/texts.sh check
bash scripts/texts.sh listen
```

预检读取两份数据和参考录音，不加载模型，也不写输出。查看 `glossary.target_not_found` 和 `voice_report`。试听默认使用 GPU 0，可用 `TRIAL_GPU=4 bash scripts/texts.sh listen` 更换。脚本从 `input.trial_terms` 中每词选第一条，按原输入顺序分别生成两组，分配相同参考音色。试听目录为正式输出目录加 `-trial-spaced` 和 `-trial-separated` 后缀。

先听两组中相同文件名的 SPDT、CTMT、ICT 等，核对字母是否缺失、连成单词或停顿过重。在 `text.spelling_style` 选 `spaced` 或 `separated`。后者仅把表格中已按空格分开的连续单字母换成顿号间隔。两组都不会自动把任意英文单词拆成字母。若个别词发音仍不准，可以在 `text.overrides` 里为该原词写出完整口播形式，再换新输出目录试听。

词表默认取「完整词库」的第一读法，`pronunciation_choice` 可设 `second` 或 `seeded`。缺少第二读法时仍用第一种。空白目标保留原词。程序按原词定位读法片段，型号和拼读串在分段时保持完整。`fragment_sources` 仅在自动对齐困难时指定精确的原文片段。多片段按顿号分隔，按顺序匹配。正文内其他已标注词也参与匹配，区分大小写和空格。可核对输出中的 `plan.json` 查看实际送入模型的文本。

## 3. 全量运行

```bash
bash scripts/texts.sh run
# 另开终端，在同一目录监控
bash scripts/texts.sh progress
```

也可用 `python3 -u run.py --config configs/texts.yaml --reference-dir /path/to/recordings --gpus 0,1,2,3`。中断后保持数据、录音、配置和输出目录不变，重跑同一命令。调整读法或音色库请换新目录。

- `audio/` 存放每行的完整录音。片段在 `segments/`，用于续跑，预留两套 WAV 的空间。
- `with_audio.partial.jsonl` 在运行中按完成顺序更新，收尾后移除。`with_audio.jsonl` 按原顺序输出，每条新增 `audio` 绝对路径。另有 JSON 数组版。失败条目保留并写入 null，详情见 `failures.json` 和 `manifest.jsonl`。
- `voices.json` 记录可用文件及截取位置。用 `start_frame / sample_rate` 可计算起点秒数。`voice_report.json` 记录分配情况与跳过原因。`manifest.jsonl` 可按 `voice_id` 关联音色。

## 音色和节奏

支持 WAV、FLAC、MP3 和 OGG，取决于服务器上的 libsndfile 解码能力。每个文件选一个候选音色，默认比较最多 16 个窗口，选 3–8 秒的连续片段，过滤过短、低活动量和严重削波的录音。仅依据波形能量做筛选，无法识别身份、分离多人或排除所有音乐噪声。尽量使用单人近讲录音。多个文件可能来自同一位说话人。任务条数足够时，每个合格文件至少分配一次，各文件分配行数相差最多一条。不同片段沿用本条音色。

无转写时默认只提取音色，推理后端将使用过的说话人向量缓存到 `voices.cache_dir`。原录音始终由用户保管。需要更接近原说话节奏时，可提供不超过 8 秒的单人短录音和完全对应的同名 UTF-8 文本，改为 `voices.mode: auto`。截短的长录音始终采用音色模式，以免将全篇转写错配到局部片段。

内部拼接按句末、分句、其他位置选择可复现的不同停顿，不添加口头禅或篡改原文。真实的语气、读音准确性和音色相似度仍需试听确认。
