# 文件夹批量添加背景音

在 [config.yaml](config.yaml) 中填写原音频目录、生成音频目录、背景素材目录和背景音强度，然后运行脚本。背景目录可以任意嵌套，所有支持格式的音频都加入同一个随机素材池，无需整理成 `noise/music/speech`。短背景默认随机接续其他素材，直到覆盖整条原音频。

本工具沿用 Kaldi VoxCeleb 配方的 SNR 缩放方法，以 NumPy/SciPy/SoundFile 独立实现；不需要 Kaldi 程序或 GPU，不承诺与原程序逐样本一致。上游来源和实现差异见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 1. 配置和运行

日常使用修改 `add_back/config.yaml`，不需要修改 Python 代码。完整配置示例：

```yaml
input:
  dir: /data/data_process/yb/multilingual_asr/data/TTS-translations
  recursive: true
  extensions: [.wav, .flac, .ogg, .oga, .mp3, .opus, .aif, .aiff, .aifc, .au, .snd, .caf, .w64, .rf64]
  exclude_dirs: []

background:
  root: /data/yb/datasets/my_background_audio
  layout: recursive
  short_audio: concatenate
  snr_db: [25, 30]
  max_peak_ratio: 0.25

output:
  dir: /data/data_process/yb/multilingual_asr/data/TTS-translations-bg
  peak: 0.98
  resume: true

seed: 42
runtime:
  workers: 8
  progress_every: 100
  progress_interval_seconds: 5
```

把 `background.root` 改成自己的背景音文件夹即可使用更多素材。仓库默认值 `./backgrounds` 指向随代码提供的 20 条录音，仅作为可直接使用的素材库，程序不限制背景素材数量。

```bash
cd /data/yb/Code/TTS
source /data/yb/vens/qwen3-tts/bin/activate

# 预检配置、文件数量和输出路径，不写入音频。
python3 add_back/run.py --config add_back/config.yaml --dry-run

# 正式生成。
python3 add_back/run.py --config add_back/config.yaml
```

也可以直接运行 `python3 add_back/run.py`，默认读取脚本旁的 `add_back/config.yaml`，不受当前工作目录影响。YAML 中的相对路径相对于该 YAML 所在目录解析。

命令行可临时覆盖几个常用参数，命令行相对路径按当前工作目录解析：

```bash
python3 add_back/run.py --config add_back/config.yaml \
  --input-dir /data/yb/my_audio \
  --output-dir /data/yb/my_audio_with_background \
  --background-dir /data/yb/my_background_audio \
  --workers 8
```

如果现有环境缺少 CPU 依赖，执行 `python3 -m pip install -r add_back/requirements.txt`。无需重新创建虚拟环境；这个需求文件不包含 vLLM、PyTorch 或 CUDA。

### 运行进度与启动等待

脚本启动即打印 `[startup]`，随后显示配置读取、输入扫描 `[scan-input]`、背景扫描 `[scan-background]`、续跑校验 `[resume]`、启动进程 `[workers]`、混音 `[mixing]` 和完成 `[finish]`。扫描日志包含已检查数量和当前文件/目录；混音日志包含完成数量、失败数、吞吐、距上次完成的时间和最早尚未完成的文件。

`runtime.progress_interval_seconds` 默认 5 秒。即使正在等待一个音频读取、SHA256 校验或首个工作进程返回，主进程也会定时报告当前状态；完成第一条、每 `progress_every` 条和全部完成时额外打印。心跳日志只说明主进程仍在运行，不表示当前文件已经处理完；长期停留在同一个文件且计数不变时，可用日志中的路径进一步排查磁盘或该文件。

过程日志写到 stderr 并立即刷新，`--dry-run` 的 stdout 仍是一份可解析的 JSON。保存完整运行日志可用：

```bash
python3 -u add_back/run.py --config add_back/config.yaml 2>&1 | tee add_back.log
```

旧配置不添加 `progress_interval_seconds` 也默认每 5 秒报告。修改打印频率不会改变音频结果或续跑指纹；此次日志更新可以继续使用本版已有的输出目录。

## 2. 任意嵌套背景目录与短素材拼接

以下目录中的音频都会进入随机池，目录名称不影响选择：

```text
my_background_audio/
  recording.wav
  room/
    fan.flac
    more/
      short_background.mp3
  collection_2/
    audio.ogg
```

`background.layout: recursive` 会从 `background.root` 递归扫描，不要求 MUSAN 的分类目录；背景目录中的隐藏文件和隐藏子目录也会扫描。文件扩展名不区分大小写。程序不跟随目录符号链接；指向所配置目录之外的音频文件符号链接会报错。

支持扫描 `.wav`、`.flac`、`.ogg`、`.oga`、`.mp3`、`.opus`、`.aif`、`.aiff`、`.aifc`、`.au`、`.snd`、`.caf`、`.w64`、`.rf64`。具体编码是否能解码取决于 SoundFile/libsndfile。非音频文件忽略；支持扩展名的文件若损坏或不能解码，会在预检中报告路径。M4A/AAC 等未列出的格式需要先转成 WAV，本工具不会自动调用 FFmpeg。

每条原音频独立随机挑选背景。`background.short_audio` 决定素材不足原音频长度时如何补齐：

| 设置 | 处理方式 |
|---|---|
| `concatenate`（默认） | 依次随机挑选素材并拼接，素材池有多条时避免相邻两段选中同一个文件；最后一段截到所需长度。 |
| `repeat` | 随机选一条素材，循环拼接这一条，最后截到所需长度。 |

例如原音频 32 秒、背景素材都是几秒长，默认会形成 `素材 A → 素材 B → 素材 C → …`，拼到 32 秒，然后整条叠加到原音频上。即使背景库只有一条短音频，也会重复补齐。背景素材足够长时，随机截取所需时长。

背景会先重采样到原音频采样率，再按样本数拼接，最终背景与原音频帧数一致。不会有意在片段之间插入静音，也不会缩短原音频。当前直接拼接，没有交叉淡化；不同素材之间的场景切换或边界可能听得出来。原素材自身含有的静音会保留。

拼接完成后才按整条背景的 RMS 调整强度，因此一条输出使用一个目标 SNR。不是给每个小片段分别匹配响度；某个片段的自然强弱变化会保留。`manifest.jsonl` 记录选择了哪些素材及其拼接位置，方便复查。

## 3. 背景音量如何调

`background.snr_db` 控制原音频与背景的平均能量比，**数值越大，背景越轻**：

| 设置 | 相对强度 |
|---|---|
| `[30, 35]` | 比默认更轻。 |
| `[25, 30]` | 默认，每条音频在这个区间内随机选择。 |
| `[20, 25]` | 比默认更明显。 |
| `28` 或 `[28, 28]` | 所有音频固定使用 28 dB 目标 SNR。 |

这不是播放器音量百分比。程序根据原音频和背景各自的整段 RMS 缩放背景，避免不同素材的原始音量差异直接带入结果；不使用 VAD 活动语音能量。

`background.max_peak_ratio: 0.25` 额外约束背景总峰值不超过原音频整段峰值的 25%，必要时只降低背景。这个比例不代表每个时刻都具有相同的原音频/背景比例；它也不是“背景音量为 25%”。设为 `null` 可关闭该约束，仅按目标 SNR 缩放。

`output.peak: 0.98` 控制最终混音峰值。只有可能超过上限时才对整段混音共同衰减，不会自动放大原音频。清单记录请求 SNR、实际 SNR 和增益；峰值约束可能让实际 SNR 高于目标值，即背景更轻。这项额外的背景峰值约束不属于原 Kaldi 配方。

## 4. 输入、输出和并行处理

默认递归扫描输入目录，`input.exclude_dirs: []` 不额外排除目录；如果仅处理最终 TTS 音频，要排除其中的中间片段，可设置 `input.exclude_dirs: [segments]`。输入侧隐藏文件/目录仍忽略。输入格式由 `input.extensions` 指定。

输出为 PCM16 WAV，保留输入音频的完整帧数、采样率、声道数、文件主名和相对子目录：

```text
输入/
  5kXrj4PuriE_237.51_266.46_text1.wav
  subdir/example.flac

输出/
  5kXrj4PuriE_237.51_266.46_text1.wav
  subdir/example.wav
  manifest.jsonl
  summary.json
  .add_back/
```

原始文件保留。输出目录必须与输入、背景目录分开，不能相同或相互嵌套。不同输入扩展名若映射到同一个 WAV 名，会在预检时报错。

`runtime.workers` 是 CPU 进程数，默认 8；无需 GPU。固定 `seed` 后，每条输入的随机选择可复现，改变进程数不改变素材分配。

`summary.json` 中 `success == total` 且 `failed == 0` 表示全部完成。中断后运行相同命令可以续跑：程序通过输出 SHA256 检查已完成文件，跳过有效结果，补做缺失或损坏结果。修改输入内容、背景库或音量参数时，使用新的输出目录；保留 `.add_back/` 状态目录用于续跑。

从原来参数写在 `run.py` 的版本升级时，需要填写 YAML，并使用新的输出目录。本版的处理计划版本已更新，不能直接续跑旧版 `add_back` 的输出目录；旧音频会保留。

## 5. 内置素材和可选 Kaldi 分类配置

[backgrounds/](backgrounds/) 中仍保留 **20 条、每条 20～30 秒的录音，WAV 合计约 17.51 MiB**，来源、许可和裁剪信息见该目录说明与清单。使用自己的素材时只需修改 `background.root`；中英文音频都可以使用同一个背景库。

如果需要 MUSAN 的分类权重、间隔噪声事件或多人讲话叠加，仍可使用 [config.kaldi_voxceleb.yaml](config.kaldi_voxceleb.yaml)。含 `background.categories` 的旧配置默认按 MUSAN 分类目录解析；普通文件夹批处理使用上面的 `layout: recursive` 配置即可。

```bash
# 仅在确实需要官方完整 MUSAN 时使用。
python3 add_back/download_musan.py --dest /data/yb/datasets/musan
python3 add_back/run.py --config add_back/config.kaldi_voxceleb.yaml
```

这个可选下载器下载约 11 GB 的官方完整压缩包，支持续传、官方 MD5 校验、安全解压并记录 SHA256；`--dest` 必须不存在，已有解压素材时直接配置路径。已有官方压缩包可用 `--archive /path/musan.tar.gz`。来源：[OpenSLR MUSAN](https://www.openslr.org/17/)。

原配方参数配置使用噪声 15/10/5/0 dB、音乐 15/10/8/5 dB、多人讲话 20/17/15/13 dB（同时 3～7 条），并关闭额外背景峰值约束。每个输入只随机选择一种类别输出一份音频；不自动生成原 Kaldi 训练配方中的多份增强副本，也不实现 RIR 混响。
