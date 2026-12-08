# 文件夹批量添加轻背景音

给一个输入音频文件夹，得到一个包含加背景音后完整 WAV 的输出文件夹。背景素材随代码放在 `backgrounds/noise/`，日常运行不需要下载整套 11 GB MUSAN，也不需要填写 YAML。

本工具沿用 Kaldi VoxCeleb 配方的 SNR 缩放方法，以 NumPy/SciPy/SoundFile 独立实现；不需要 Kaldi 程序或 GPU，不承诺与原程序逐样本一致。上游来源和实现差异见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 1. 最简单的运行方式

在 [run.py](run.py) 开头修改两行：

```python
INPUT_DIR = "/data/data_process/yb/multilingual_asr/data/TTS-translations"
OUTPUT_DIR = "/data/data_process/yb/multilingual_asr/data/TTS-translations-bg"
```

然后执行：

```bash
cd /data/yb/Code/TTS
source /data/yb/vens/qwen3-tts/bin/activate
python3 add_back/run.py
```

也可以只在命令行给输入、输出路径：

```bash
python3 add_back/run.py \
  --input-dir /data/yb/my_audio \
  --output-dir /data/yb/my_audio_with_background
```

预检时加 `--dry-run`，检查文件数量和输出路径，不生成音频。

```bash
python3 add_back/run.py --dry-run
```

如果现有环境缺少 CPU 依赖：

```bash
python3 -m pip install -r add_back/requirements.txt
```

无需重新创建虚拟环境。这个需求文件不包含 vLLM、PyTorch 或 CUDA。

## 2. 已固定的处理参数

音量和并行参数统一写在 `run.py` 顶部：

```python
BACKGROUND_DIR = Path(__file__).resolve().parent / "backgrounds"
SNR_DB = (25.0, 30.0)
MAX_BACKGROUND_PEAK_RATIO = 0.25
OUTPUT_PEAK = 0.98
WORKERS = 8
SEED = 42
RECURSIVE = True
EXCLUDE_DIRS = ("segments",)
```

每条语音随机选一条背景素材，随机截取位置，按 25～30 dB SNR 控制平均强度。SNR 越大，背景越轻。背景较短时循环到语音长度；输出始终保留输入音频的帧数、采样率和声道数。

若背景有突然很强的峰值，会进一步降低背景，使其总峰值不超过原人声全段峰值的 25%。如果最终混音仍可能削波，才对整段混音共同衰减。清单记录请求 SNR、实际 SNR 和额外增益；实际 SNR 可以因背景峰值保护而高于请求值。这是本工具针对轻背景加入的保护，原 Kaldi 配方没有这项限制。

处理使用整段 RMS，不使用 VAD 活动语音能量。峰值比例相对于整段最大峰值，不代表每一瞬间都具有相同的人声/背景比例。

## 3. 输入与输出对应关系

默认递归扫描 WAV、FLAC、OGG、MP3，并输出 PCM16 WAV；格式是否可解码取决于 SoundFile/libsndfile。输入文件主名和子目录结构保留：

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

原始文件保留；输入和输出目录必须分开，不能相同或相互嵌套。不同扩展名若映射到同一个 WAV 名，会在预检时报错。

隐藏文件/目录始终忽略。默认 `EXCLUDE_DIRS = ("segments",)` 跳过 TTS 的中间片段，处理最终完整音频；如果普通输入目录中的 `segments/` 也需要处理，将其改成 `()`。

`manifest.jsonl` 记录所选背景、截取位置、音量参数和结果。`summary.json` 中 `success == total` 且 `failed == 0` 表示本次全部完成。

中断后可运行相同命令续跑。程序通过输出 SHA256 检查已完成文件，跳过有效结果，补做缺失或损坏结果。固定种子后，改变 CPU 进程数不改变素材分配。修改输入内容、背景库或音量参数时，使用新的输出目录；保留 `.add_back/` 状态目录用于续跑。

## 4. 小型背景库

默认素材在 [backgrounds/](backgrounds/)，已包含 **20 条、每条 20～30 秒的录音，WAV 合计约 17.51 MiB**。来源、具体条目和裁剪信息见其中的清单与说明。它们作为普通 WAV 随仓库提交，不需要额外执行下载器。

10～20 条不同的真实环境素材适合先建立小型背景库。随机文件、截取位置和 SNR 能增加组合变化，但不会凭空增加新的环境类别；后续按实际听感再补充素材。

本轮仅提供环境噪声，默认不加入音乐或其他人的讲话。声音来源不需要与中文/英文一一对应；同一背景库可用于两种语言。

## 5. 可选：完整 MUSAN 和原 Kaldi 参数

日常入口不读取 YAML。旧脚本仍可显式通过 `--config` 使用 [config.yaml](config.yaml)；该文件也已指向内置小素材库。需要完整 MUSAN 的 music/speech 或更强抗噪参数时，才使用 [config.kaldi_voxceleb.yaml](config.kaldi_voxceleb.yaml)。

```bash
python3 add_back/download_musan.py --dest /data/yb/datasets/musan
python3 add_back/run.py --config add_back/config.kaldi_voxceleb.yaml
```

这个可选下载器下载约 11 GB 的官方完整压缩包，支持续传、官方 MD5 校验、安全解压并记录 SHA256；`--dest` 必须不存在，已有解压素材时直接配置路径。已有官方压缩包可用 `--archive /path/musan.tar.gz`。来源：[OpenSLR MUSAN](https://www.openslr.org/17/)。

原配方参数配置使用噪声 15/10/5/0 dB、音乐 15/10/8/5 dB、多人讲话 20/17/15/13 dB（同时 3～7 条），并关闭额外背景峰值约束。每个输入只随机选择一种类别输出一份音频；它不自动生成原 Kaldi 训练配方中的多份增强副本，也不实现 RIR 混响。
