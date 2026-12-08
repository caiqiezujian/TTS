# 批量添加背景音：Kaldi VoxCeleb 配方的 Python 移植

`add_back` 对一个文件夹中的音频批量添加背景音。输入是已经生成的语音，输出是独立目录中的 WAV；保留相对目录和文件主名。它不调用 Qwen3-TTS，也不需要 GPU 或 Kaldi 二进制程序。

实现参考 Kaldi VoxCeleb v2 的 MUSAN 配方及加性噪声的 SNR 缩放方法，使用 NumPy、SciPy 和 SoundFile 重新实现音频处理。**这不是 Kaldi 官方程序的逐样本等价实现。** 上游出处、许可及差异见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 1. 先准备背景素材

语音输入和背景素材是两套文件。音色克隆库 `voices/` 用于 TTS；本工具从单独的 **MUSAN** 素材库选择环境噪声、音乐或背景讲话。

MUSAN 官方下载页：[OpenSLR SLR17](https://www.openslr.org/17/)。官方完整压缩包标注约 **11 GB**，首次使用需另行下载并解压；代码仓库不包含这批素材。

在服务器项目根目录执行：

```bash
cd /data/yb/Code/TTS
source /data/yb/vens/qwen3-tts/bin/activate

python3 add_back/download_musan.py --dest /data/yb/datasets/musan
```

已下载压缩包时，可以直接解压本地文件：

```bash
python3 add_back/download_musan.py \
  --archive /data/yb/downloads/musan.tar.gz \
  --dest /data/yb/datasets/musan
```

默认官方地址会验证 OpenSLR 公布的 [MD5 校验值](https://www.openslr.org/resources/17/checksum.md5)，并计算、记录 SHA-256。`--url` 可指定下载地址；使用自定义地址时不套用官方 MD5，建议同时通过 `--sha256` 提供从可信渠道获得的预期 SHA-256。下载和解压只在明确运行这个命令时发生；混音命令不会自动下载大型素材。

下载缓存位于目标目录同级的 `.musan-download/`，中断后再次运行同一命令可以续传。完整压缩包默认保留，因此磁盘需同时容纳压缩包和解压素材。`--dest` 必须尚不存在，下载器不会覆盖已有目录；临时解压完成并验证结构后才发布最终目录。

如果已经有解压好的 MUSAN，直接在配置中填写它的目录即可，不必再次运行下载器。典型结构为：

```text
/data/yb/datasets/musan/
├── noise/
│   ├── free-sound/
│   └── sound-bible/
├── music/
└── speech/
```

下载工具会保留素材包中的说明、许可和标注文件。MUSAN 有多个来源，素材使用时应保留这些文件；它们的许可与 Kaldi 代码许可分别管理。

## 2. 沿用现有环境

使用已经准备好的 `/data/yb/vens/qwen3-tts` 环境即可，不需要重新创建环境。查看本工具所需包是否可导入：

```bash
python3 -c "import numpy, scipy, soundfile, yaml; print('add_back CPU dependencies OK')"
```

如果缺少这些 CPU 包，安装独立的需求文件：

```bash
python3 -m pip install -r add_back/requirements.txt
```

这个需求文件不安装或升级 vLLM、vLLM-Omni、PyTorch 或 CUDA。

## 3. 配置输入、输出与背景目录

默认使用 [config.yaml](config.yaml)。它适合“人声清楚，背景轻一些”的用途：

```yaml
input:
  dir: /data/data_process/yb/multilingual_asr/data/TTS-translations

background:
  root: /data/yb/datasets/musan

output:
  dir: /data/data_process/yb/multilingual_asr/data/TTS-translations-bg
```

以上仅展示要修改的路径字段，其他配置保留文件中的内容。配置文件中的相对路径以该配置所在目录为基准；命令行 `--input-dir`、`--output-dir` 的相对路径以当前工作目录为基准。

默认递归扫描输入目录，支持 WAV、FLAC、OGG、MP3；隐藏文件和隐藏目录始终忽略。`input.exclude_dirs: [segments]` 排除 TTS 中间片段目录，普通音频目录可将它改为 `[]`；`input.recursive` 和 `input.extensions` 控制递归及扩展名。这样直接把 TTS 输出目录设为输入时，处理的是最终音频。实际格式解码由 SoundFile/libsndfile 提供，预检会明确报告不支持或损坏的文件，可先将这些文件转换为 WAV。

例如：

```text
输入：
TTS-translations/
  5kXrj4PuriE_237.51_266.46_text1.wav
  subdir/example.flac
  segments/r_xxxxx_000000.wav

默认输出：
TTS-translations-bg/
  5kXrj4PuriE_237.51_266.46_text1.wav
  subdir/example.wav
```

输出统一为 WAV，保持输入音频的采样率、声道数和帧数。背景素材按输入采样率处理后混入。若 `example.wav` 与 `example.flac` 映射到同一个输出名，预检会报错，不会覆盖。

输入、输出和背景目录应分别存放；输出目录不能与输入目录相同或相互嵌套。

## 4. 先预检，再运行

```bash
python3 add_back/run.py --config add_back/config.yaml --dry-run

python3 add_back/run.py --config add_back/config.yaml
```

预检只展示扫描和任务计划，不生成混音文件。默认使用 8 个 CPU 工作进程，可以按服务器 CPU 和磁盘情况调整：

```bash
python3 add_back/run.py --config add_back/config.yaml --workers 8
```

也可以临时覆盖输入、输出目录：

```bash
python3 add_back/run.py --config add_back/config.yaml \
  --input-dir /data/yb/my_audio \
  --output-dir /data/yb/my_audio_with_background
```

每条音频独立处理，输出目录保存 `manifest.jsonl` 混音清单、`summary.json` 汇总，以及 `.add_back/` 内的运行计划与逐文件续跑状态。清单记录输入、背景类别、所选素材、截取位置、SNR 及处理结果，方便查错和复现。固定种子后，改变 CPU 工作进程数不会改变素材分配。

成功运行后，`summary.json` 中 `failed` 应为 0，`success` 应等于 `total`。`processed` 是本次实际处理的文件数，`skipped` 是已完成且校验通过、因此跳过的文件数。若有失败，命令返回非零退出码，并在清单中记录对应错误。

正确完成的结果支持续跑跳过，检查包括输出音频形状和文件 SHA-256；删除或损坏的输出可在再次运行时重建。保留 `.add_back/`，避免丢失续跑记录。更换背景配置或输入内容时，应使用新的输出目录；程序不会把不匹配的已有文件当作本次成功结果。

## 5. 轻背景配置与原配方参数配置

提供两份完整配置：

| 配置 | 背景类型与 SNR | 用途 |
|---|---|---|
| `config.yaml` | 默认仅 `noise`；单条背景；25～30 dB 均匀随机，附加背景峰值限制 | 人声优先、较轻的背景 |
| `config.kaldi_voxceleb.yaml` | `noise`、`music`、`speech` 随机选择，沿用下表的离散 SNR 与层数；关闭附加背景峰值限制 | 复用 Kaldi 配方中的较强抗噪增强参数 |

原配方参数配置默认写入单独的 `TTS-translations-kaldi` 目录：

```bash
python3 add_back/run.py --config add_back/config.kaldi_voxceleb.yaml --dry-run
python3 add_back/run.py --config add_back/config.kaldi_voxceleb.yaml
```

Kaldi VoxCeleb v2 的参数来源：[官方 run.sh](https://github.com/kaldi-asr/kaldi/blob/e02e35f0254bb033fab73d1df99fc34123e31d56/egs/voxceleb/v2/run.sh#L85)。

| 类别 | SNR 候选值，dB | 加入方式 |
|---|---|---|
| `noise` | 15、10、5、0 | 前景噪声依次加入，相邻噪声结束到下一个开始间隔 1 秒 |
| `music` | 15、10、8、5 | 一条背景覆盖语音时长 |
| `speech` | 20、17、15、13 | 同时加入 3～7 条讲话，形成 babble |

**这份配置每个输入只随机选择一种类别，输出一份音频。** Kaldi 原训练脚本分别构建 noise、music、babble 三份数据，本工具不自动生成三份副本，也没有实现该脚本中的 RIR 混响分支。

SNR 越大，背景越轻。25～30 dB 是本项目针对轻背景需求设置的值，不是 Kaldi 原配方的默认值。多人讲话配置的 SNR 按每层背景分别计算；多个背景叠加后的总 SNR 通常更低，因此听起来会更吵。

轻背景配置还设置 `background.max_peak_ratio: 0.25`：按 SNR 缩放并叠加所有背景后，若背景总峰值超过原人声全段峰值的 25%，只将背景整体降低至这个界限。此时实际 SNR 会高于请求值，背景更轻；清单中的 `background_gain` 和实际 SNR 会反映这次额外衰减。该保护是本项目增加的功能，不属于 Kaldi 原配方。设置 `background.max_peak_ratio: null` 可关闭；`config.kaldi_voxceleb.yaml` 默认关闭，保留按原配方 SNR 缩放的语义。

`background.categories` 中每类可配置：

- `weight`：选中该类别的相对权重，0 表示不选。
- `mode`：`background` 持续覆盖，或 `foreground` 按间隔依次加入。
- `snr_db` 与 `snr_mode`：`uniform` 从两端之间随机取值；`choice` 从列出的离散值中选择。
- `count`：持续背景模式下叠加层数的候选列表，例如 `[1]` 或 `[3, 4, 5, 6, 7]`；前景模式要求 `[1]`，根据语音时长安排一连串事件。
- `interval_seconds`：前景模式下相邻事件间隔。

背景较长时随机截取，较短时按需要重复。长、平稳的素材更适合自然背景；很短的素材反复循环可能产生明显重复感。默认音量较轻不代表所有素材都适合，正式批量运行前应先用一小批真实语音试听。

## 6. 能量口径与验证范围

无混响时，Kaldi 的加性噪声使用输入语音的整体均方能量来计算缩放。本模块同样按整段 RMS 能量控制 SNR，不使用 VAD 来识别有效说话区间。含长静音的语音，其能量口径与仅对说话区间计算不同。

多层背景分别缩放后再相加，再应用启用时的 `background.max_peak_ratio` 背景峰值保护。清单同时记录各层请求的 SNR 和总背景的实际 SNR；前景只覆盖部分语音、多层同时叠加或触发背景峰值保护时，这两个数可以不同。若最终混合音频的峰值仍过大，整体等比例衰减至 `output.peak`，不通过硬截断制造失真。最后这一步将语音和背景一起衰减，保留二者已经确定的比例。清单中的能量测量在写出 PCM WAV 前完成，量化后可能有细小差异。

整段 SNR 不是每一瞬间听感的保证，背景峰值保护也只是相对于原人声**全段最大峰值**的界限，并不表示每个时刻背景都低于当时的人声振幅；人声停顿时仍可能听到背景。不同素材的频谱和突发事件仍需通过试听确认。

本模块没有复现 Kaldi 的全部音频读写、默认输出能量归一化和随机数细节，也没有实现 RIR 卷积。测试可以验证 SNR、时长、声道、可复现性和断点行为，不能代替实际素材的试听。批处理耗时取决于音频总时长、CPU、重采样和磁盘吞吐。
