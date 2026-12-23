# Qwen3-TTS 八卡离线批量生成

面向 **Linux + 8 × A800 80GB** 的第一版中英文语音生成流水线。默认 `Qwen/Qwen3-TTS-12Hz-0.6B-Base`，从参考录音库为每条原始文本选择一个固定音色。主要参数集中在 `config.yaml`。

生成后的音频可以用独立的 [add_back 批量背景音工具](add_back/README.md) 处理：在 `add_back/config.yaml` 中配置原音频目录、输出目录、背景素材目录和背景强度，再运行 `python3 add_back/run.py`。背景目录支持任意层级嵌套，短素材默认随机拼接到覆盖完整原音频；默认以较轻的 25～30 dB SNR 混音，CPU 多进程运行，原始音频保留。仓库内置 20 条素材，也可直接改用自己的背景文件夹。

### 英文字段 JSONL、Excel 读音表和真实中文录音

输入使用 `term`、`id`、`text` 时，请使用 [独立运行指南](TEXTS.md) 和 [configs/texts.yaml](configs/texts.yaml)。支持递归取音色、拼读对照试听与按行导出。

### 中文术语长文批量合成

使用 [configs/terms.yaml](configs/terms.yaml) 处理 UTF-8 JSON 数组或 JSONL 文件。每条记录是一个对象，只有非空字符串 `句子` 会送去合成。`术语`、原始 `句子` 和其余字段保留在新文件里。相同术语可以出现多次。示例见 [data/terms.example.jsonl](data/terms.example.jsonl)。

```jsonl
{"术语":"PC","句子":"开会前，先确认手机和PC登录的是同一个账号。"}
```

配置已指向服务器上的 `/data/yb/models/Qwen3-TTS-12Hz-1.7B-Base`。检查 `voices.root` 下有中文参考 WAV，或填写自己的音色库路径。YAML 相对路径按配置文件所在目录解析，命令行路径按当前工作目录解析。

```bash
cd /data/yb/Code/TTS
source /data/yb/vens/qwen3-tts/bin/activate
INPUT=/data/yb/datasets/terms.jsonl  # 换成实际输入文件
python3 run.py --config configs/terms.yaml --input "$INPUT" --dry-run
python3 -u run.py --config configs/terms.yaml --input "$INPUT"
```

省略 `--input` 会使用配置里的 `input.path`，初始指向随仓库提供的两条示例。可用 `python3 -u run.py --config configs/terms.yaml --gpus 0 --output-dir ./outputs/terms-smoke` 先单卡试听这两条，正式任务使用独立的输出目录。

- 预检报告的 `records` 是最终录音数，`segments` 是内部推理片段数。`spoken_segments_preview` 展示第一条的前五个片段，便于核对断句和读法。预检不加载模型。
- `text.pronunciations` 作用于整段「句子」，支持单个读法和候选列表。按原文区分大小写和空格，同一位置优先匹配长词，例如 `ADS 5.0` 优先于 `ADS`。替换发生在分段之前，仅修改送入模型的文字。设为 `{}` 可关闭替换。实际发音请以试听为准。
- `text.pronunciation_choice: seeded` 根据 `generation.seed`、输入行号和术语选择候选。同一行重复出现的同一术语读法一致，不同行可以不同。改为 `first` 则固定使用每个列表的第一项。
- 部分读法只覆盖产品名中的一段。`text.pronunciation_context` 用 `{}` 标记读法所在位置，例如 `CANN版本` 的 `{}版本` 会生成「看N版本」。含两个占位符的 AirEngine 模板按最后一个顿号拆开型号和 WiFi 读法。需要完全按候选内容替换整个术语时，删除对应模板或将整个 `pronunciation_context` 设为 `{}`。
- 每条记录从中文或通用参考库选择一个音色，所有片段共用。默认按朗读文本每段最多 120 字符，优先在句末和分句处切分。跨行片段共同组批，默认 GPU 0～7，每卡批量上限 16。待处理批次较少时只启动所需数量的 GPU 进程。
- 每行按原顺序合成一条完整 WAV，相邻片段之间默认停顿 120 毫秒。文件名使用输入的物理行号，空行略过。合并结束后，输出目录中的 `with_audio.jsonl` 按输入顺序写入原字段和完整 WAV 的绝对路径。

```jsonl
{"术语":"PC","句子":"开会前，先确认手机和PC登录的是同一个账号。","audio":"/data/data_process/yb/multilingual_asr/data/TTS-terms/audio/term_00000001.wav"}
```

如果有片段重试后仍失败，对应行保留并写入 `"audio": null`，程序返回非零退出码。查看 `manifest.jsonl` 和 `failures.json` 定位失败记录。中断后用同一命令继续，保留 `segments/` 和 `state.sqlite3`。修改语料、音色库或实际朗读文本后用 `--output-dir` 指定新目录。

#### 用上轮清单复用旧录音

在 `configs/terms.yaml` 中设置 `input.path` 为本轮完整数据、`input.previous_path` 为上一轮带 `audio` 的结果，`output.dir` 指向新目录。默认 `previous_path: null` 仍按单文件处理。也可直接在命令行指定，下面的 `CURRENT` 请替换为实际路径。

```bash
CURRENT=/data/yb/datasets/terms-new.jsonl
OLD=/data/data_process/yb/multilingual_asr/data/TTS-terms/with_audio.jsonl
OUT=/data/data_process/yb/multilingual_asr/data/TTS-terms-v2
python3 run.py --config configs/terms.yaml --input "$CURRENT" --previous "$OLD" --output-dir "$OUT" --dry-run
python3 -u run.py --config configs/terms.yaml --input "$CURRENT" --previous "$OLD" --output-dir "$OUT"
```

两份输入均支持 JSON 数组和 JSONL。本轮的行数、顺序及元数据由第一份文件决定。匹配使用去除首尾空白、统一换行后的完整「句子」，不依赖行号。标点和内部空格的变化会产生新句子。仅在上一轮出现的行不会带入本轮。

| 预检 `incremental` 计数 | 条件 | 处理 |
| --- | --- | --- |
| `new` | 上轮没有同一句子 | 新生成 |
| `regenerate_pronunciation` | 上轮有同一句子，且本轮「术语」或「句子」命中 `text.pronunciations` | 按当前读法重新合成整条 |
| `regenerate_missing_audio` | 未命中读法，但没有可读的旧 WAV | 补生成 |
| `reuse` | 未命中读法且旧 WAV 可用 | 原样复制到新目录，无需推理 |

命中规则与朗读替换共用相同的大小写和英文词边界，包含 `PC`、`PPT` 等全部配置项。上轮相对音频路径按上轮清单所在目录解析。同一句子若有多条可用录音，会按上轮顺序轮流复用。预检中的 `segments` 只统计要合成的片段。全部复用时可跳过模型和 GPU，复制需要相应的额外磁盘空间。

运行期间可用 `tail -F "$OUT/with_audio.partial.jsonl"` 查看按完成顺序写入的记录。每个完成的 WAV 都在 `audio/` 中，失败行的 `audio` 为 `null`。结束时按本轮输入顺序发布 `with_audio.json` 数组和 `with_audio.jsonl`，随后删除临时清单。`manifest.jsonl` 中的 `action` 可用于核对每条记录的处理方式。断点续跑会根据任务状态重建临时清单，请保持两份输入、旧音频和本轮输出目录不变。

#### 查看正在运行的任务

在仓库目录另开终端运行以下命令。监控只读任务数据库，不启动模型，按 Ctrl+C 只会退出监控。

```bash
python3 -m tts_pipeline.progress --config configs/terms.yaml --watch 10
```

如果启动时使用了 `--output-dir`，监控也传入同一个路径。不加 `--watch 10` 只打印一次。每次采样的 `segments` 包含成功和最终失败的片段，`audio_wavs` 是成品目录下的 WAV 文件数，`unchanged` 是监控观察到片段完成数未变的时间。至少采样两次且有新进度后，`generation_eta` 按近期片段速度估算剩余时分秒，不含最终合并和清单写入。批次长度不同会造成估值波动。

旧版任务在全部片段完成后集中合并，更新代码不会改变已启动的进程。新版术语任务在相邻记录内按长度组批，每条记录的片段齐全后即可在 `audio/` 看到完整音频，生成顺序可能与行号不同。`runtime.progress_seconds` 控制主进程的打印间隔，默认每 10 秒报告一次，`audio` 表示已确认成功的完整录音数和计划总数。

### 用逐句 TTS 拼接语种切换音频

在 `splice_codeswitch.py` 顶部配置五个路径。`ORIGINAL_JSONL` 指向原声的完整时间戳标注，`TRANSLATIONS_JSONL` 指向带整句切点与译文的清单，`TTS_AUDIO_DIR` 默认是 `/data/TTS`，`OUTPUT_AUDIO_DIR` 是新 WAV 目录。新增的 `TTS_ANNOTATIONS_JSONL` 指向逐条 TTS 的细粒度标注，每条有 `audios`、`messages`、`output.segments`（可序列化在 `output` 字符串中）和相对该 TTS 音频起点的 `timestamps`。首次使用安装 CPU 依赖，然后在仓库根目录运行脚本。

```bash
python -m pip install -r codeswitch/requirements.txt
python splice_codeswitch.py
```

按源语种和文件名匹配。例如源音频为 `/original/meeting.wav`、句子的 `languages` 为 `["de"]` 时，即使译成中文，第 1 句也取 `/data/TTS/de/meeting_text1.wav`，第 2 句取 `/data/TTS/de/meeting_text2.wav`。脚本只查看对应语种目录直接包含的 WAV。子目录中的 WAV、根目录的 WAV 和 TTS 生成时的 manifest 均不参与匹配。

同一条录音的所有匹配句一起编辑，句序取翻译 JSONL 的原始顺序，从 1 开始。切点使用原音频内的 `start_ms`、`end_ms`。脚本顶部的 `INSERTION_PERCENT = 50` 使每个源语种的插入式和替换式各占一半。`QUOTA_UNIT = "tts"` 按匹配到原始记录的 TTS 句数分配，改为 `"rows"` 可按原录音条数分配。8 个源语种各有 2,000 句时，目标是每种方式每个语种 1,000 句，总计各 8,000 句。同一条录音始终使用一种方式，恰好对半不可行时取最接近的分配。并发线程数 `WORKERS` 默认为 4，随机种子 `SEED` 默认为 42。运行结束时会打印各语种及全量实际使用的 TTS 句数。

例子中的时间轴清单写入 `/data/datasets/codeswitch_wavs.splice.jsonl`，可检查的问题写入同目录的 `codeswitch_wavs.splice.issues.jsonl`。清单每行指向一个实际生成的新 WAV，`pieces` 按播放顺序记录各原声及 TTS 片段。输入和输出帧区间均为左闭右开，分别使用各自的采样率。时间轴包含静音及文件尾部。后续给某个 TTS 独立对齐时，它的本地 0 点对应该段的 `output_start_frame / sample_rate` 秒；保留的原声用原始时间减去该段的 `input_start_frame / input_sample_rate` 秒，再加同一输出偏移。计算时以帧为准，到导出时间戳时再换算为毫秒。

拼接使用翻译 JSONL 的原始毫秒边界。与完整标注的细块或正文有出入时，用 `annotation_review` 在对应 TTS 段和问题清单上标出，供后续重建标注时复核。TTS 文件缺失或匹配有歧义时，保留对应原声，其他可匹配位置继续处理。替换区间彼此重叠时，该录音进入问题清单。插入式按各句结束时间依次插入。

### 生成供 Fourth 重铸的完整标注

默认一次运行会写出拼接 WAV、`codeswitch_wavs.splice.jsonl` 和 `codeswitch_wavs.splice.timestamped.jsonl`。交给 `Fourth/Data-Scripts/recast_1s.py` 的是最后一个文件。若已生成 WAV 和拼接清单，可以把 `EXISTING_SPLICE_MANIFEST` 填为该清单的 `Path(...)`，再运行同一条命令补标注。要仅拼音频，可将 `TTS_ANNOTATIONS_JSONL` 设为 `None`。

替换以翻译清单的整句区间为单位。原句内所有被替换的原声标注移除，TTS 原有的短语及子时间戳分别平移到新 WAV。插入式保留原句的全部细块。两种方式都按整段 TTS 实际写入的帧数移动后续原声，包含首尾静音。例如一段 2.00 秒的韩语被 3.40 秒中文替换，后续原声顺延 1.40 秒。若中文 WAV 从新音频第 2.00 秒开始，其本地 0.25–1.10 秒的短语会写为 2.25–3.10 秒。

TTS 标注按源语种目录和 WAV 文件名匹配。例如标注里的 `/old/TTS-translations/pt/clip_text1.wav` 可以匹配拼接清单里的 `/data/TTS/pt/clip_text1.wav`。标注文件支持 JSONL 和 JSON 对象数组。同一 TTS 内的细块共用其说话人映射，原说话人再次发言时沿用原编号。按文件名匹配的清单没有跨文件的音色身份，因此每个独立 TTS 文件使用独立的编号空间。

缺少对应的 TTS 标注、文本不一致、切点穿过没有更细标注的发音片段等情况写入 `codeswitch_wavs.splice.timestamped.issues.jsonl`，受影响的录音跳过，其他录音继续处理。复用已有拼接清单时，`ORIGINAL_JSONL` 应指向生成该清单时使用的原始数据，匹配会核对原行号和音频路径。

每张卡启动一个长期驻留的完整推理实例；每个实例通过 vLLM-Omni 的 `AsyncOmni` 提交多个独立请求，由引擎调度批处理。主进程按文本长度组批，空闲卡领取下一批。音频在 GPU 所在进程交给有界写盘线程，不通过多进程队列传输大波形。默认每卡 16 路生成请求、2 个写盘线程、4 个 CPU 数学库线程。

当前机器只完成了 CPU 调度测试和固定版本源码契约核对。**真实模型兼容性、音质和 A800 吞吐需要在目标 Linux GPU 机器执行下面的冒烟测试与压测。这里没有把模拟测试当成 GPU 实测，也不承诺八卡线性加速。**

## 1. 环境与 OmniCommit 的关系

核对的现有代码是 `D:\ICLR\OmniCommit`：主推理后端固定 vLLM 0.11.1；Fourth Web 接受 0.11.1+cu129；Fourth 文档另外记录 GSPO 环境 0.19.1。这里沿用其 spawn 进程隔离、明确的完成检查和版本日志；TTS 使用独立环境，以匹配 Qwen3-TTS 的模型支持。

| 组件 | 本版固定版本 |
| --- | --- |
| Python | 3.10–3.13（固定依赖声明的范围） |
| vLLM | 0.18.0 |
| vLLM-Omni | 0.18.0 |
| PyTorch / torchaudio | 2.10.0 |
| Transformers | 4.57.6 |

完整约束见 `requirements-gpu.txt`。使用 [vLLM-Omni v0.18.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.18.0) 的 API 和 stage config 格式，不能直接换成其他版本。`scripts/setup_env.sh` 只安装到明确选中的已有 venv，不创建或重建环境。实际安装依赖保存在该环境的 `installed-lock.txt`；脚本会执行 `pip check`、CUDA 张量运算和 Qwen3-TTS API 导入检查。

[vLLM 0.18.0](https://pypi.org/project/vllm/0.18.0/) 与 [vLLM-Omni 0.18.0](https://pypi.org/project/vllm-omni/0.18.0/) 均声明 `Python >=3.10,<3.14`。3.12 是先前 GSPO 容器使用的版本，不是 TTS 必须使用的唯一版本。该范围表示依赖声明与主要 wheel 的支持范围，不表示本项目已在全部 Python 版本上完成 GPU 实测；实际环境仍须通过安装检查与试合成。

沿用 FLEX-GSPO 的环境创建方式：**在计划运行 TTS 的 GPU 容器内，用当前 `python3` 和 `--system-site-packages` 显式创建环境**。可以使用现有 `Flex_web` 容器，无需为 TTS 更换容器。GSPO 的历史指南见 `FLEX/FLEX-GSPO/docx/GSPO_v4_新格式数据_完整运行指南.md` 第 2 节；解释器路径以当前容器为准，不能照搬历史镜像中的路径。当前目录统一使用 `/data/yb/vens`。

先进入实际用于推理的 GPU 容器，在挂载的 TTS 项目目录操作。如果激活了 Conda base，先 `conda deactivate`。使用容器中 Python 3.10–3.13 的解释器；用户提供的 `Flex_web` 检查结果为 `/usr/bin/python3`、Python 3.12.12，满足版本范围。**以下创建和安装命令只用于首次准备，已有可用 TTS 环境时跳过这两步，只激活。**

```bash
mkdir -p /data/yb/vens

python3 -m venv \
  --system-site-packages \
  /data/yb/vens/qwen3-tts

source /data/yb/vens/qwen3-tts/bin/activate
python3 -c "import sys; print('Python:', sys.executable); print('Version:', sys.version)"

bash scripts/setup_env.sh
python3 run.py --check-env
```

`--system-site-packages` 让新环境可见容器已有的底层包；它依赖创建环境的容器 Python，不能在宿主机直接激活后当作独立环境。这里只沿用 GSPO 的创建方式：TTS 的 vLLM/Transformers 目标版本与 GSPO 不同，安装脚本会在 TTS venv 中安装固定依赖，本地包优先于继承包。不要在已有 `flex-gspo-online` 环境中运行 TTS 安装脚本。`pip check` 会检查继承包与本地包的依赖关系，GPU/API 检查仍需在目标容器中实际通过。

后续在同一类容器内激活已准备的环境，或执行 `TTS_VENV=/data/yb/vens/qwen3-tts bash run.sh`。安装和启动脚本均按 `TTS_PYTHON`、`TTS_VENV/bin/python`、已激活 venv 的 `$VIRTUAL_ENV/bin/python` 的顺序选择解释器；启动脚本最后还兼容项目 `.venv/bin/python`。安装脚本在没有选择环境、环境缺失或指向基础 Python 时明确失败，不会另建环境。激活新环境前，应清除先前指向其他环境的 `TTS_PYTHON` / `TTS_VENV`，或将它们更新为当前 TTS 环境。`python3 run.py --check-env` 仅显示版本和 GPU 清单，不代替实际试合成。

服务器需提供 Python 3.10–3.13、venv、glibc >= 2.31 和兼容安装 wheel 的 NVIDIA 驱动。检查脚本显示的 Torch CUDA build 与 CUDA 运算结果，不能仅根据系统 `nvcc` 版本判断。首次联网下载依赖/模型；模型放在本地后可直接使用本地路径进行推理。

## 2. 修改主配置

`config.yaml` 已按翻译数据批量生成任务配置：8 张卡、每卡 16 路请求、按目标语言随机选择参考音色、按源音频名与句序命名。输入路径先指向可直接预检的示例；正式运行前修改 `input.path`，有本地模型时再修改 `model.path`。

```yaml
model:
  path: /data/models/Qwen3-TTS-12Hz-0.6B-Base
  revision: null
input:
  path: ./data/translations.example.jsonl  # 替换为正式翻译 JSON/JSONL 文件或目录
  format: auto
  language: auto
voices:
  root: ./voices
  manifest: null
  mode: x_vector_only
  match_language: true
  cache_dir: ./cache/voices
output:
  dir: /data/data_process/yb/multilingual_asr/data/TTS-translations
  naming: auto
  audio_subdir: ""
  gap_ms: 120
```

以上是对应字段示例；其他段落保留原配置。模型也可以填 Hugging Face ID，父进程会先下载一次，再把本地目录交给八个 GPU 实例。需要 1.7B 时把 `model.path` 改为对应 `1.7B-Base`，并使用新的 `output.dir`。已有本地模型目录须含 `config.json`、safetensors 权重和 `speech_tokenizer/`。

所有配置文件中的相对路径以 **config 文件所在目录** 为基准。CLI 的 `--output-dir` 相对当前 shell 目录。`configs/deploy.yaml` 是固定版本的底层引擎配置，正常使用无需编辑。

## 3. 文本与参考音色

项目提供 40 个公开参考音色的下载锁定清单和重建工具：中文 AISHELL-3 20 个、英文 VCTK 0.92 20 个，每个对应不同说话人。转换后的参考 WAV 保存在本地，Git 中包含来源、文字稿与下载程序。使用方法见 [voices/README.md](voices/README.md)：

```bash
python3 -m venv /data/yb/vens/tts-voices
/data/yb/vens/tts-voices/bin/python -m pip install -r requirements-voices.txt
/data/yb/vens/tts-voices/bin/python scripts/download_public_voices.py
/data/yb/vens/tts-voices/bin/python scripts/download_public_voices.py --verify-only
/data/yb/vens/tts-voices/bin/python run.py --config configs/public_voices_smoke.yaml --dry-run
```

准备环境只负责下载、转换和预检；真实 GPU 试合成使用推理环境：

```bash
/data/yb/vens/qwen3-tts/bin/python run.py --config configs/public_voices_smoke.yaml
```

这个独立配置只朗读两条中英文示例，默认单卡。正式大批量任务继续使用根目录 `config.yaml`，填写自己的 `input.path`。

**翻译数据：JSONL 每行一条源音频记录，自动逐句合成 `text_translated`。**

```json
{"audio":"/data/source/5kXrj4PuriE_237.51_266.46.wav","translation_lang":"zh","sentences":[{"text":"Source sentence one.","text_translated":"例如，它们在运行温度下呈气态，因此可以方便地处理并加注到推进系统中。"},{"text":"Source sentence two.","text_translated":"在单质形态下，稀有气体完全满足于自身，由一种气体组成。"}]}
```

完整示例在 `data/translations.example.jsonl`。按当前主配置，这条源记录生成两个独立文件：

```text
/data/data_process/yb/multilingual_asr/data/TTS-translations/
  5kXrj4PuriE_237.51_266.46_text1.wav
  5kXrj4PuriE_237.51_266.46_text2.wav
```

- 只朗读 `sentences[i].text_translated`，不会朗读原文 `text` 或带标签的 `text_tagged`。
- `translation_lang: zh` 使用中文参考音色池，`en` 使用英文池，也接受 `Chinese` / `English` 等现有别名。源句 `languages` 即使是 `de`，也不影响目标中文合成。当前版本只支持中文、英文目标语言；缺失或不支持的目标语言会在预检时明确报错。
- 每句分别随机选一个目标语言音色；选择由种子、源音频标识、目标语言和原始句序固定。句子内部切分、重试或更换 GPU 不会换声音。同一源音频的不同句子可以选到不同音色，也可能重复选中同一个。
- `_text1` 对应原始 `sentences[0]`，依次类推。空白或缺失的译文会报出具体位置，不会跳过后重新编号。
- 一句译文太长时，仍按已有逻辑内部拆段生成，再合并成该句的一个 `_textN.wav`。`gap_ms` 只作用于该句的内部片段。
- 源 `audio` 只用于标识和命名，不需要在 TTS 机器上存在。源时间戳用于记录对应关系，不用于强制拉伸或截短生成音频。
- 同一个输出目录内如有重复源句，或不同源记录产生同名 WAV，会在加载模型前报错，避免覆盖。若同一源音频要生成多个目标语种，分别配置不同输出目录。

输入支持 JSONL、单个 JSON 对象、JSON 对象数组，以及递归读取 JSON/JSONL 文件的目录。`input.format: auto` 时，目录内存在 JSON/JSONL 就读取这类文件，否则保持原有 TXT 目录行为。

`output.naming: auto` 对翻译记录采用 `源音频名_textN.wav`，对下方旧版文本记录仍使用哈希名；`source_sentence` 要求输入是翻译记录；`hash` 强制使用哈希名。`output.audio_subdir: ""` 直接写入输出根目录，填 `audio` 则写入其 `audio/` 子目录；未配置该字段时兼容原来的 `audio/` 布局。

**原有的平铺文本 JSONL 继续支持：**

```json
{"id":"zh_0001","text":"这里是需要生成语音的中文文本。","language":"Chinese"}
{"id":"en_0001","text":"This is the English text to synthesize.","language":"English"}
```

示例文件是 `data/input.example.jsonl`。正式输入 ID 必须唯一；长文本会自动拆段，每条记录最终仍输出一个 WAV。可增加 `"voice_id":"zh/alice"` 显式指定音色。`language` 支持 `Chinese`/`English`、`zh`/`en`；未指定时，有汉字默认中文，否则英文，混合语言任务建议显式指定。

也支持：

- CSV：至少 `text` 列，可带 `id,language,voice_id`。
- 单个 TXT：每个非空行是一条记录。
- TXT 目录：递归读取，每个 `.txt` 文件是一条记录。

平铺文本建议使用显式 ID，方便更改数据顺序后保持音色分配稳定。内部任务始终使用安全哈希 ID；最终 WAV 的命名由 `output.naming` 控制。翻译输出清单额外保留 `source_audio`、`sentence_index`、`translation_lang`，以及提供时的源时间戳、说话人信息。

音色目录示例：

```text
voices/
  zh/
    alice.wav
    alice.txt
    bob.wav
  en/
    clara.wav
    clara.txt
  common/
    shared.wav
```

支持 WAV、FLAC、MP3、OGG，推荐干净的单人短录音，通常约 3–15 秒，避免音乐、多说话人和长段静音。同名 `.txt` 应准确记录录音实际说出的内容。目录对应的音色 ID 分别是 `zh/alice`、`zh/bob`、`en/clara`、`common/shared`。

- 默认 `voices.mode: x_vector_only`：速度优先，只使用预先缓存的说话人向量；无需文字稿或额外 ASR，但完整音色克隆质量可能低于 ICL。
- `voices.mode: auto`：有对应文字稿时用 ICL 克隆；没有时用 `x_vector_only`。
- `voices.mode: icl`：所有参考音色必须有准确文字稿，缺失直接报错。
- 默认中文只从 `zh/` 与 `common/` 选，英文只从 `en/` 与 `common/` 选。其他目录名和直接放在库根目录的录音按 Common 处理。
- 随机选择由种子和原始文本 ID 决定，分段、重试、换卡、调整并发不会换声音。固定种子不代表不同 GPU/批处理配置下波形逐位完全相同。

高级音色清单：将 `voices.manifest` 指向 JSONL，行格式如下。相对音频路径以 `voices.root` 为基准；没有 root 时以 manifest 目录为基准。

```json
{"id":"alice","audio":"zh/alice.wav","text":"参考录音的准确文字。","language":"Chinese","mode":"icl"}
{"id":"bob","audio":"en/bob.wav","language":"English","mode":"x_vector_only"}
```

参考录音特征缓存为无 pickle 的 `.npz`，跨 GPU 共享文件锁和原子写入；重复使用时不再提取声纹。更换音频、转写、模型或克隆模式会使用不同缓存。

本版固定引擎的 ICL 输入协议存在嵌套 Tensor 序列化限制，因此 ICL 参考 codec 缓存用于准确估算上下文长度，推理引擎仍会对参考音频进行逐请求编码；已读取的音频在进程内复用。默认 `x_vector_only` 路径不需要这一步。追求最大吞吐先使用默认模式，确实需要参考转写上下文时再切换 ICL 并重新测速。

## 4. 检查、冒烟测试与八卡运行

先检查输入、音色映射和切分数量，不加载模型、不写结果目录：

```bash
bash run.sh --dry-run
```

针对翻译格式先用原始示例做单卡试合成；输出到项目内独立测试目录，不写正式数据目录：

```bash
source /data/yb/vens/qwen3-tts/bin/activate
python3 run.py --config configs/translations_smoke.yaml --dry-run
python3 run.py --config configs/translations_smoke.yaml
```

预检应得到 2 条译文记录、2 个生成片段，`output_examples` 显示目标文件名、语言和选中的音色。实际结果在 `outputs/translations_smoke/`，文件名即上面的两个 `_textN.wav`。测试配置中的 `model.path` 独立于主配置，使用本地模型时也应填写正确路径。

首次在真实 GPU 上先生成 8 条样本，并试听对应音频：

```bash
python scripts/benchmark.py --samples 8 --batches 2 --gpus 0
```

生成结果和日志位于 `outputs/benchmarks/<时间>/`。确认音色、发音、全文完整性后，运行整个输入：

```bash
bash run.sh
```

覆盖 GPU 和并发：

```bash
bash run.sh --gpus 0,1,2,3,4,5,6,7 --batch-size 16
```

GPU ID 是进程设置 `CUDA_VISIBLE_DEVICES` 时使用的设备编号，按服务器实际可用设备配置；每个子进程内部只看到 `cuda:0`。参考库与模型建议位于本地 SSD，输出也优先本地 SSD。多机时可按不同输入分片分别启动，每个分片使用独立输出目录；本版调度器管理一台主机上的 GPU。

## 5. 实际测速

先用代表性的中英文样本在单卡上比较并发，再测八卡扩展：

```bash
python scripts/benchmark.py --samples 128 --gpus 0 --batches 4,8,16,32
python scripts/benchmark.py --samples 1024 --gpus 0,1,2,3,4,5,6,7 --batches 8,16,32
```

每档配置使用相同文本和音色映射、独立结果目录，不会把断点跳过误当成加速。结果写入 `results.json`，每档完整日志单独保存。压测会真实生成音频，因此样本数与轮数会消耗相应 GPU 时间。建议样本数至少为“GPU 数 × 每卡并发”的数倍；特别长的原文按切分后的段数计算。

`summary.json` 的速度口径：

- `audio_seconds_per_wall_second`：本次成功新生成音频秒数 / 流水线执行秒数，包含 GPU 加载、生成和合并，反映整批完成效率；不包含此前的输入预检和模型下载。
- `generation_audio_seconds_per_second`：第一次派发至最后一次结果写盘期间的吞吐，不包含先前的启动等待；它仍可能包含其他卡的启动等待、重试与预热，**不是严格的稳定态内核基准**。
- `startup_seconds`：开始启动工作进程到第一次派发。
- 单位 `audio-s/s`：例如测得 20 才表示实际每墙钟秒完成 20 秒音频；此处没有给出本硬件的预设成绩。

默认 0.6B、16 并发是起始配置。并发增大可能受 codec 解码、长序列或显存限制；发生批次异常后会逐条重试，日志会记录，压测时也应查看是否频繁重试。仅有“最终成功”不代表该并发档位性能好。

本版采用非流式阶段传递，优先整批吞吐，Talker 保留 CUDA Graph；Base 的文本条件模式与阶段是否分块是不同设置。固定版本的 Code2Wav 沿用官方 `max_num_seqs: 1` 配置，其内部解码路径与 Talker 的请求并发不是同一参数。未经验证不要只把解码阶段的并发机械改到 16。

## 6. 输出与续跑

```text
TTS-translations/
  5kXrj4PuriE_237.51_266.46_text1.wav  # 第一条译文
  5kXrj4PuriE_237.51_266.46_text2.wav  # 第二条译文
  segments/               # 可恢复的段落 WAV
  manifest.jsonl          # 源音频、原句序、目标语言、译文、音色、输出路径、时长、状态
  state.sqlite3           # 主进程管理的持久化任务状态
  failures.json           # 失败的段落、尝试次数、错误
  summary.json            # 完成数和本次实测速率
  plan.json               # 文本切分、任务ID和音色分配
  voices.json
  config.resolved.json    # 实际配置、依赖版本、解析后的模型身份
```

停止后直接再次执行同一命令即可续跑。成功段落会验证 WAV 头、帧数、采样率和文件大小；缺失或损坏则重新生成。检查不会对全部输出音频执行全文件哈希或 ASR。`segments/` 用于恢复，请保留。

音色内容、模型、生成参数、文本或分段设置改变时，会拒绝复用同一个结果目录，防止把不同任务结果混在一起；使用新的 `output.dir`。GPU 数、batch、线程数可调整后继续。模型 Hub 快照及本地权重元数据纳入续跑身份；本地权重如果被刻意以相同尺寸、相同修改时间替换，不在元数据检查覆盖范围。

参考音色固定、重试保留同一采样种子。达到 token 上限的截断、异常终止、NaN、空波形或全静音不会计为成功；任务全部成功时退出码 0，存在失败时退出码 1。EOS 完成检查不等于逐字语义正确，重要数据仍应抽样试听或另行做 ASR 完整性检查。

## 7. 本地代码检查

CPU 测试无需 vLLM 或模型权重：

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

测试后端只在 `tests/` 内通过明确注入使用。生产配置没有假音频模式或静默切换后端。

官方源码依据：

- [Qwen3-TTS 音色克隆](https://github.com/QwenLM/Qwen3-TTS#voice-clone)
- [v0.18.0 Qwen3-TTS 离线示例](https://github.com/vllm-project/vllm-omni/blob/v0.18.0/examples/offline_inference/qwen3_tts/end2end.py)
- [v0.18.0 非异步分块配置](https://github.com/vllm-project/vllm-omni/blob/v0.18.0/vllm_omni/model_executor/stage_configs/qwen3_tts_no_async_chunk.yaml)
