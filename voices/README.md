# 公开参考音色库

这里保存给 Qwen3-TTS Base 使用的参考录音。中文来自 AISHELL-3，英文来自 CSTR VCTK 0.92。每个入库选项对应一位原始说话人的一条完整录音，配有同名 UTF-8 文字稿。

音频下载到本地的 `zh/` 和 `en/`，由 `.gitignore` 排除；Git 仓库保存下载锁定清单、文字稿、许可证及重建工具。克隆仓库到新服务器后，可以重新下载同一批参考录音。

当前锁定库于 2026-12-08 准备，共 40 位不同说话人，每人一条完整参考录音：

| 目录 | 来源 | 数量 | 原始性别元数据 | 参考时长 |
| --- | --- | --- | --- | --- |
| `zh/` | AISHELL-3 | 20 | 9 男、11 女 | 5.31–9.72 秒 |
| `en/` | CSTR VCTK 0.92 | 20 | 10 男、10 女 | 6.19–9.61 秒 |

全部为 24 kHz、单声道、PCM16 WAV，总计约 4 分 51 秒、13.34 MiB。英文包括英格兰和美国口音；详细说话人信息、准确时长与转写见 `public_voices.lock.json`。

## 下载或验证

建议用独立的准备环境，避免改变推理环境的 NumPy 等依赖：

```bash
python3 -m venv /data/yb/venvs/tts-voices
/data/yb/venvs/tts-voices/bin/python -m pip install -r requirements-voices.txt
/data/yb/venvs/tts-voices/bin/python scripts/download_public_voices.py
/data/yb/venvs/tts-voices/bin/python scripts/download_public_voices.py --verify-only
```

环境目录可自定义，已有对应准备环境时不必再次创建。Windows 本地准备时仍可用项目中的 `.venv-voices\Scripts\python.exe`。准备环境的固定 NumPy/SciPy 组合支持 Python 3.9–3.12；GPU 推理的依赖声明支持 Python 3.10–3.13，使用独立环境，例如 `/data/yb/venvs/qwen3-tts`。这两套依赖分别管理。如果直接把已经准备好的 `voices` 目录复制到服务器，则不需要再创建下载环境或重新下载。

下载器读取 `public_voices.lock.json`，核对原始音频哈希，转换为 24 kHz、单声道、PCM16 WAV，并核对转换后的锁定哈希。已经正确下载的文件直接跳过；现有文件不匹配时报告冲突，不覆盖用户自行更换的录音。`--verify-only` 不访问网络。

默认 4 个下载线程，可用 `--workers 8` 调整。中文从固定版本的 Hugging Face 数据镜像逐条下载；英文通过 HTTP Range 提取官方 ZIP 中的指定成员，无需下载整个语料包。若服务器不支持 Range，会明确失败，不会退化为下载整个 11.7 GB 压缩包。锁定清单使用原始文件 SHA256 校验来源，使用 PCM SHA256 校验转换结果，允许不影响音频内容的 WAV 头部差异。

`public_voices.lock.json` 是下载器的来源锁定文件，不是推理配置中的 `voices.manifest`。使用现成目录时，保留 `voices.manifest: null` 即可。

## 来源与署名

**AISHELL-3** — Beijing Shell Shell Technology Co., Ltd. 发布的中文多说话人 TTS 语料。

- 原始发布页：https://www.openslr.org/93/
- 论文：Yao Shi, Hui Bu, Xin Xu, Shaoji Zhang, Ming Li. *AISHELL-3: A Multi-Speaker Mandarin TTS Corpus.* Interspeech 2021.
- 数据发布页标注 Apache License 2.0；许可文本见 `licenses/AISHELL3-Apache-2.0.txt`。
- 下载锁定清单记录实际镜像、版本、原始文件路径和哈希；文字稿使用汉字内容，不使用拼音作为朗读转写。
- 本批实际下载镜像为 `shenyunhang/AISHELL-3`，固定 revision 为 `e1af0fa23933585f1844b3c07b71006f86589bab`，提供 `hf-mirror.com` 与 Hugging Face 原站地址。

**CSTR VCTK Corpus, version 0.92** — Junichi Yamagishi, Christophe Veaux, Kirsten MacDonald；University of Edinburgh, Centre for Speech Technology Research，2019。

- 原始发布页：https://datashare.ed.ac.uk/handle/10283/3443
- DOI：https://doi.org/10.7488/ds/2645
- 数据许可 CC BY 4.0；原始 README 与许可文本见 `licenses/VCTK-README.txt`、`licenses/VCTK-CC-BY-4.0.txt`。

修改说明：选取原始完整语句，保持转写配对，将音频统一为 24 kHz 单声道 PCM16，并重新命名供本项目使用。未训练或修改原始说话人模型，没有为达到目标时长而任意截断句子。

## 质量检查的含义

锁定清单保留来源、说话人、原始文件、文本、时长、采样率、哈希以及可量化的音频检查结果。入库检查针对非有限数值、静音、过短/过长、削波等问题。

这批文件是经过数据配对和数字检查的参考素材，不代表已逐条人工试听，也不代表已在 A800 上验证 Qwen3-TTS 的克隆效果。正式大批量合成前，仍应使用自己的文本进行少量试合成。

主配置默认 `voices.root: ./voices`、`voices.mode: x_vector_only`、`voices.match_language: true`。程序会从对应语言目录随机选择；需要完整参考转写上下文时可切换为 `icl`，参考文字稿已经配好。
