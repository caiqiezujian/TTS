# 随代码提供的小型背景音库

本目录已包含 **20 条背景录音**，可以直接用于 `add_back`，无需下载完整的 MUSAN 压缩包。

- 成品大小：**18,356,424 字节，约 17.51 MiB**（仅 WAV）。
- 总时长：约 **573.61 秒**。
- 每条时长：**20～30 秒**。
- 格式：**16 kHz、单声道、PCM 16-bit WAV**。
- 混音时会按待处理音频的时长随机截取；短素材默认接续随机素材，也可配置为循环同一条。背景强度由 `add_back/config.yaml` 中的 SNR 参数控制。

## 来源和许可

录音来自 [MUSAN](https://www.openslr.org/17/) 的 `noise/free-sound` 部分，使用 [FluidInference/musan 镜像](https://huggingface.co/datasets/FluidInference/musan/tree/3edcfdf89b56dbe6a395ff29f9c29489e03d1321/noise/free-sound) 获取单个文件，固定版本为：

```text
3edcfdf89b56dbe6a395ff29f9c29489e03d1321
```

下载通过 `hf-mirror.com` 传输；每个下载文件的 SHA-256 均已与该固定版本的 Hugging Face LFS SHA-256 核对一致。完整来源 URL、传输 URL、原始下载哈希、裁剪位置和成品哈希均记录在 [manifest.json](manifest.json)。

原始 MUSAN `free-sound/LICENSE` 声明这些选中录音在 Free Sound 标记为 Public Domain。该原文保留在 [licenses/MUSAN-free-sound-LICENSE.txt](licenses/MUSAN-free-sound-LICENSE.txt)。这是本次所选录音子集的许可依据，不代表 MUSAN 所有音乐、语音和其他噪声来源都使用同一种许可。

同目录还保留了原始背景标注 [ANNOTATIONS](licenses/MUSAN-free-sound-ANNOTATIONS.txt) 和噪声部分的 [README](licenses/MUSAN-noise-README.txt)。MUSAN 作者为 David Snyder、Guoguo Chen、Daniel Povey；论文为 [MUSAN: A Music, Speech, and Noise Corpus](https://arxiv.org/abs/1510.08484)。

## 选择和处理方式

只从上游 `ANNOTATIONS` 明确列为 `Background noises` 的文件中选择。先下载 27 条长度足够的候选，共约 44 MB，再按能量稳定性和峰值相对于 RMS 的大小选取较平稳的连续片段。`noise-free-sound-0840` 与 `0671` 的波形相关系数约为 0.999999997，故只保留 `0671`，避免把近重复素材算成两条。

成品只做连续裁剪并写入 PCM16 WAV，保留原始 16 kHz 单声道样本；没有降噪、归一化、变速、滤波或重采样。逐样本读取回验确认裁剪前后的整数样本一致。评分方法和数值检查结果也保留在清单中。

上游标注没有给出逐条“雨声、咖啡馆、街道”等场景名称，因此这里保留原始文件 ID，**称为 20 条不同背景录音，不宣称它们是 20 种经过确认的场景类别**。这次选择依据源标注和数值检查，没有进行人工试听或语义场景标注；实际听感可通过试听输出调整。

## 文件清单

| 原始 ID / 成品文件名 | 原录音截取起点（秒） | 成品时长（秒） |
|---|---:|---:|
| noise-free-sound-0030.wav | 0 | 30.00 |
| noise-free-sound-0031.wav | 0 | 30.00 |
| noise-free-sound-0055.wav | 7 | 30.00 |
| noise-free-sound-0059.wav | 0 | 30.00 |
| noise-free-sound-0064.wav | 23 | 30.00 |
| noise-free-sound-0086.wav | 18 | 30.00 |
| noise-free-sound-0230.wav | 0 | 30.00 |
| noise-free-sound-0231.wav | 0 | 22.33 |
| noise-free-sound-0232.wav | 0 | 30.00 |
| noise-free-sound-0234.wav | 24 | 30.00 |
| noise-free-sound-0280.wav | 13 | 30.00 |
| noise-free-sound-0370.wav | 10 | 30.00 |
| noise-free-sound-0371.wav | 0 | 21.28 |
| noise-free-sound-0430.wav | 31 | 30.00 |
| noise-free-sound-0441.wav | 0 | 30.00 |
| noise-free-sound-0489.wav | 0 | 30.00 |
| noise-free-sound-0492.wav | 0 | 20.00 |
| noise-free-sound-0671.wav | 39 | 30.00 |
| noise-free-sound-0781.wav | 0 | 30.00 |
| noise-free-sound-0841.wav | 47 | 30.00 |
