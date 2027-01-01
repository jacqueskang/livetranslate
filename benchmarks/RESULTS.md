# LiveTranslate 基准测试报告（ThinkCentre M90n-1）

- **测试日期**：2027-01-01
- **测试硬件**：ThinkCentre M90n-1（Intel Core i3-8145UE，2 核 4 线程，AVX2 / FMA / F16C，7.6 GiB RAM，无独显）
- **操作系统**：Ubuntu 24.04.4 LTS（Kernel `6.8.0-163-generic`），Python 3.12.3
- **测试脚本**：
  - ASR：[bench_asr.py](bench_asr.py)
  - MT 与并发：[bench_mt.py](bench_mt.py)

---

## 1. 测试方法

### 1.1 ASR（法语语音识别）
- **模型**：`csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8`（642 MB，`sherpa-onnx 2.0.4` CPU 后端）
- **VAD**：`silero_vad.onnx`（632 KB，`sherpa-onnx` 内置 Silero VAD 接口，无需 PyTorch）
- **测试音频**：
  - 官方测试样例 `test_wavs/fr.wav`（4.97s，22.05 kHz）
  - HuggingFace `facebook/multilingual_librispeech` (`french/test`) 3 条真实法语朗读音频（16.49s / 19.30s / 12.66s，重采样至 16 kHz 单声道）
  - 将上述 3 条音频以 0.8s 静音间隔拼接成的 50.05s 连续音频，用于模拟真实流式 VAD 切分 + ASR 识别
- **测试维度**：对比 `num_threads=2` 与 `num_threads=4` 的加载时间、内存占用（Peak RSS）、单段推理延迟、实时率（RTF）与转写准确率。

### 1.2 MT（法语 → 简体中文翻译）
- **对比候选**：
  - **方案 A**：`JustFrederik/nllb-200-distilled-600M-ct2-int8`（618 MB，`ctranslate2 4.9.5` INT8，源 `fra_Latn` → 目标 `zho_Hans`，测试 `threads=2/4`、`beam_size=1/2`）
  - **方案 B**：`tencent/HY-MT1.5-1.8B-GGUF`（`HY-MT1.5-1.8B-Q4_K_M.gguf`，1.1 GB，`llama.cpp b13880` `llama-server` 常驻服务，测试 `threads=2/4` 以及 `stream=True` + `cache_prompt=True` 首字延迟 TTFT）
- **测试集**：10 句覆盖电视真实场景的法语文本（口语情绪、习语俚语、晚间新闻播报、新闻长难句、日常对话、悬疑剧集、快节奏对白、财经新闻）。
- **并发压测**：模拟电视连续对白负载，同时开启 `Parakeet v3 (2 threads)` 循环识别 5.0s 音频与 `MT (2 threads)` 连续翻译，验证 2 核 4 线程下是否会产生队列积压。

---

## 2. 实测结果

### 2.1 ASR：`Parakeet-TDT-0.6B-v3 (INT8)` + `Silero VAD`

| 配置 | 加载时间 | 峰值 RSS | `fr.wav` (4.97s) | `fr_real_1` (16.49s) | `fr_real_2` (19.30s) | `fr_real_3` (12.66s) |
|---|---:|---:|---:|---:|---:|---:|
| **2 线程（推荐）** | 3.57 s | 824 MB | **785 ms** (RTF 0.158) | **2496 ms** (RTF 0.151) | **2977 ms** (RTF 0.154) | **1858 ms** (RTF 0.147) |
| 4 线程 | 3.42 s | — | 1052 ms (RTF 0.212) | 2738 ms (RTF 0.166) | 3129 ms (RTF 0.162) | 1960 ms (RTF 0.155) |

- **50.05s 连续音频流式模拟（Silero VAD + Parakeet v3 2 线程）**：
  - 自动切分为 **8 个自然语音段**（1.25s – 6.52s）
  - VAD 总耗时：**649 ms**（仅占 1.3% 实时时长）
  - ASR 总耗时：**6.08 s**（每段推理 `230–1006 ms`）
  - 整体 **RTF = 0.134**（约 7.5 倍实时）
- **转写质量**：真实法语朗读几乎零错词，自动输出规范法语标点与大小写。
- **发现与调优点**：
  - 在 2 核 4 线程 CPU 上，**2 线程比 4 线程更快**（避免超线程争抢）。
  - Silero VAD 默认阈值 `0.5` 偶发切掉句首极短音节（如 `"Non,"`），正式流水线需降低阈值（约 `0.35–0.4`）并增加 ~200 ms 句首环形缓冲。

### 2.2 MT：`NLLB-200-distilled-600M` vs `HY-MT1.5-1.8B`

| 模型与配置 | 加载时间 | 内存 (RSS) | 平均延迟 | 中位数 | 最大延迟 | 生成速度 / TTFT |
|---|---:|---:|---:|---:|---:|---|
| NLLB-600M INT8 (`2t, beam=1`) | 0.76 s | ~700 MB | **685 ms** | 664 ms | 939 ms | — |
| NLLB-600M INT8 (`4t, beam=1`) | 0.61 s | ~700 MB | 770 ms | 772 ms | 1030 ms | — |
| NLLB-600M INT8 (`2t, beam=2`) | 0.57 s | ~700 MB | 815 ms | 845 ms | 985 ms | — |
| NLLB-600M INT8 (`4t, beam=2`) | 0.53 s | ~700 MB | 1052 ms | 1090 ms | 1280 ms | — |
| **HY-MT1.5-1.8B Q4_K_M (`2t`)** | 2.28 s | 1986 MB | **2123 ms** | 2026 ms | 2729 ms | `11.5 tok/s`；开流式+前缀缓存 **TTFT 683–956 ms** |
| **HY-MT1.5-1.8B Q4_K_M (`4t`)** | 2.25 s | 1987 MB | **1908 ms** | 1807 ms | 2479 ms | `13.5 tok/s` |

### 2.3 并发压力测试（ASR 2t + MT 2t 100% 持续并行）

| 并发组合 | 5.0s 音频 ASR 均值 (RTF) | MT 单句均值 / 最大值 | 实时性判断 |
|---|---|---|---|
| ASR (2t) + NLLB-600M (2t) | 1481 ms (RTF 0.298) | 914 ms | 可实时 |
| **ASR (2t) + HY-MT1.5-1.8B (2t)** | **1396 ms (RTF 0.281)** | **2718 ms / 3519 ms** | **完全可实时（< 5.0s，不积压）** |

### 2.4 翻译质量典型样例对比

| 场景 | 法语原文 | NLLB-600M (CT2 INT8) | HY-MT1.5-1.8B (Q4_K_M) |
|---|---|---|---|
| 口语情绪 | `C'est pas vrai ! Tu te fous de moi ou quoi ?` | `你在 ⁇ 我吗?`（乱码+漏前半句） | `不可能吧！你是想逗我玩还是怎么的？` |
| 口语习语 | `Franchement, j'en ai ras-le-bol de cette histoire, on laisse tomber.` | `坦率地说,我已经 ⁇ 了这个故事,我们放弃了.` | `说实话，我受够了这件事了，还是放弃吧。` |
| 日常口语 | `Attends deux secondes, je crois que j'ai oublié mes clés dans la bagnole.` | `待一秒,我认为我把钥匙放在车里.` | `等一下，我觉得我把钥匙忘在车里了。` |
| 寒暄习语 | `Ça fait un bail qu'on ne s'est pas vus, qu'est-ce que tu deviens ?` | `我们从来没见过,你变成了什么?`（反义误译） | `我们已经很久没有见面了，你最近怎么样？` |
| 悬疑剧集 | `Inspecteur, les analyses ADN viennent de tomber : ce n'est pas lui le coupable.` | `检查员,DNA检查刚刚下降.`（直译+丢后半句） | `检查员，DNA分析结果已经出来了：他并不是罪犯。` |
| 财经新闻 | `En dépit des tensions économiques mondiales, la Banque centrale européenne a choisi de maintenir ses taux directeurs inchangés.` | `尽管全球经济紧张,欧洲央行选择保持其率利率不变.` | `尽管全球经济局势紧张，欧洲央行仍然决定维持其利率不变。` |

---

## 3. 最终结论与定型方案（含 2027 年初合规升级）

1. **淘汰 `NLLB-200-distilled-600M`**：虽然快（~0.7s），但在电视口语、习语和复合句上频繁出现 `⁇` 未知词、丢半句和严重误译，实际观影体验不可接受；已删除对应模型文件与依赖。
2. **欧盟许可证合规升级：`HY-MT1.5-1.8B` → `Qwen3.5-2B (Q4_K_M, Apache 2.0)`**（详见 [bench_qwen35_vs_hymt.py](bench_qwen35_vs_hymt.py)）：
   - `HY-MT1.5` 官方协议将欧盟、英国和韩国排除在授权地域之外；
   - 同台实测 12 句法语电视 + 英语电影对白（2 线程流式 + `cache_prompt` + 关闭思考）：
     - `HY-MT1.5-1.8B`：RSS `2067 MB`，TTFT `928 ms`，单句均值 `2216 ms`（最大 `3211 ms`）
     - `Qwen3.5-2B`（**Apache 2.0**）：RSS `2422 MB`，TTFT `1710 ms`，单句均值 `3103 ms`（最大 `3650 ms`）
   - `Qwen3.5-2B` 速度仍在实时语速（4–6s/句）内，在英语电影和法语新闻上的译文甚至更简洁准确不脑补，且全栈实现 **MIT / Apache 2.0 / CC-BY-4.0 全球无限制开源合规**；已切换为默认翻译模型并清理 `HY-MT1.5`。
3. **正式定型流水线**：
   - **VAD**：`Silero VAD`（`sherpa-onnx` 内置 ONNX，1 线程 + 3.8–6.2s 智能换气低谷切分）
   - **LID**：`Whisper-tiny`（INT8，仅限定 `fr` / `en` / `zh` 避免底噪误判）
   - **ASR**：法/英语走 `parakeet-tdt-0.6b-v3 (INT8)`（**2 线程**）；中文走 `SenseVoice-Small (INT8)`（**2 线程**，直接大字上屏跳过翻译）
   - **MT**：`Qwen3.5-2B (GGUF Q4_K_M, Apache 2.0)`（`llama-server` 常驻，**2 线程**，关闭思考 + `stream=True` + `cache_prompt=True`）
4. **资源预算**：整套常驻内存约 **3.6–3.8 GB**（本机 7.6 GiB RAM，余量充足）。
