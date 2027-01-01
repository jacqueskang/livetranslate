# LiveTranslate — 本地实时智能中文字幕工具

## 1. 项目目标

部署在本地主机 **ThinkCentre M90n-1**（放在电视机前）上的实时多语种智能中文字幕工具：
- 监听电视里的语音，**自动识别语种**（支持中文、法语、英语、德语、西语等 25 种欧洲语言及日/韩/粤语）
- **完全本地运行**，不依赖云端 API
- 中文语音直接大字上屏，外语实时流式翻译为**简体中文**，并在显示屏上以远距大号字幕滚动展示（附带低调语种标签）

---

## 2. 本机硬件与环境（已实测）

- **主机名**：`m90n`（SSH：`jkang@m90n`）
- **系统**：Ubuntu 24.04.4 LTS（`x86_64`，Kernel 6.8）
- **CPU**：Intel Core i3-8145UE @ 2.20GHz（**2 核 4 线程**，支持 **AVX2 / FMA / F16C**）
- **内存**：7.6 GiB（可用约 7.1 GiB）+ 4.0 GiB Swap
- **磁盘**：98 GiB（可用 **75 GiB**）
- **核显**：Intel UHD Graphics 620（无独显）
- **已装工具**：Python 3.12.3、`git`、`uv`、`ffmpeg`、`alsa-utils`、`llama.cpp (b13880)`（已升级至内核 `6.8.0-163-generic` 并清理 Ollama）
- **音频输入**：`arecord -l` 当前为空（需确认接入 USB 麦克风或 USB 声卡，并安装 `alsa-utils` 检查）
- **另有闲置设备**：Raspberry Pi 4B（可按需作为远程浏览器字幕显示端）

---

## 3. 技术选型（适配 2 核 4 线程无独显）

在纯 CPU 环境下，端到端模型对算力和中文支持仍不够友好，推荐采用 **轻量级联流式架构**，整套内存占用约 2–3 GB：

### 已定型主方案：模块化低延迟流水线（经实测验证，详见 [benchmarks/RESULTS.md](benchmarks/RESULTS.md)）
1. **VAD（语音活动检测）**：`Silero VAD`（`sherpa-onnx` 内置 ONNX，无需 PyTorch）
   - 极轻量（50s 音频仅 0.65s），阈值 ~0.35–0.4 + 200ms 句首缓冲防吞字，静音切分 0.45–0.5s，最大分段 5.5–6s。
2. **法语 ASR（语音识别）**：`sherpa-onnx` + `parakeet-tdt-0.6b-v3`（INT8 量化版，642 MB，**2 线程**）
   - 实测 RTF 仅 **0.13–0.16**（约 7 倍实时，2 线程快于 4 线程），自带规范法语标点与大小写，峰值内存 ~824 MB。
3. **法语 → 中文翻译（MT）**：**`HY-MT1.5-1.8B`（`Q4_K_M` GGUF via `llama-server`，2 线程 + 流式输出 + `cache_prompt`）**
   - 实测单句 ~1.9–2.1s（首字延迟 TTFT 0.68–0.96s），与 ASR 满载并发时仍可实时不积压（ASR 1.4s + MT 2.7s < 5s 语音段），内存 ~1.99 GB；
   - 中文口语/习语/剧集质量大幅优于 `NLLB-200-distilled-600M`（后者存在 `⁇` 乱码与漏译，已淘汰清理）。
4. **前端展示**：FastAPI + WebSocket + 黑底白字大号双语滚动字幕页（`http://m90n:8000`）
   - ASR 完成后法语立刻上屏，中文流式逐字渲染；
   - 可在 M90n 直连小屏用 Chromium `--kiosk` 全屏显示，或由 Raspberry Pi 4B / 平板 / 手机局域网全屏打开。

### 备选开箱方案（对比基线）
- **`WhisperLiveKit`**：集成 `SimulStreaming (AlignAtt)` + `faster-whisper`（INT8）+ `NLLB-600M`（CTranslate2）+ 自带 Web UI，适合快速跑通做对比。

---

## 4. 电视场景收音避坑

- **最优方案**：从电视 3.5mm 音频口 / 光纤口（配光纤转 3.5mm + USB 声卡）或 HDMI 音频分离器直接引一路干净音频进 M90n，避开客厅混响和环境噪声。
- **麦克风方案**：若只能公放收音，建议使用 USB 指向性/会议麦（距电视音响 30–50 cm），并在采集端前置轻量人声降噪（如 `RNNoise` / `DeepFilterNet`）。

---

## 5. 下一步待办

- [ ] 确认电视音频采集方式（音频线 + USB 声卡 vs USB 麦克风）及显示终端方案
- [x] 在 `m90n` 安装基础依赖（`uv`、`ffmpeg`、`alsa-utils`、`llama.cpp` 等）
- [x] 使用真实法语测试音频实测 `parakeet-tdt-0.6b-v3 (INT8)` 的转写速度与准确率（RTF 0.13–0.16）
- [x] 实测对比 `NLLB-200-distilled-600M (CTranslate2 INT8)` vs `HY-MT1.5-1.8B (GGUF Q4_K_M)` 的延迟与中文翻译质量（选定 HY-MT1.5-1.8B，已清理 NLLB）
- [x] 搭建端到端实时服务：音频采集 → VAD → ASR → MT → WebSocket 双语字幕页面

---

## 6. 快速启动与使用

```bash
# 查看可用 USB 录音设备与本地测试音频
uv run livetranslate --list-devices

# 启动服务（有 USB 音频设备时自动监听，否则空闲待命，可在网页右上角切换输入源）
uv run livetranslate --port 8000

# 无硬件时用测试法语音频循环演示
uv run livetranslate --file benchmarks/samples/fr_real_concat.wav --loop
```

浏览器打开 `http://m90n:8000`（或本机局域网 IP `:8000`）即可全屏查看黑底大号法中双语滚动字幕。若接入 USB 声卡/麦克风后 `arecord -l` 无权限，执行一次 `sudo usermod -aG audio jkang` 并重新登录即可。
