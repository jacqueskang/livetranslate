# LiveTranslate

本地实时 **法语 → 简体中文** 字幕工具，专为低功耗无独显主机（如 ThinkCentre M90n-1，i3-8145UE 2 核 4 线程、8 GB 内存）设计，无需云端 API。

## 架构与实测表现

```text
电视音频 (ALSA / 本地测试音频)
  → ffmpeg (16 kHz 单声道 PCM)
  → Silero VAD (ONNX, 1t)
  → Parakeet-TDT-0.6B-v3 INT8 (sherpa-onnx, 2t, RTF ~0.15)  ──▶ WebSocket 立刻上屏法语
  → HY-MT1.5-1.8B Q4_K_M (llama-server, 2t, 流式 + cache_prompt) ──▶ WebSocket 逐字吐出中文
```

- **总常驻内存**：约 **2.94 GB**（Parakeet + FastAPI ~985 MB，`llama-server` ~1.95 GB）
- **延迟**：5 秒语音段 ASR 约 `0.7–0.9s`，中文流式首字（TTFT）约 `0.7–1.4s`，满载并发不积压
- 详细设计与硬件选型见 [PROJECT.md](PROJECT.md)，完整实测对比报告（含 NLLB-600M vs HY-MT1.5-1.8B 逐句对比）见 [benchmarks/RESULTS.md](benchmarks/RESULTS.md)。

## 快速开始

### 1. 系统依赖（Ubuntu 24.04）

```bash
sudo apt update && sudo apt install -y ffmpeg alsa-utils
# 安装 uv（如尚未安装）
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. 安装 Python 依赖并下载模型

```bash
uv sync
uv run python scripts/download_models.py
```

将自动下载：
- `models/silero_vad.onnx`（632 KB）
- `models/parakeet-tdt-0.6b-v3-int8`（642 MB）
- `models/hy-mt1.5-1.8b-gguf/HY-MT1.5-1.8B-Q4_K_M.gguf`（1.1 GB）
- `bin/llama-cpp/`（`llama.cpp` 预编译 Linux x64 二进制，约 61 MB）

### 3. 启动服务

```bash
# 查看可用的 ALSA 录音设备与测试音频
uv run livetranslate --list-devices

# 启动服务（检测到 USB 音频设备时自动开始监听，否则空闲待命）
uv run livetranslate --port 8000

# 无硬件时用音频文件循环演示
uv run livetranslate --file models/parakeet-tdt-0.6b-v3-int8/test_wavs/fr.wav --loop
```

浏览器访问 `http://<主机IP>:8000` 即可全屏观看黑底大号双语滚动字幕；移动鼠标到页面顶部（或点击右上角）可切换输入源、调整字号、切换双语/仅中文显示与查看延迟信息。

> 接入 USB 声卡或麦克风后若 `arecord -l` 看不到设备，请确保当前用户在 `audio` 组：`sudo usermod -aG audio $USER` 后重新登录。
