# LiveTranslate — 本地智能中文字幕

本地实时 **多语种智能中文字幕** 工具，专为低功耗无独显主机（如 ThinkCentre M90n-1，i3-8145UE 2 核 4 线程、8 GB 内存）设计，无需云端 API。

## 架构与能力

```text
电视音频 (ALSA / 本地测试音频)
  → ffmpeg (16 kHz 单声道 PCM)
  → Silero VAD (ONNX, 1t)
  → Whisper-tiny 语种识别 (INT8, ~200-300 ms)
      ├─ 中文 (zh)        → SenseVoice-Small INT8 (~450 ms)  ──▶ 直接大字上屏（跳过翻译）
      ├─ 欧洲 25 语种     → Parakeet-TDT-0.6B-v3 INT8        ──▶ HY-MT1.5-1.8B 流式译为中文
      └─ 日/韩/粤语       → SenseVoice-Small INT8            ──▶ HY-MT1.5-1.8B 流式译为简体中文
```

- **总常驻内存**：约 **3.3–3.5 GB**（本机 7.6 GiB RAM 余量充足）
- **延迟**：中文直出 ~0.7s；外语 5 秒段 ASR 约 `0.7–0.9s` + 中文流式首字（TTFT）约 `0.7–1.4s`
- 详细硬件调研见 [PROJECT.md](PROJECT.md)，完整实测对比报告见 [benchmarks/RESULTS.md](benchmarks/RESULTS.md)。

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
- `models/whisper-tiny-lid/`（99 MB，多语种检测）
- `models/parakeet-tdt-0.6b-v3-int8`（642 MB，25 种欧洲语言识别）
- `models/sense-voice-int8/`（230 MB，中文 / 粤语 / 日语 / 韩语识别）
- `models/hy-mt1.5-1.8b-gguf/HY-MT1.5-1.8B-Q4_K_M.gguf`（1.1 GB，翻译）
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

### 4. 配置开机自启与即插即用（systemd + mDNS）

```bash
sudo bash deploy/install_service.sh
```

脚本会自动完成：
1. 将当前用户加入 `audio` 组，确保能直接采集 USB 声卡/麦克风；
2. 安装并启用 `avahi-daemon`，局域网设备可直接打开 `http://m90n.local:8000`（无需记 IP）；
3. 安装并启动 `livetranslate.service` 开机自启服务（默认 `--source auto`，支持 USB 音频热插拔自动开始监听与断线重连）。

常用运维命令：
```bash
sudo systemctl status livetranslate   # 查看运行状态
journalctl -u livetranslate -f        # 查看实时识别与翻译日志
sudo systemctl restart livetranslate  # 重启服务
```

### 5. （可选）外接屏幕自动全屏亮屏（Kiosk 模式）

如果直接把 HDMI / DP 显示器接到 M90n，可再执行一次：

```bash
sudo bash deploy/install_kiosk.sh
```

- **无屏幕时**：不启动 Xorg 和浏览器，零额外内存占用；
- **插上屏幕后**（开机前或热插拔均可）：约 3 秒自动全屏打开 `http://127.0.0.1:8000`（无边框、禁用黑屏休眠、自动隐藏光标、安装 `Noto Sans CJK` 中文字体）；
- **拔掉屏幕后**：自动关闭图形界面释放内存。
