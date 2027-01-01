# LiveTranslate — 本地实时智能中文字幕

一款部署在低功耗无独显 Linux 主机（如 **ThinkCentre M90n-1**，2 核 4 线程 i3-8145UE / 8 GB 内存）上的**完全本地、实时多语种智能中文字幕**系统，专为放在电视旁远距观影设计，无需云端 API，支持开机自启、USB 音频热插拔与外接屏自动全屏亮屏。

---

## 核心特性

- **法 / 英 / 中三语智能路由**（过滤其他语种误判）：
  - **中文（普通话）**：直接识别并大字上屏（跳过翻译，延迟 < 0.8 秒）
  - **法语 / 英语**：自动识别并流式翻译为简体中文
  - 字幕行与右上角状态栏低调展示当前检测出的语种标签（`法语` / `英语` / `中文`）
- **低延迟流式大屏体验**：
  - 专为客厅远距观看设计的纯黑底、`168px` 巨幕加粗中文字幕（可在 `48px–240px` 间调节）
  - 外语先上屏、中文流式逐字吐出；强制 5.5 秒硬切防连续新闻播报卡顿
- **真正插电即用**：
  - 开机自动启动后端服务与局域网 mDNS（`http://<主机名>.local:8000`）
  - 自动优先选择 USB 声卡/麦克风并支持热插拔重连；自动提升板载麦克风 `Mic Boost` 增益与高通去底噪
  - 可选极简 **Kiosk 自动亮屏模式**：插上 HDMI/DP 屏幕约 3 秒自动全屏打开字幕页（不休眠、无边框、隐藏光标），拔掉屏幕自动退出图形界面释放内存

---

## 系统架构与实测资源

```text
电视/环境音频 (ALSA 声卡 / USB 麦克风 / 本地测试音频)
  → ffmpeg (100 Hz 高通滤波 + 实时动态压缩 AGC + 16 kHz 单声道 PCM)
  → Silero VAD (ONNX, 1 线程, 3.8–6.2s 智能换气低谷切分)
  → Whisper-tiny 语种识别 (INT8, 仅允许 fr / en / zh 避免误判)
      ├─ 中文 (zh)        → SenseVoice-Small INT8 (~450 ms)  ──▶ 直接大字上屏（跳过翻译）
      └─ 法语 / 英语      → Parakeet-TDT-0.6B-v3 INT8 (2t)   ──▶ Qwen3.5-2B (Apache 2.0) 流式译为中文
  → FastAPI + WebSocket ──▶ 本机外接屏全屏 Kiosk / 局域网手机、平板、树莓派浏览器
```

- **总常驻内存**：约 **3.6–3.8 GB**（后端 + 4 个语音模型 ~1.35 GB，`llama-server` ~2.4 GB；开外接屏 Kiosk 另占 ~285 MB）
- **磁盘空间**：模型与运行库合计约 **2.3 GB**
- **开源合规**：全栈均为 **MIT / Apache 2.0 / CC-BY-4.0** 协议，无地域限制（欧盟 / 全球个人与商用皆合规）
- 硬件调研与选型对比详见 [PROJECT.md](PROJECT.md) 与 [benchmarks/RESULTS.md](benchmarks/RESULTS.md)。

---

## 硬件与系统要求

- **操作系统**：Ubuntu 24.04 LTS（`x86_64` 架构，推荐 Ubuntu Server 即可，无需完整桌面）
- **CPU**：支持 AVX2 的 `x86_64` 处理器（实测 2 核 4 线程 Intel Core i3-8145UE 流畅运行）
- **内存**：建议 ≥ 6 GB（实测 8 GB 内存余量 > 4 GB）
- **磁盘**：建议预留 ≥ 5 GB 可用空间
- **音频输入**（二选一）：
  - **推荐**：从电视 3.5mm 音频口 / 光纤口（电视数字音频输出需设为 **PCM 立体声**，配光纤转 3.5mm + USB 声卡）/ HDMI 音频分离器直接引线接入，彻底避开客厅回声与人声干扰
  - **麦克风**：3.5mm 指向性麦或 USB 会议麦（尽量靠近电视扬声器）
- **外接显示**（可选）：
  - ThinkCentre M90n-1 请务必连接**机身背面**的 DisplayPort 或 USB-C（DP Alt Mode）接口（前面板 USB-C 仅支持数据，无视频输出）

---

## 从零开始完整安装指南

以下步骤在一台全新的 **Ubuntu 24.04 LTS (`x86_64`)** 上从头执行即可完成全部部署。

### 第 1 步：更新系统并安装基础依赖

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y git curl ffmpeg alsa-utils
```

### 第 2 步：安装 `uv`（Python 包与环境管理工具）

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
```

### 第 3 步：克隆仓库并安装 Python 依赖

```bash
git clone https://github.com/jacqueskang/livetranslate.git
cd livetranslate
uv sync
```

### 第 4 步：一键下载全部本地模型与 `llama.cpp`

```bash
uv run python scripts/download_models.py
```

脚本会自动下载以下文件（约 2.2 GB，均在 `.gitignore` 中，不占仓库体积）：

| 路径 | 大小 | 协议 | 用途 |
|---|---:|---|---|
| `models/silero_vad.onnx` | ~632 KB | MIT | 语音活动检测（VAD） |
| `models/whisper-tiny-lid/` | ~99 MB | MIT | 多语种自动识别（LID） |
| `models/parakeet-tdt-0.6b-v3-int8/` | ~642 MB | CC-BY-4.0 | 法语 / 英语语音识别（INT8） |
| `models/sense-voice-int8/` | ~230 MB | MIT | 中文语音识别（INT8） |
| `models/qwen3.5-2b-gguf/Qwen3.5-2B-Q4_K_M.gguf` | ~1.2 GB | Apache 2.0 | 实时多语种翻译模型（Q4_K_M） |
| `bin/llama-cpp/` | ~61 MB | MIT | 预编译 Linux x64 `llama-server` 推理服务 |

### 第 5 步：快速测试运行

先检查音频设备与内置样例音频：

```bash
uv run livetranslate --list-devices
```

可直接用内置音频试跑验证整条流水线（无需先接麦克风）：

```bash
uv run livetranslate --file models/parakeet-tdt-0.6b-v3-int8/test_wavs/fr.wav --loop
```

在局域网任意设备的浏览器打开 `http://<主机IP>:8000`，确认能看到实时双语大字滚动后按 `Ctrl+C` 停止。

### 第 6 步：配置开机自启与即插即用（systemd + mDNS）

```bash
sudo bash deploy/install_service.sh
```

脚本会自动完成：
1. 将当前用户加入 `audio` 组，确保能直接采集声卡 / USB 麦克风；
2. 安装并启用 `avahi-daemon`，局域网设备可直接打开 `http://<主机名>.local:8000`（如 `http://m90n.local:8000`），无需记 IP；
3. 安装并启用 `livetranslate.service` 开机自启服务（默认 `--source auto`，插上 USB 音频设备自动接管并支持断线重连）。

### 第 7 步：（可选）配置外接屏幕自动全屏亮屏（Kiosk 模式）

如果要把一台显示器直接接到主机上作为电视旁的专用字幕屏，再执行：

```bash
sudo bash deploy/install_kiosk.sh
```

该脚本只安装极简图形组件（`xserver-xorg-core`、`xinit`、`openbox`、`surf` 与 `fonts-noto-cjk` 中文字体，不装完整 GNOME 桌面），并注册 `livetranslate-kiosk.service`：
- **不接屏幕时**：不启动 Xorg 和浏览器，零额外内存占用；
- **接上 HDMI / DP 屏幕时**（开机前或热插拔均可）：约 3 秒自动等待后端就绪并无边框全屏打开 `http://127.0.0.1:8000`（自动隐藏光标）；
- **5 分钟无声自动熄屏 + 有声秒唤醒**：连续 5 分钟未检测到人声自动通过 DPMS 关闭显示器背光省电（可在 `livetranslate-kiosk.service` 中调整 `KIOSK_IDLE_SECONDS`），只要电视重新出声、有人说话或轻触屏幕即刻亮屏；
- **拔掉屏幕后**：自动关闭图形界面释放内存；如需临时切回字符控制台，外接键盘按 `Ctrl+Alt+F2`。

---

## 日常运维与调优

### 常用命令

```bash
# 查看后台字幕服务状态与实时识别/翻译日志
sudo systemctl status livetranslate
journalctl -u livetranslate -f

# 重启字幕服务（字幕页面会自动重连）
sudo systemctl restart livetranslate

# 查看外接屏 Kiosk 监听日志
journalctl -u livetranslate-kiosk -f

# 移动主机前请先软关机
sudo poweroff
```

### 网页端交互（触控屏 / 鼠标 / 局域网浏览器）

移动鼠标到屏幕顶部或点击右上角状态徽章即可展开控制栏（5 秒无操作自动隐藏）：
- 切换音频输入源（自动检测 USB / 指定声卡 / 测试音频 / 停止）
- 暂停 / 继续监听、清屏、全屏
- 切换「显示原文 / 仅中文」、开关延迟统计、`A- / A+` 实时调整字号（`48px–240px`，自动记忆）

### 麦克风灵敏度与参数微调

- 启动 ALSA 采集时，程序会自动检查 `Mic Boost`（若默认为 `0%` 会自动提升至 `2` 档 `+20 dB`、`Capture 85%`），并开启 `100 Hz` 高通滤波去除环境低频底噪。
- 如需手动微调板载/USB 麦克风增益：
  ```bash
  amixer -c 0 sget 'Mic Boost'    # 查看当前麦放（0-3 档）
  amixer -c 0 sset 'Mic Boost' 3  # 最高 +30 dB（注意环境底噪）
  amixer -c 0 sset 'Capture' 90% cap
  ```
- 如需自定义启动参数，可修改 `/etc/systemd/system/livetranslate.service` 中的 `ExecStart`（常用参数：`--vad-threshold 0.45`、`--min-silence 0.40`、`--max-speech 5.5`、`--asr-threads 2`、`--mt-threads 2`），改完执行 `sudo systemctl daemon-reload && sudo systemctl restart livetranslate`。

---

## 项目结构

```text
livetranslate/
├── PROJECT.md                    # 项目背景、硬件实测与方案演进记录
├── benchmarks/
│   ├── RESULTS.md                # Parakeet / NLLB / HY-MT1.5 完整实测对比报告
│   ├── bench_asr.py              # ASR + VAD 基准测试脚本
│   └── bench_mt.py               # 翻译质量与并发压力测试脚本
├── deploy/
│   ├── install_service.sh        # 一键安装开机自启字幕服务 + mDNS
│   ├── livetranslate.service     # systemd 字幕服务配置
│   ├── install_kiosk.sh          # 一键安装外接屏自动全屏 Kiosk 服务
│   ├── livetranslate-kiosk.service
│   ├── kiosk-watcher.sh          # HDMI/DP 热插拔监听脚本
│   ├── kiosk-session.sh          # Xorg + Openbox + surf 全屏会话脚本
│   └── openbox-rc.xml            # 无边框全屏窗口规则
├── scripts/
│   └── download_models.py        # 一键下载全部本地模型与 llama.cpp
└── src/livetranslate/
    ├── __init__.py               # CLI 入口
    ├── config.py                 # 路径、线程与 VAD 配置
    ├── audio.py                  # ALSA 采集、自动增益与文件回放
    ├── asr.py                    # Silero VAD + Whisper-tiny LID + Parakeet/SenseVoice 路由
    ├── mt.py                     # llama-server 托管与 HY-MT1.5 流式翻译客户端
    ├── pipeline.py               # 异步识别/翻译流水线与状态管理
    ├── server.py                 # FastAPI + WebSocket 服务
    └── static/index.html         # 客厅大字智能中文字幕前端
```
