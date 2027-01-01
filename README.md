# LiveTranslate（胡匪智能中文字幕）— 本地离线实时智能中文字幕

一款部署在低功耗无独显 Linux 主机（如 **ThinkCentre M90n-1 Nano IoT**，无风扇 2 核 4 线程 i3-8145UE / 8 GB 内存）上的**100% 本地离线、实时多语种智能中文字幕**系统，专为放在客厅电视旁给父母观影看新闻、以及日常法/英/中交流设计。全栈采用 **MIT / Apache 2.0 / CC-BY-4.0** 开源合规模型，无需云端 API，支持开机即用、自动熄屏与夜间深度待机。

---

## 核心特性

- **法 / 英 / 中三语智能路由**（严格限定三语避免环境噪误判）：
  - **中文（普通话）**：直接识别并大字上屏（跳过翻译，带实时预览，延迟 < 0.8 秒）
  - **法语 / 英语**：自动识别并流式意译为简洁自然的简体中文字幕
  - 右上角低调显示当前语种状态胶囊，字幕行仅在真正发生语种切换时提示，界面清爽不重复
- **极速本地推理（针对 2 核纯 CPU 深度压榨）**：
  - **投机解码（Speculative Decoding）**：`Qwen3.5-2B` 主模型 + 同家族 `Qwen3.5-0.8B` 草稿模型（`--spec-draft-n-max 6`），零降质显著降低首字和整句耗时
  - **System Prompt 前缀缓存 + Flash Attention**：固定 `system` 指令配合 `--cache-ram 64 --no-cache-idle-slots -fa on`，前缀缓存 100% 命中且彻底杜绝内存膨胀与 Swap
  - **零 CPU 开销智能断句与去重**：`TEN-VAD`（16 ms 帧）+ 呼吸谷切分 + `SentenceAssembler`（重叠词去重、未完长句拼接、小写开头回溯剥除假句号、队列短句合并与杂音过滤）
  - **实测性能（i3-8145UE @ 2.7 GHz）**：普通法/英访谈 ASR 均值 **~0.95 秒**、首字 **~1.7 秒**、整句 **~3.1 秒**；即使在 220 词/分的快语速新闻（如 HugoDécrypte）下首字低至 **0.92–1.67 秒**、零略过
- **客厅远距时间轴大屏 UI**：
  - 纯黑底、默认 `120px` 加粗大字（支持 `48px–240px` 实时调节，配置持久化到服务端并多屏同步）
  - **时间轴同步滚动**：字幕纵向位置直接对应真实说话延迟（屏幕正中央对齐当前平均延迟时刻，正在翻译的句子自动稳住居中不漂出屏幕），旧字幕随时间平滑渐暗（`100% → 25%`）并移出销毁
  - 极低渲染开销：移除软件模糊阴影与高频动画，大屏浏览器 + Xorg 占用仅 ~10% CPU
- **真正家电化插电即用**：
  - 开机自启后端与 mDNS（`http://<主机名>.local:8000`），完全离线运行无需配网
  - 自动优先选择 USB 声卡/麦克风并支持热插拔；自动拉升板载 `Mic Boost` 增益与人声带通 AGC
  - **两级自动省电 + 一键休眠**：无声 **5 分钟**自动关屏（DPMS，有声或触屏秒亮）；连续无声 **1 小时**自动 S3 深度待机（功耗 ~1–2W，检测到 SSH 远程维护时自动推迟）；大屏工具栏提供防误触 **「休眠」** 按钮，支持轻触屏幕或按主机电源键 2 秒秒醒并自动重连麦克风

---

## 系统架构与实测资源

```text
电视/环境音频 (ALSA 声卡 / USB 麦克风)
  → ffmpeg (140 Hz–7.5 kHz 人声带通 + 动态压缩 AGC + 限幅 → 16 kHz 单声道 PCM)
  → TEN-VAD (ONNX 16 ms 帧 / Silero 兜底, 5.2–7.2s 呼吸谷切分 + 0.35s 重叠尾)
  → Whisper-tiny 语种识别 (INT8, 仅允许 fr / en / zh)
      ├─ 中文 (zh)   → SenseVoice-Small INT8 (~450 ms)        ──▶ 直接大字上屏（跳过翻译）
      └─ 法语 / 英语 → Parakeet-TDT-0.6B-v3 INT8 (2t, ~0.95s)
                        → SentenceAssembler (重叠去重 / 完整句拼接 / 假句号回溯修复)
                        → 最新优先队列 + 短句自动合并 (<= 210 字符)
                        → Qwen3.5-2B Q4_K_M + Qwen3.5-0.8B 投机解码 (2t, -fa on, 前缀缓存)
  → FastAPI + WebSocket ──▶ 外接屏全屏 Kiosk / 局域网手机平板浏览器
```

- **总常驻内存**：约 **4.0–4.2 GB**（8 GB 内存余量 > 3.4 GB，**Swap = 0 B**）
- **磁盘空间**：全部模型与推理引擎合计约 **2.9 GB**（程序不写独立日志文件，无磁盘增长）
- **开源合规**：全栈 **MIT / Apache 2.0 / CC-BY-4.0**，无地域限制（欧盟 / 全球个人与商用皆合规）
- 硬件调研与模型对比详见 [PROJECT.md](PROJECT.md) 与 [benchmarks/RESULTS.md](benchmarks/RESULTS.md)。

---

## 硬件与系统要求

- **操作系统**：Ubuntu 24.04 LTS（`x86_64` 架构，推荐 Ubuntu Server，无需完整桌面）
- **CPU**：支持 AVX2 的 `x86_64` 处理器（实测 2 核 4 线程 Intel Core i3-8145UE 流畅运行）
- **内存**：建议 ≥ 8 GB
- **磁盘**：建议预留 ≥ 6 GB 可用空间
- **音频输入**（二选一）：
  - **推荐**：从电视 3.5mm 音频口 / 光纤转模拟 + USB 声卡直接引线接入，彻底避开客厅回声与背景配乐干扰
  - **麦克风**：3.5mm 指向性麦或 USB 会议全向麦（尽量靠近电视扬声器）
- **外接显示**（可选）：
  - ThinkCentre M90n-1 请连接**机身背面**的 DisplayPort 或 USB-C（DP Alt Mode）接口（前面板 USB-C 仅支持数据，无视频输出）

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

脚本会自动下载以下文件（约 2.9 GB，均在 `.gitignore` 中，不占仓库体积）：

| 路径 | 大小 | 协议 | 用途 |
|---|---:|---|---|
| `models/ten-vad.onnx` | ~328 KB | Apache 2.0 | 16 ms 高精度语音活动检测（主 VAD） |
| `models/silero_vad.onnx` | ~632 KB | MIT | 语音活动检测（兜底 VAD） |
| `models/whisper-tiny-lid/` | ~99 MB | MIT | 法/英/中自动语种识别（LID） |
| `models/parakeet-tdt-0.6b-v3-int8/` | ~642 MB | CC-BY-4.0 | 法语 / 英语语音识别（INT8） |
| `models/sense-voice-int8/` | ~230 MB | MIT | 中文语音识别（INT8） |
| `models/qwen3.5-2b-gguf/Qwen3.5-2B-Q4_K_M.gguf` | ~1.28 GB | Apache 2.0 | 主翻译模型（Q4_K_M） |
| `models/qwen3.5-0.8b-gguf/Qwen3.5-0.8B-Q4_K_M.gguf` | ~533 MB | Apache 2.0 | 投机解码草稿模型（零降质提速） |
| `bin/llama-cpp/` | ~61 MB | MIT | 预编译 Linux x64 `llama-server` 推理服务 |

### 第 5 步：快速测试运行

先检查音频设备：

```bash
uv run livetranslate --list-devices
```

可用内置样例音频验证整条流水线（无需先接麦克风）：

```bash
uv run livetranslate --file models/parakeet-tdt-0.6b-v3-int8/test_wavs/fr.wav --loop
```

在局域网任意设备的浏览器打开 `http://<主机IP>:8000`，确认能看到实时大字字幕后按 `Ctrl+C` 停止。

### 第 6 步：配置开机自启与即插即用（systemd + mDNS）

```bash
sudo bash deploy/install_service.sh
```

脚本会自动将当前用户加入 `audio` 组、启用 `avahi-daemon`（局域网访问 `http://<主机名>.local:8000`），并安装启用 `livetranslate.service`（默认 `--source auto` 热插拔自动接管）。

### 第 7 步：（可选）配置外接屏幕自动全屏、自动熄屏与深度待机（Kiosk 模式）

如果要接一台专用字幕屏（支持触摸屏）：

```bash
sudo bash deploy/install_kiosk.sh
```

只安装极简图形组件（`xserver-xorg-core`、`xinit`、`openbox`、`surf`、`fonts-noto-cjk`），并注册 `livetranslate-kiosk.service`：
- **不接屏幕时**：不启动 Xorg 和浏览器，零额外内存占用；
- **接上 HDMI / DP 屏幕时**：约 3 秒自动等待后端就绪并无边框全屏打开 `http://127.0.0.1:8000`（隐藏光标）；
- **5 分钟静音自动熄屏（`KIOSK_IDLE_SECONDS=300`）**：有声或轻触屏幕立刻亮屏；
- **1 小时静音自动 S3 深度待机（`KIOSK_SUSPEND_SECONDS=3600`）**：自动开启 USB 触屏唤醒开关，第二天轻点屏幕或按电源键 2 秒秒醒并自动调用 `/api/wake` 重连麦克风（检测到 SSH 远程登录时自动推迟待机）；
- 拔掉屏幕后自动退出图形界面释放内存；如需临时切回控制台，外接键盘按 `Ctrl+Alt+F2`。

### 第 8 步：（推荐）24/7 家电化加固（电源键待机 + 日志上限 + 温和睿频控温）

1. **主机电源键改为「短按 = S3 待机，长按 = 关机」**：
   ```bash
   sudo mkdir -p /etc/systemd/logind.conf.d
   printf '[Login]\nHandlePowerKey=suspend\nHandlePowerKeyLongPress=poweroff\n' | sudo tee /etc/systemd/logind.conf.d/99-livetranslate-power.conf
   sudo systemctl reload systemd-logind
   ```
2. **限制 `systemd-journald` 日志体积（防长期挂机占磁盘）**：
   ```bash
   sudo mkdir -p /etc/systemd/journald.conf.d
   printf '[Journal]\nSystemMaxUse=150M\nMaxRetentionSec=7day\n' | sudo tee /etc/systemd/journald.conf.d/99-livetranslate.conf
   sudo systemctl restart systemd-journald
   ```
3. **无风扇 M90n-1 温和睿频控温（可选）**：
   - 如 BIOS 中默认关闭了 `Intel Turbo Mode`，重启运行 `sudo systemctl reboot --firmware-setup`，在 `Advanced → CPU Setup` 开启 `Intel(R) Turbo Mode`；
   - 进入系统后将睿频上限温和锁定在 `68%`（约 `2.7 GHz`，避免冲高触发锯齿降频，将无风扇 CPU 稳控在 ~65–81°C）：
   ```bash
   echo 'w /sys/devices/system/cpu/intel_pstate/max_perf_pct - - - - 68' | sudo tee /etc/tmpfiles.d/99-livetranslate-turbo.conf
   echo 68 | sudo tee /sys/devices/system/cpu/intel_pstate/max_perf_pct
   ```

---

## 日常运维与交互

### 常用命令

```bash
# 查看后台字幕服务状态与实时识别/翻译日志
sudo systemctl status livetranslate
journalctl -u livetranslate -f

# 重启服务（大屏页面会自动重连）
sudo systemctl restart livetranslate livetranslate-kiosk

# 查看外接屏 Kiosk 与休眠日志
journalctl -u livetranslate-kiosk -f

# 移动主机前软关机
sudo poweroff
```

### 网页端交互（触控屏 / 鼠标 / 局域网浏览器）

点击右上角状态胶囊或将鼠标移至顶部即可展开控制栏（5 秒无操作自动隐藏）：
- 切换音频输入源（自动检测 USB / 指定声卡 / 停止）、暂停 / 继续、清屏、全屏
- **休眠**（双击防误触确认，立即 S3 深度待机，轻点触屏或按电源键 2 秒唤醒）
- 切换「显示原文 / 仅中文」、「连续滚动 / 静态滚动」、开关延迟统计、`A- / A+` 实时调整字号（`48px–240px`，服务端持久化并同步到所有屏幕）

### 麦克风灵敏度与参数微调

- 启动 ALSA 采集时，程序会自动检查 `Mic Boost`（若默认为 `0%` 会自动提升至 `2` 档 `+20 dB`、`Capture 85%`），并开启 `140 Hz–7.5 kHz` 人声带通滤波与动态压缩 AGC。
- 如需手动微调板载/USB 麦克风增益：
  ```bash
  amixer -c 0 sget 'Mic Boost'    # 查看当前麦放（0-3 档）
  amixer -c 0 sset 'Mic Boost' 3  # 最高 +30 dB（注意环境底噪）
  amixer -c 0 sset 'Capture' 90% cap
  ```
- 如需覆盖默认参数，可修改 `/etc/systemd/system/livetranslate.service` 中的 `ExecStart`（如 `--vad-threshold`、`--min-silence`、`--max-speech`、`--asr-threads`、`--mt-threads`），改完执行 `sudo systemctl daemon-reload && sudo systemctl restart livetranslate`。

---

## 项目结构

```text
livetranslate/
├── PROJECT.md                    # 项目背景、硬件实测与方案演进记录
├── benchmarks/
│   ├── RESULTS.md                # Parakeet / NLLB / HY-MT1.5 / Qwen3.5 基准对比报告
│   ├── bench_asr.py              # ASR + VAD 基准测试脚本
│   └── bench_mt.py               # 翻译质量与并发压力测试脚本
├── deploy/
│   ├── install_service.sh        # 一键安装开机自启字幕服务 + mDNS
│   ├── livetranslate.service     # systemd 字幕服务配置
│   ├── install_kiosk.sh          # 一键安装外接屏自动全屏 Kiosk 服务
│   ├── livetranslate-kiosk.service
│   ├── kiosk-watcher.sh          # HDMI/DP 热插拔、自动熄屏与 S3 待机/唤醒守卫
│   ├── kiosk-session.sh          # Xorg + Openbox + surf 全屏会话脚本
│   └── openbox-rc.xml            # 无边框全屏窗口规则
├── scripts/
│   └── download_models.py        # 一键下载全部本地模型与 llama.cpp
└── src/livetranslate/
    ├── __init__.py               # CLI 入口（默认值与 config.py 单一来源同步）
    ├── config.py                 # 模型路径、线程、VAD 与队列参数配置
    ├── audio.py                  # ALSA 采集、自动增益、人声带通 AGC 与文件回放
    ├── asr.py                    # TEN-VAD + Whisper-tiny LID + Parakeet/SenseVoice 路由
    ├── segmenter.py              # 零 CPU 重叠去重、完整句拼接与队列尾假句号回溯修复
    ├── mt.py                     # llama-server 托管（Qwen3.5-2B + 0.8B 投机解码 + 前缀缓存）
    ├── pipeline.py               # 异步识别/翻译流水线、短句队列合并与状态/休眠管理
    ├── server.py                 # FastAPI + WebSocket 服务（含 /api/prefs /api/sleep /api/wake）
    └── static/index.html         # 客厅时间轴大字智能中文字幕前端
```
