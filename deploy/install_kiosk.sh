#!/usr/bin/env bash
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "请使用 sudo 运行：sudo bash deploy/install_kiosk.sh"
  exit 1
fi

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_USER="${SUDO_USER:-jkang}"
SERVICE_DST="/etc/systemd/system/livetranslate-kiosk.service"

echo "==> 1. 安装极简图形环境、无边框浏览器 surf 与中文字体（无完整桌面）"
apt-get update -qq
apt-get install -y --no-install-recommends \
  xserver-xorg-core \
  xserver-xorg-input-libinput \
  xinit \
  openbox \
  x11-xserver-utils \
  surf \
  fonts-noto-cjk

echo "==> 2. 将用户 $TARGET_USER 加入 video / render 组"
usermod -aG video,render "$TARGET_USER"

echo "==> 3. 安装并启用自动亮屏服务 livetranslate-kiosk.service"
chmod +x "$REPO_DIR/deploy/kiosk-session.sh" "$REPO_DIR/deploy/kiosk-watcher.sh"
sed \
  -e "s|^WorkingDirectory=.*|WorkingDirectory=$REPO_DIR|" \
  -e "s|^Environment=KIOSK_USER=.*|Environment=KIOSK_USER=$TARGET_USER|" \
  -e "s|^ExecStart=.*|ExecStart=$REPO_DIR/deploy/kiosk-watcher.sh|" \
  "$REPO_DIR/deploy/livetranslate-kiosk.service" > "$SERVICE_DST"

systemctl daemon-reload
systemctl disable --now getty@tty1.service 2>/dev/null || true
systemctl enable --now livetranslate-kiosk.service

sleep 1
systemctl --no-pager --full status livetranslate-kiosk.service | head -n 16 || true

echo ""
echo "✅ 自动亮屏 Kiosk 已就绪！"
echo "   - 没接屏幕时：零额外内存占用"
echo "   - 插上 HDMI / DP 屏幕后：约 3 秒内自动全屏打开字幕页（不黑屏、隐藏光标）"
echo "   - 拔掉屏幕后：自动退出图形界面释放内存"
echo "   - 查看日志：journalctl -u livetranslate-kiosk -f"
