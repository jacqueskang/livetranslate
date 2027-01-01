#!/usr/bin/env bash
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "请使用 sudo 运行：sudo bash deploy/install_service.sh"
  exit 1
fi

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_USER="${SUDO_USER:-jkang}"
SERVICE_SRC="$REPO_DIR/deploy/livetranslate.service"
SERVICE_DST="/etc/systemd/system/livetranslate.service"

echo "==> 1. 将用户 $TARGET_USER 加入 audio 组（确保能读取 USB 声卡/麦克风）"
usermod -aG audio "$TARGET_USER"

echo "==> 2. 安装并启用 avahi-daemon（局域网可直接访问 http://$(hostname).local:8000）"
if ! dpkg -s avahi-daemon >/dev/null 2>&1; then
  apt-get update -qq
  apt-get install -y avahi-daemon
fi
systemctl enable --now avahi-daemon

echo "==> 3. 安装并启用 systemd 开机自启服务 livetranslate.service"
sed \
  -e "s|^User=.*|User=$TARGET_USER|" \
  -e "s|^Group=.*|Group=$TARGET_USER|" \
  -e "s|^WorkingDirectory=.*|WorkingDirectory=$REPO_DIR|" \
  -e "s|^ExecStart=.*|ExecStart=$REPO_DIR/.venv/bin/livetranslate --host 0.0.0.0 --port 8000 --source auto|" \
  "$SERVICE_SRC" > "$SERVICE_DST"

systemctl daemon-reload
systemctl enable --now livetranslate.service

sleep 2
systemctl --no-pager --full status livetranslate.service | head -n 20 || true

LAN_IP="$(hostname -I | awk '{print $1}')"
echo ""
echo "✅ 配置完成！以后开机自动启动，插上 USB 声卡/麦克风即可自动开始识别翻译。"
echo "   局域网字幕地址：http://$(hostname).local:8000"
[ -n "$LAN_IP" ] && echo "   或通过 IP 访问：http://${LAN_IP}:8000"
echo "   查看实时日志：  journalctl -u livetranslate -f"
