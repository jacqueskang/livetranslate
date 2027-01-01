#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KIOSK_USER="${KIOSK_USER:-jkang}"
URL="${KIOSK_URL:-http://127.0.0.1:8000}"

# Auto-configure connected HDMI/DP monitor to native resolution;
# keep DPMS enabled with 0 timeout so kiosk-watcher controls sleep/wake cleanly.
xrandr --auto 2>/dev/null || true
xset s off s noblank +dpms 2>/dev/null || true
xset dpms 0 0 0 2>/dev/null || true
xsetroot -solid "#000000" 2>/dev/null || true
xhost +SI:localuser:"$KIOSK_USER" 2>/dev/null || true

# Run borderless fullscreen window manager + lightweight WebKit browser as KIOSK_USER
exec su -s /bin/bash "$KIOSK_USER" -c "
  export DISPLAY='${DISPLAY:-:0}'
  export HOME='/home/$KIOSK_USER'
  trap 'exit 0' TERM INT
  openbox --config-file '$REPO_DIR/deploy/openbox-rc.xml' &
  sleep 0.5
  while xset q >/dev/null 2>&1; do
    for _ in \$(seq 1 60); do
      curl -fsS --max-time 1 '$URL/api/health' >/dev/null 2>&1 && break
      sleep 0.5
    done
    surf -b '$URL' || true
    sleep 2
  done
"
