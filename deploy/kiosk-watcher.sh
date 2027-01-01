#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL="${KIOSK_URL:-http://127.0.0.1:8000}"
XINIT_PID=""

has_display() {
  grep -q '^connected$' /sys/class/drm/card*-*/status 2>/dev/null
}

wait_for_server() {
  for _ in $(seq 1 60); do
    if curl -fsS --max-time 1 "$URL/api/status" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.5
  done
  return 0
}

stop_kiosk() {
  if [ -n "$XINIT_PID" ] && kill -0 "$XINIT_PID" 2>/dev/null; then
    echo "[kiosk-watcher] Stopping kiosk (pid=$XINIT_PID)"
    kill -TERM "$XINIT_PID" 2>/dev/null || true
    for _ in $(seq 1 10); do
      kill -0 "$XINIT_PID" 2>/dev/null || break
      sleep 0.3
    done
    kill -KILL "$XINIT_PID" 2>/dev/null || true
    wait "$XINIT_PID" 2>/dev/null || true
  fi
  XINIT_PID=""
}

trap 'stop_kiosk; exit 0' TERM INT EXIT

echo "[kiosk-watcher] Watching DRM connectors for HDMI/DP display..."
while true; do
  if has_display; then
    if [ -z "$XINIT_PID" ] || ! kill -0 "$XINIT_PID" 2>/dev/null; then
      echo "[kiosk-watcher] Display connected! Waiting for LiveTranslate server..."
      wait_for_server
      echo "[kiosk-watcher] Launching fullscreen kiosk on vt1 -> $URL"
      xinit "$REPO_DIR/deploy/kiosk-session.sh" -- :0 vt1 -nolisten tcp -nocursor &
      XINIT_PID=$!
    fi
  else
    if [ -n "$XINIT_PID" ]; then
      echo "[kiosk-watcher] Display disconnected."
      stop_kiosk
    fi
  fi
  sleep 3
done
