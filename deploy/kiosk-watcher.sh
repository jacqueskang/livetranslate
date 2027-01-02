#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL="${KIOSK_URL:-http://127.0.0.1:8000}"
IDLE_SLEEP_S="${KIOSK_IDLE_SECONDS:-300}"
SUSPEND_IDLE_S="${KIOSK_SUSPEND_SECONDS:-3600}"
XINIT_PID=""
SCREEN_OFF=0
WAKE_GRACE_UNTIL=0
SUSPEND_GRACE_UNTIL=$(( $(date +%s) + SUSPEND_IDLE_S ))
SSH_SKIP_LOGGED=0

has_display() {
  grep -q '^connected$' /sys/class/drm/card*-*/status 2>/dev/null
}

wait_for_server() {
  for _ in $(seq 1 60); do
    if curl -fsS --max-time 1 "$URL/api/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.5
  done
  return 0
}

get_health_json() {
  curl -fsS --max-time 1 "$URL/api/health" 2>/dev/null || true
}

parse_idle_seconds() {
  local val
  val="$(echo "$1" | grep -oE '"idle_seconds":[0-9]+' | head -n 1 | cut -d: -f2 || true)"
  echo "${val:-0}"
}

is_sleep_requested() {
  echo "$1" | grep -q '"sleep_requested":true'
}

has_remote_session() {
  # Skip auto-suspend while someone is actively connected via SSH / remote terminal
  if who 2>/dev/null | grep -q 'pts/'; then
    return 0
  fi
  if pgrep -f 'sshd:.*@pts' >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

disable_usb_spurious_wakeup() {
  # Monitor-integrated USB hubs (e.g. G2Touch touchscreen) disconnect/reset when DP signal drops
  # during S3 entry, immediately firing an XHC wake event if USB wakeup is enabled.
  for dev in /sys/bus/usb/devices/usb* /sys/bus/usb/devices/*; do
    [ -e "$dev/power/wakeup" ] || continue
    echo disabled > "$dev/power/wakeup" 2>/dev/null || true
  done
}

sleep_display() {
  if [ "$SCREEN_OFF" -eq 0 ]; then
    echo "[kiosk-watcher] No speech for >=${IDLE_SLEEP_S}s -> turning display off (DPMS)"
    DISPLAY=:0 xset +dpms dpms force off 2>/dev/null || true
    SCREEN_OFF=1
  fi
}

wake_display() {
  if [ "$SCREEN_OFF" -eq 1 ]; then
    echo "[kiosk-watcher] Speech detected -> waking display"
    DISPLAY=:0 xset +dpms dpms force on 2>/dev/null || true
    DISPLAY=:0 xset s reset 2>/dev/null || true
    SCREEN_OFF=0
  fi
}

suspend_system() {
  local reason="${1:-idle}"
  disable_usb_spurious_wakeup
  # Clear manual sleep flag before entering S3 so it can never re-trigger on wake
  curl -fsS -X POST --max-time 2 "$URL/api/wake" >/dev/null 2>&1 || true
  echo "[kiosk-watcher] Suspending system (S3 deep, reason=${reason})..."
  systemctl suspend || true

  # Wait briefly after S3 resume for USB/ALSA devices to settle
  sleep 3
  disable_usb_spurious_wakeup
  local now_s
  now_s="$(date +%s)"
  WAKE_GRACE_UNTIL=$(( now_s + IDLE_SLEEP_S ))
  SUSPEND_GRACE_UNTIL=$(( now_s + SUSPEND_IDLE_S ))
  SCREEN_OFF=0
  SSH_SKIP_LOGGED=0

  echo "[kiosk-watcher] Resumed from suspend -> waking display and refreshing audio stream"
  DISPLAY=:0 xset +dpms dpms force on 2>/dev/null || true
  DISPLAY=:0 xset s reset 2>/dev/null || true
  curl -fsS -X POST --max-time 5 "$URL/api/wake" >/dev/null 2>&1 || true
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
  SCREEN_OFF=0
}

trap 'stop_kiosk; exit 0' TERM INT EXIT

disable_usb_spurious_wakeup
LAST_LOOP_S="$(date +%s)"
echo "[kiosk-watcher] Watching DRM connectors (display off: ${IDLE_SLEEP_S}s, S3 suspend: ${SUSPEND_IDLE_S}s)..."
while true; do
  NOW_S="$(date +%s)"
  # Detect external S3 resume (e.g. physical power button suspend) via wall-clock jump
  if [ $(( NOW_S - LAST_LOOP_S )) -gt 20 ]; then
    echo "[kiosk-watcher] Detected system resume (clock jump $(( NOW_S - LAST_LOOP_S ))s) -> clearing screen and refreshing audio"
    disable_usb_spurious_wakeup
    WAKE_GRACE_UNTIL=$(( NOW_S + IDLE_SLEEP_S ))
    SUSPEND_GRACE_UNTIL=$(( NOW_S + SUSPEND_IDLE_S ))
    SCREEN_OFF=0
    SSH_SKIP_LOGGED=0
    DISPLAY=:0 xset +dpms dpms force on 2>/dev/null || true
    DISPLAY=:0 xset s reset 2>/dev/null || true
    curl -fsS -X POST --max-time 5 "$URL/api/wake" >/dev/null 2>&1 || true
  fi
  LAST_LOOP_S="$NOW_S"

  HEALTH_JSON="$(get_health_json)"
  IDLE_NOW="$(parse_idle_seconds "$HEALTH_JSON")"

  # Immediate manual sleep triggered from touchscreen UI button
  if is_sleep_requested "$HEALTH_JSON"; then
    suspend_system "manual"
    LAST_LOOP_S="$(date +%s)"
    sleep 2
    continue
  fi

  if [ -n "$XINIT_PID" ] && kill -0 "$XINIT_PID" 2>/dev/null; then
    # Kiosk is running: handle voice-based auto DPMS sleep/wake
    if [ "$IDLE_SLEEP_S" -gt 0 ]; then
      if [ "$SCREEN_OFF" -eq 0 ] && [ "$IDLE_NOW" -ge "$IDLE_SLEEP_S" ] && [ "$NOW_S" -ge "$WAKE_GRACE_UNTIL" ]; then
        sleep_display
      elif [ "$SCREEN_OFF" -eq 1 ] && [ "$IDLE_NOW" -lt 10 ]; then
        wake_display
      elif [ "$SCREEN_OFF" -eq 1 ]; then
        # Sync flag if user manually tapped touchscreen / moved mouse to wake monitor
        if DISPLAY=:0 xset q 2>/dev/null | grep -q "Monitor is On"; then
          echo "[kiosk-watcher] Manual wake detected -> staying awake for ${IDLE_SLEEP_S}s"
          SCREEN_OFF=0
          WAKE_GRACE_UNTIL=$(( NOW_S + IDLE_SLEEP_S ))
          SUSPEND_GRACE_UNTIL=$(( NOW_S + SUSPEND_IDLE_S ))
        fi
      fi
    fi

    # Only tear down Xorg on cable unplug while monitor is awake (DPMS off can drop DP HPD)
    if [ "$SCREEN_OFF" -eq 0 ] && ! has_display; then
      echo "[kiosk-watcher] Display disconnected."
      stop_kiosk
    fi
  else
    XINIT_PID=""
    SCREEN_OFF=0
    if has_display; then
      echo "[kiosk-watcher] Display connected! Waiting for LiveTranslate server..."
      wait_for_server
      echo "[kiosk-watcher] Launching fullscreen kiosk on vt1 -> $URL"
      xinit "$REPO_DIR/deploy/kiosk-session.sh" -- :0 vt1 -nolisten tcp -nocursor &
      XINIT_PID=$!
    fi
  fi

  # Long-silence whole-machine S3 deep suspend (skipped during active SSH maintenance)
  if [ "$SUSPEND_IDLE_S" -gt 0 ] && [ "$IDLE_NOW" -ge "$SUSPEND_IDLE_S" ] && [ "$NOW_S" -ge "$SUSPEND_GRACE_UNTIL" ]; then
    if has_remote_session; then
      if [ "$SSH_SKIP_LOGGED" -eq 0 ]; then
        echo "[kiosk-watcher] Idle >=${SUSPEND_IDLE_S}s, but active SSH session detected -> deferring suspend"
        SSH_SKIP_LOGGED=1
      fi
    else
      suspend_system "idle>=${SUSPEND_IDLE_S}s"
      LAST_LOOP_S="$(date +%s)"
    fi
  else
    SSH_SKIP_LOGGED=0
  fi

  sleep 2
done
