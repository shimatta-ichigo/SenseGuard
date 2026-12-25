#!/usr/bin/env bash
set -euo pipefail

# Launch SenseGuard Starlette/Uvicorn web app on Raspberry Pi 4B (optional fullscreen Chromium kiosk)
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

HOST="0.0.0.0"
PORT="8000"
KIOSK=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --kiosk)
      KIOSK=1
      shift
      ;;
    --port)
      PORT="${2:?Missing value for --port}"
      shift 2
      ;;
    --host)
      HOST="${2:?Missing value for --host}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: bash scripts/run_pi.sh [--kiosk] [--port 8000] [--host 0.0.0.0]"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $1"
      exit 1
      ;;
  esac
done

if [ ! -d ".venv" ]; then
  echo "[ERROR] Virtual environment .venv not found. Run 'bash scripts/setup_pi.sh' first."
  exit 1
fi

# Clear any stale SenseGuard server (and old kiosk Chromium) so port 8000 & /dev/video0 never collide
if pgrep -f "[s]enseguard\.web" >/dev/null 2>&1 || { [ "$KIOSK" -eq 1 ] && pgrep -f "[c]hromium" >/dev/null 2>&1; }; then
  echo "[INFO] Stopping previous SenseGuard session to release port ${PORT} and webcam..."
  if [ "$KIOSK" -eq 1 ]; then
    pkill -f "[c]hromium" >/dev/null 2>&1 || true
  fi
  pkill -f "[s]enseguard\.web" >/dev/null 2>&1 || true
  sleep 1.2
fi

# shellcheck disable=SC1091
source .venv/bin/activate

PI_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
CAMS="$(ls /dev/video* 2>/dev/null | tr '\n' ' ' || true)"

echo "============================================================"
echo " SenseGuard Web Server (Raspberry Pi 4B)"
echo " Local URL    : http://localhost:${PORT}"
echo " Operator URL : http://${PI_IP:-<pi-ip>}:${PORT}"
echo " Cameras      : ${CAMS:-none detected}"
echo " Kiosk Mode   : $([ "$KIOSK" -eq 1 ] && echo 'ENABLED (Chromium 720p fullscreen)' || echo 'OFF (use --kiosk for HDMI fullscreen)')"
echo "============================================================"

if [ "$KIOSK" -eq 0 ]; then
  exec python -m senseguard.web --host "$HOST" --port "$PORT"
fi

SERVER_PID=""
BROWSER_PID=""
cleanup() {
  if [ -n "$BROWSER_PID" ] && kill -0 "$BROWSER_PID" 2>/dev/null; then
    kill "$BROWSER_PID" 2>/dev/null || true
  fi
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup INT TERM EXIT

python -m senseguard.web --host "$HOST" --port "$PORT" &
SERVER_PID="$!"

echo "[INFO] Waiting for SenseGuard server on http://127.0.0.1:${PORT}..."
READY=0
for _ in $(seq 1 60); do
  if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/api/state', timeout=1)" >/dev/null 2>&1; then
    READY=1
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[ERROR] SenseGuard server exited unexpectedly."
    exit 1
  fi
  sleep 0.5
done

if [ "$READY" -ne 1 ]; then
  echo "[ERROR] Timed out waiting for SenseGuard server on port ${PORT}."
  exit 1
fi

BROWSER_BIN="$(command -v chromium || command -v chromium-browser || true)"
if [ -z "$BROWSER_BIN" ]; then
  echo "[WARN] Chromium not found; server remains running at http://${PI_IP:-localhost}:${PORT}"
  wait "$SERVER_PID"
  exit 0
fi

# Auto-detect Wayland/X11 session so --kiosk works identically over SSH or directly in Pi Terminal
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DISPLAY="${DISPLAY:-:0}"
if [ -z "${WAYLAND_DISPLAY:-}" ] && [ -S "${XDG_RUNTIME_DIR}/wayland-0" ]; then
  export WAYLAND_DISPLAY="wayland-0"
fi

# Switch HDMI display to 1280x720 when supported (cuts Pi 4B VideoCore VI compositor pixel load by 2.25x vs 1080p)
if [ -n "${WAYLAND_DISPLAY:-}" ] && command -v wlr-randr >/dev/null 2>&1; then
  HDMI_OUT="$(wlr-randr 2>/dev/null | awk '/^HDMI-A-[0-9]+/{print $1; exit}' || true)"
  if [ -n "$HDMI_OUT" ]; then
    wlr-randr --output "$HDMI_OUT" --mode 1280x720 >/dev/null 2>&1 || true
  fi
elif command -v xrandr >/dev/null 2>&1; then
  HDMI_OUT="$(xrandr 2>/dev/null | awk '/ connected/{print $1; exit}' || true)"
  if [ -n "$HDMI_OUT" ]; then
    xrandr --output "$HDMI_OUT" --mode 1280x720 >/dev/null 2>&1 || true
  fi
fi

KIOSK_ARGS=(
  --kiosk
  --incognito
  --force-device-scale-factor=1
  --disable-smooth-scrolling
  --noerrdialogs
  --disable-infobars
  --disable-session-crashed-bubble
  --autoplay-policy=no-user-gesture-required
  --check-for-update-interval=31536000
  "http://127.0.0.1:${PORT}"
)

if [ -n "${WAYLAND_DISPLAY:-}" ]; then
  KIOSK_ARGS=(--ozone-platform-hint=auto "${KIOSK_ARGS[@]}")
fi

echo "[OK] Launching fullscreen Chromium kiosk on Station 1 monitor..."
"$BROWSER_BIN" "${KIOSK_ARGS[@]}" >/dev/null 2>&1 &
BROWSER_PID="$!"

wait "$SERVER_PID"
