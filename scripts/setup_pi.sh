#!/usr/bin/env bash
set -euo pipefail

# SenseGuard one-command setup for Raspberry Pi 4B/5 (aarch64) on Bookworm or Trixie.
# Auto-detects BCM2711 (Pi 4B, no ARMv8 hardware AES) and provisions a standalone Python 3.11
# environment with baseline ARMv8 mediapipe==0.10.18 (zero go/sigill-fail-fast crash).
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

echo "============================================================"
echo " SenseGuard Raspberry Pi (aarch64) Setup"
echo "============================================================"

# 1. Verify 64-bit ARM architecture & detect hardware AES capability
ARCH="$(uname -m)"
if [ "$ARCH" != "aarch64" ]; then
  echo "[ERROR] Detected architecture '$ARCH'. SenseGuard requires 64-bit Raspberry Pi OS (aarch64)."
  exit 1
fi

HAS_AES=0
if grep -qiE '(^|[[:space:]])aes([[:space:]]|$)' /proc/cpuinfo; then
  HAS_AES=1
fi

HOST_PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
HOST_PY_MINOR="$(python3 -c 'import sys; print(sys.version_info.minor)')"
echo "[OK] Architecture: $ARCH | Host Python: $HOST_PY_VER | CPU AES: $([ "$HAS_AES" -eq 1 ] && echo 'YES (Pi 5+)' || echo 'NO (Pi 4B BCM2711)')"

echo "[1/5] Installing Raspberry Pi OS native C dependencies..."
sudo apt-get update

# Handle Debian 13 Trixie 64-bit time_t package rename (libglib2.0-0t64 vs Bookworm libglib2.0-0)
GLIB_PKG="libglib2.0-0"
if apt-cache show libglib2.0-0t64 >/dev/null 2>&1; then
  GLIB_PKG="libglib2.0-0t64"
fi

sudo apt-get install -y \
  curl python3-dev python3-venv \
  portaudio19-dev alsa-utils \
  ffmpeg libsndfile1 libopenblas0 libgl1 "$GLIB_PKG"

# Chromium binary name varies across Bookworm/Trixie builds (chromium vs chromium-browser)
if ! command -v chromium >/dev/null 2>&1 && ! command -v chromium-browser >/dev/null 2>&1; then
  sudo apt-get install -y chromium || sudo apt-get install -y chromium-browser || true
fi

echo "[2/5] Creating virtual environment (.venv)..."
if [ "$HAS_AES" -eq 0 ]; then
  # Pi 4B (no ARMv8 AES) requires mediapipe==0.10.18 (cp311/cp312 baseline ARMv8 wheel).
  # On Trixie (Python 3.13+), fetch standalone Python 3.11 via uv without reflashing the OS.
  if [ "$HOST_PY_MINOR" -eq 11 ] || [ "$HOST_PY_MINOR" -eq 12 ]; then
    python3 -m venv --clear .venv
  else
    export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
    if ! command -v uv >/dev/null 2>&1; then
      echo "[INFO] Installing uv to provision standalone Python 3.11 for Pi 4B..."
      curl -LsSf https://astral.sh/uv/install.sh | sh
    fi
    uv venv --python 3.11 --clear --seed .venv
  fi
else
  python3 -m venv --clear .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
echo "[OK] Active venv Python: $(python --version)"

echo "[3/5] Installing verified ARM64 binary wheels and SenseGuard package..."
export PIP_PREFER_BINARY=1
pip install --upgrade pip wheel setuptools

if [ "$HAS_AES" -eq 0 ]; then
  # Pi 4B baseline ARMv8 stack: strictly pin numpy<2 + mediapipe==0.10.18 (zero AES SIGILL)
  CONSTRAINTS_FILE="$(mktemp)"
  cat > "$CONSTRAINTS_FILE" <<'EOF'
numpy==1.26.4
scipy==1.14.1
opencv-python==4.10.0.84
matplotlib==3.9.4
scikit-learn==1.6.1
llvmlite==0.43.0
numba==0.60.0
librosa==0.10.2.post1
onnxruntime==1.20.1
protobuf==4.25.5
EOF
  pip install --only-binary=:all: -c "$CONSTRAINTS_FILE" \
    "numpy==1.26.4" "scipy==1.14.1" "opencv-python==4.10.0.84" \
    "matplotlib==3.9.4" "scikit-learn==1.6.1" "llvmlite==0.43.0" \
    "numba==0.60.0" "onnxruntime==1.20.1" "protobuf==4.25.5"
  pip install --prefer-binary -c "$CONSTRAINTS_FILE" \
    "absl-py" "attrs>=19.1.0" "flatbuffers>=2.0" \
    "librosa==0.10.2.post1" "sounddevice>=0.4.6" "soundfile>=0.12.1" \
    "joblib>=1.3.0" "psutil>=5.9.0" "pyyaml>=6.0" "openpyxl>=3.1.0" \
    "starlette>=0.38.0" "uvicorn>=0.30.0" "websockets>=12.0" \
    "python-multipart>=0.0.9" "pytest>=8.0"
  # Install mediapipe==0.10.18 without unused genai jax/jaxlib/sentencepiece deps
  pip install --no-deps --only-binary=:all: "mediapipe==0.10.18"
  pip install --no-deps -e .
  rm -f "$CONSTRAINTS_FILE"
else
  pip install --only-binary=:all: \
    "numpy>=1.26.0" "scipy>=1.11.0" "llvmlite" "numba" \
    "onnxruntime>=1.17.0" "mediapipe>=0.10.14" "opencv-python>=4.9.0"
  pip install --prefer-binary -e ".[dev]"
fi

echo "[4/5] Verifying AI model bundles and portable JSON calibrators..."
MISSING_MODELS=0
for f in models/face_landmarker.task models/pose_landmarker_lite.task models/silero_vad.onnx; do
  if [ ! -f "$f" ]; then
    MISSING_MODELS=1
  fi
done
if [ "$MISSING_MODELS" -eq 1 ]; then
  echo "[INFO] Downloading missing model bundles..."
  python scripts/download_models.py
else
  echo "[OK]   All MediaPipe & Silero VAD model bundles already present (offline ready)."
fi

for f in models/gaze_calibrator.json models/stimming_calibrator.json models/audio_rt_calibrator.json models/balance_calibrator.json; do
  if [ ! -f "$f" ]; then
    echo "[WARN] Missing portable calibrator: $f"
  else
    echo "[OK]   Found portable calibrator: $f"
  fi
done

echo "[5/5] Verifying runtime MediaPipe/ONNX instantiation (zero SIGILL) and running pytest..."
python -c "
import cv2, mediapipe as mp, onnxruntime, librosa, sounddevice, openpyxl, starlette, uvicorn, websockets
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
opts = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path='models/face_landmarker.task'),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    output_facial_transformation_matrixes=True,
)
det = vision.FaceLandmarker.create_from_options(opts)
det.close()
print(f'[OK] Runtime & FaceLandmarker verified cleanly (mediapipe {mp.__version__}).')
"
chmod +x scripts/*.sh
pytest -q

echo ""
echo "[DONE] Raspberry Pi setup complete."
echo "       Run LAN server : bash scripts/run_pi.sh"
echo "       Run HDMI kiosk : bash scripts/run_pi.sh --kiosk"
echo "       Run benchmark  : python scripts/bench_pi.py --live-camera 0"
