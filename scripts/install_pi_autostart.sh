#!/usr/bin/env bash
set -euo pipefail

# Register or remove desktop autostart so Raspberry Pi 4B boots straight into SenseGuard fullscreen kiosk
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AUTOSTART_DIR="${HOME}/.config/autostart"
DESKTOP_FILE="${AUTOSTART_DIR}/senseguard.desktop"

if [ "${1:-}" = "--remove" ]; then
  rm -f "$DESKTOP_FILE"
  echo "[OK] Removed SenseGuard desktop autostart: $DESKTOP_FILE"
  exit 0
fi

chmod +x "${REPO_DIR}/scripts/"*.sh
mkdir -p "$AUTOSTART_DIR"

cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=SenseGuard Screening Kiosk
Comment=Launch SenseGuard web server and fullscreen Station 1 kiosk
Exec=/usr/bin/env bash "${REPO_DIR}/scripts/run_pi.sh" --kiosk
Terminal=false
X-GNOME-Autostart-enabled=true
EOF

echo "[OK] Installed SenseGuard kiosk autostart: $DESKTOP_FILE"
echo "     Reboot to test, or run 'bash scripts/install_pi_autostart.sh --remove' to disable."
