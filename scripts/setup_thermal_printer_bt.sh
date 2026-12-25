#!/usr/bin/env bash
set -euo pipefail

# Persist Bluetooth RFCOMM binding (/dev/rfcomm0) for SenseGuard 58 mm MPT-II thermal printer across Pi reboots
MAC="${1:-86:67:7A:A0:30:4A}"
CHANNEL="${2:-1}"
SERVICE_NAME="senseguard-rfcomm.service"
SERVICE_PATH="/etc/systemd/system/${SERVICE_NAME}"

if [ "${MAC}" = "--remove" ]; then
  sudo systemctl disable --now "${SERVICE_NAME}" 2>/dev/null || true
  sudo rm -f "${SERVICE_PATH}"
  sudo systemctl daemon-reload
  sudo /usr/bin/rfcomm release 0 2>/dev/null || true
  echo "[OK] Removed ${SERVICE_NAME} and released /dev/rfcomm0"
  exit 0
fi

RFCOMM_BIN="$(command -v rfcomm || echo /usr/bin/rfcomm)"
RFKILL_BIN="$(command -v rfkill || echo /usr/sbin/rfkill)"

if [ ! -x "${RFCOMM_BIN}" ]; then
  echo "[ERROR] rfcomm binary not found at ${RFCOMM_BIN}. Install bluez first."
  exit 1
fi

# Ensure current operator user can write to both /dev/rfcomm* (dialout) and /dev/usb/lp* (lp)
sudo usermod -aG dialout,lp "${USER}" 2>/dev/null || true

sudo tee "${SERVICE_PATH}" >/dev/null <<EOF
[Unit]
Description=SenseGuard MPT-II Bluetooth Thermal Printer RFCOMM Binding (/dev/rfcomm0)
After=bluetooth.service
Wants=bluetooth.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStartPre=-${RFKILL_BIN} unblock bluetooth
ExecStartPre=-${RFCOMM_BIN} release 0
ExecStart=${RFCOMM_BIN} bind 0 ${MAC} ${CHANNEL}
ExecStop=-${RFCOMM_BIN} release 0

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now "${SERVICE_NAME}"
ls -l /dev/rfcomm0
echo "[OK] ${SERVICE_NAME} active: /dev/rfcomm0 -> ${MAC} (ch ${CHANNEL})"
