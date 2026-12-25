"""Download official MediaPipe Task bundles required by SenseGuard."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from senseguard.config import load_config


def download_file(url: str, destination: Path, force: bool = False) -> Path:
    """Download a model bundle from url to destination unless already present."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        print(f"[SKIP] Already exists: {destination} ({destination.stat().st_size} bytes)")
        return destination

    print(f"[DOWN] {url} -> {destination}")
    urllib.request.urlretrieve(url, destination)
    print(f"[OK]   Downloaded {destination.stat().st_size} bytes")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MediaPipe .task model files.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    cfg = load_config()
    download_file(cfg.models.face_landmarker_url, cfg.models.face_landmarker_path, force=args.force)
    download_file(cfg.models.pose_landmarker_url, cfg.models.pose_landmarker_path, force=args.force)
    download_file(cfg.models.silero_vad_url, cfg.models.silero_vad_path, force=args.force)


if __name__ == "__main__":
    main()
