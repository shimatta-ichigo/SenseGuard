# Contributing to SenseGuard

Thank you for your interest in improving SenseGuard!

## Development Setup

1. Install **Python 3.10+** (CI runs Python `3.11`) and **Node.js 20+** (for frontend JS syntax checks).
2. Clone the repository and create a virtual environment:

```powershell
git clone https://github.com/shimatta-ichigo/SenseGuard.git
cd SenseGuard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python scripts\download_models.py
```

On Linux / Raspberry Pi (`aarch64`), install native OpenCV and PortAudio libraries first (`libgl1`, `libglib2.0-0`, `libportaudio2`, `libsndfile1`) or run `bash scripts/setup_pi.sh`.

3. Run the exact verification suite enforced by [.github/workflows/ci.yml](.github/workflows/ci.yml) before opening a pull request:

```powershell
python -m compileall -q src
node --check src/senseguard/web/static/app.js
pytest -q
```

Verify DOM ID parity between `index.html` and `app.js` whenever editing the web UI:

```powershell
python -c "import pathlib, re; h=pathlib.Path('src/senseguard/web/static/index.html').read_text('utf-8'); j=pathlib.Path('src/senseguard/web/static/app.js').read_text('utf-8'); m=sorted(set(re.findall(r'\$\(\"([^\"]+)\"\)', j))-set(re.findall(r'id=\"([^\"]+)\"', h))); assert not m, m; print('DOM ID parity OK')"
```

## Guidelines

- **Offline-First & Raspberry Pi 4B Budget:** Keep the console 100% offline with zero external CDN fonts, scripts, or cloud API calls. Respect Raspberry Pi 4B CPU, memory, and 1.2 A shared USB rail limits.
- **Portable Pure-NumPy Calibrators:** Export trained station calibrators to JSON under `models/*_calibrator.json` rather than committing architecture-bound `.joblib` pickles, large pretrained binaries (`.task`, `.onnx`), or raw datasets.
- **Participant Privacy & Clinical Boundaries:** Never commit `data/sessions/`, recorded media (`.mp4`, `.avi`, `.wav`), child names, faces, or personal hardware credentials. SenseGuard is strictly a non-diagnostic behavioral screening aid; do not add diagnostic claims or weaken clinical disclaimers.
- **Keep Hardware Scripts Unix-LF:** Shell scripts under `scripts/*.sh` must keep LF line endings (enforced via `.gitattributes`).
- **Focused Scope & Tests:** Keep pull requests scoped to one concern, preserve existing API routes and DOM IDs unless intentionally refactored with matching tests, and include unit or ASGI tests in `tests/` for any signal processing, fusion, export, or UI change.

## Pull Request Process

1. Fork the repository and create a feature branch off `main`.
2. Make focused commits with clear technical messages.
3. Confirm all local checks pass (`compileall`, `node --check`, DOM ID parity, and `pytest -q`).
4. Open a pull request describing the motivation, exact files changed, and how you verified the change (including Raspberry Pi hardware tests where applicable).
