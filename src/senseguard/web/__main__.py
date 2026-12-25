"""CLI entrypoint to launch the SenseGuard Apple-style local web app."""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn

from senseguard.web.server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the SenseGuard local web interface.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument("--open", action="store_true", help="Open the dashboard in the default browser.")
    args = parser.parse_args()

    if args.open:
        url = f"http://localhost:{args.port}"

        def _open() -> None:
            time.sleep(1.0)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    app = create_app()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
