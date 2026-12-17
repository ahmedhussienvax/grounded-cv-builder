"""
CV Engine — Interactive Web Dashboard Launcher
Run:
    python web_app.py
"""

import os
import sys
from pathlib import Path
from cv_engine.server import start_server

if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port = int(sys.argv[1])
    is_container = Path("/.dockerenv").exists()
    start_server(host=host, port=port, open_browser=not is_container)
