"""Connect the offline console to a running reviewer API."""

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from console_ui import footer, header
from live_backend_panel import render_live_backend_panel

header(live=True)
render_live_backend_panel()
footer()
