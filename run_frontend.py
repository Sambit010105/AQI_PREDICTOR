"""Start the Streamlit frontend with project-local packages."""

import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".aqi_python_packages"))
CONFIG_DIR = ROOT / ".streamlit"
CONFIG_DIR.mkdir(exist_ok=True)
os.environ["STREAMLIT_CONFIG_DIR"] = str(CONFIG_DIR)

from streamlit.web.cli import main

if __name__ == "__main__":
    sys.argv = [
        "streamlit",
        "run",
        str(ROOT / "frontend" / "app.py"),
        "--server.address=127.0.0.1",
        "--server.port=8501",
        "--global.developmentMode=false",
        "--browser.gatherUsageStats=false",
    ]
    main()
