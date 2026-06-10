from __future__ import annotations

import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = PROJECT_DIR.parent
LOCAL_DIFFVG = WORKSPACE_DIR / "diffvg"
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if LOCAL_DIFFVG.exists() and str(LOCAL_DIFFVG) not in sys.path:
    sys.path.insert(0, str(LOCAL_DIFFVG))

from main import main


if __name__ == "__main__":
    sys.argv = [
        "cat_demo.py",
        "--prompt",
        "draw a simple cat",
        "--output_dir",
        str(PROJECT_DIR / "outputs" / "cat"),
    ]
    main()
