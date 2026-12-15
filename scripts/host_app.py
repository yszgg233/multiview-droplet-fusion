# -*- coding: utf-8 -*-
"""上位机启动器。用法: python scripts/host_app.py"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mvf.gui import main  # noqa: E402

if __name__ == "__main__":
    main()
