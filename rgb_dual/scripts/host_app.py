#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""host_app.py — RGB 双相机五页上位机应用入口。

支持 --smoke 快速创建与关闭验证，不连接任何真实相机。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# 严格仅将 rgb_dual/src 放入 sys.path，隔离父项目
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvf.gui import HostApp  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="RGB 双视觉融合上位机")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="冒烟模式：创建窗口后立即安全关闭退出，返回码 0",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app = HostApp()
    if args.smoke:
        app.close()
        return 0
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
