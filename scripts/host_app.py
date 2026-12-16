# -*- coding: utf-8 -*-
"""上位机启动器。用法: python scripts/host_app.py [--smoke]

--help 打印用法后退出（不启动 GUI）；--smoke 快速创建与关闭验证，
不连接任何真实相机（与 rgb_dual/scripts/host_app.py 行为一致）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mvf.gui import HostApp  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="多视觉融合系统上位机（EWOD 液滴观测）")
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
        # 主仓 HostApp 未定义 close()（rgb_dual 版才有），冒烟用 destroy()
        app.destroy()
        return 0
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
