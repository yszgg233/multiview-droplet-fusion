#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探测可用 OpenCV RGB 相机并输出参数。"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvf.rgb_camera import probe_cameras  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="探测 OpenCV RGB 相机设备")
    parser.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2, 3], help="待探测的相机设备索引")
    parser.add_argument("--backend", type=str, default="auto", help="OpenCV 采集后端 (auto, dshow, msmf, v4l2, any)")
    parser.add_argument("--out", type=str, default=None, help="探测结果输出 JSON 路径")
    args = parser.parse_args()

    print(f"开始探测设备索引: {args.indices}, 后端: {args.backend}")
    results = probe_cameras(args.indices, backend=args.backend)

    print("-" * 50)
    for r in results:
        status = "可用" if r["ok"] else "不可用"
        print(f"索引 {r['index']}: {status} | 后端: {r['backend']} | 实际参数: {r['actual']}")
        if r["error"]:
            print(f"  错误信息: {r['error']}")
    print("-" * 50)

    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"探测结果已保存至: {out_path}")


if __name__ == "__main__":
    main()
