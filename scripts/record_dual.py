# -*- coding: utf-8 -*-
"""record_dual.py — 多相机采集 CLI（Step 4，已收敛到 mvf.api 单一实现）。

用法（在装有 MVS SDK 的采集机上）:
    # 1) 先确认序列号
    python scripts/record_dual.py --list

    # 2) 双路采集 60 秒（原始 Bayer 落盘 + FramePacket JSONL）
    python scripts/record_dual.py --serial C3=DA1234567 --serial C5=DA7654321 \\
        --duration-s 60

    # 3) Ctrl+C 提前停止；文件写在 data/raw/<session_id>/

说明：采集核心在 `mvf.api.Acquisition`（与上位机同一实现，评审 P1-2——
此前本脚本复用单实例导致双路数据静默损坏）。会话号自动分配
（YYYYMMDD_sNN_multi）。时间差量化由 analyze_offsets.py 完成。
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import mvf.api as api  # noqa: E402
from mvf.hik_camera import HAS_HIK, HikCamera  # noqa: E402


def parse_serial_args(pairs):
    out = {}
    for item in pairs or []:
        if "=" not in item:
            raise SystemExit(f"--serial 需要 相机ID=序列号 格式，收到 {item!r}")
        cam, serial = (s.strip() for s in item.split("=", 1))
        if not cam.upper() in ("C1", "C2", "C3", "C4", "C5", "C6"):
            raise SystemExit(f"相机 ID 必须是 C1..C6，收到 {cam!r}")
        if not serial:
            raise SystemExit(f"相机 {cam} 的序列号为空")
        if cam.upper() in out:
            raise SystemExit(f"相机 {cam} 重复指定")
        out[cam.upper()] = serial
    if not out:
        raise SystemExit("至少给一路相机: --serial C3=序列号（多路重复传参）")
    return out


def build_parser():
    p = argparse.ArgumentParser(description="多相机海康采集（先录后算，api.Acquisition 实现）")
    p.add_argument("--list", action="store_true", help="只枚举设备并退出")
    p.add_argument("--serial", action="append", metavar="C3=序列号",
                   help="相机角色绑定，可重复: --serial C3=DA... --serial C5=DA...")
    p.add_argument("--fps", type=float, default=15.0)
    p.add_argument("--duration-s", type=float, default=0.0,
                   help="采集时长秒；0=一直采到 Ctrl+C")
    p.add_argument("--format", choices=("raw", "png"), default="raw",
                   help="raw=原始 Bayer/Mono 字节(.bin，推荐)，png=转 BGR 后存 PNG")
    p.add_argument("--out", default="data/raw", help="输出根目录")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.list:
        if not HAS_HIK:
            raise SystemExit("MVS SDK 不可用（MvImport 未找到），请先安装 MVS")
        cam = HikCamera()
        devs = cam.enum_devices()
        if not devs:
            raise SystemExit(f"未枚举到设备: {cam.last_error}")
        for d in devs:
            print(f"idx={d['index']} {d['transport']:5s} model={d['model']!r} "
                  f"serial={d['serial']!r} user={d['user_name']!r} ip={d['ip']}")
        return

    if not HAS_HIK:
        raise SystemExit("MVS SDK 不可用（MvImport 未找到），请先安装 MVS")
    serials = parse_serial_args(args.serial)

    acq = api.Acquisition(serials, fps=args.fps, save_format=args.format,
                          out_root=PROJECT_ROOT / args.out)
    result = acq.start()
    if not result["ok"]:
        raise SystemExit(result["error"])
    print(f"会话 {result['session_id']} 开始（duration={args.duration_s or '∞'}s, "
          f"format={args.format}）。Ctrl+C 停止。")

    try:
        while True:
            snap = acq.snapshot()
            if not snap["running"]:
                # 写盘线程死亡（磁盘满/异常）——如实退出
                print("⚠ 采集写盘线程异常退出：", snap["errors"][-3:],
                      file=sys.stderr)
                break
            if args.duration_s > 0 and snap["elapsed_s"] >= args.duration_s:
                break
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，停止采集…")
    finally:
        snap = acq.stop()
        print(f"完成: {snap['elapsed_s']}s, 帧数 {snap['frames']}, "
              f"疑似丢帧 {snap['dropped']}, 会话 {snap['session_id']}")
        if snap["errors"]:
            print("采集期错误:", snap["errors"][-5:], file=sys.stderr)
        print(f"输出: data/raw/{snap['session_id']}")


if __name__ == "__main__":
    main()
