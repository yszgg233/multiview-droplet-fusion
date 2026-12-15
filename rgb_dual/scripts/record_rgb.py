#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""双路 OpenCV RGB 相机录制脚本。"""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvf.api import Acquisition, ProjectPaths  # noqa: E402
from mvf.rgb_camera import CameraConfig  # noqa: E402


def load_camera_configs(config_path: Path) -> list[CameraConfig]:
    data = json.loads(config_path.read_text(encoding="utf-8"))
    backend = data.get("backend", "auto")
    global_req = data.get("request", {})
    cameras_dict = data.get("cameras", {})

    configs = []
    for cam_id in sorted(cameras_dict.keys()):
        cam_info = cameras_dict[cam_id]
        req = dict(global_req)
        req.update(cam_info.get("request", {}))
        configs.append(CameraConfig(
            camera_id=cam_id,
            index=int(cam_info["index"]),
            role=cam_info.get("role", "environment"),
            mount=cam_info.get("mount", "robot_end_effector" if cam_info.get("role") == "end_effector" else "fixed"),
            request=req,
            backend=cam_info.get("backend", backend),
            pose=cam_info.get("pose"),
        ))
    return configs


def main() -> None:
    parser = argparse.ArgumentParser(description="双路 OpenCV RGB 相机录制会话")
    parser.add_argument("--config", type=str, default="configs/rgb_cameras.example.json", help="相机配置文件路径")
    parser.add_argument("--seconds", type=float, default=5.0, help="录制时长 (秒)")
    parser.add_argument("--out-root", type=str, default=None, help="数据输出根目录 (默认为 local data/raw)")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path

    if not cfg_path.is_file():
        print(f"错误: 配置文件不存在: {cfg_path}")
        sys.exit(1)

    try:
        configs = load_camera_configs(cfg_path)
    except Exception as e:
        print(f"配置文件解析错误: {e}")
        sys.exit(1)

    out_root = Path(args.out_root) if args.out_root else ProjectPaths(ROOT).raw
    acq = Acquisition(configs, out_root)

    print(f"开始启动采集会话，目标路径: {out_root}")
    start_info = acq.start()
    if not start_info["ok"]:
        print(f"启动采集失败: {start_info.get('error')}")
        sys.exit(1)

    print(f"会话已启动: {start_info['session_id']}")
    print(f"会话目录: {start_info['session_dir']}")
    print(f"计划录制 {args.seconds} 秒...")

    start_time = time.monotonic()
    try:
        while time.monotonic() - start_time < args.seconds:
            time.sleep(0.5)
            snap = acq.snapshot()
            print(f"  当前帧数: {snap['counts']} | 错误: {snap['errors']}")
            if snap["errors"]:
                print("检测到采集错误，提前停止。")
                break
    except KeyboardInterrupt:
        print("\n收到中断信号，正在停止...")
    finally:
        result = acq.stop()
        print("-" * 50)
        print(f"采集停止结果: {'成功' if result['ok'] else '有错误'}")
        print(f"最终采集帧数: {result['counts']}")
        if result["errors"]:
            print(f"错误列表: {result['errors']}")
        print(f"数据已保存至: {result['session_dir']}")


if __name__ == "__main__":
    main()
