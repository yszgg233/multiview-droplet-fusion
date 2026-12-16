# -*- coding: utf-8 -*-
"""run_detector.py — 对已采集会话跑液滴检测基线（Step 6，CLI 入口）。

实现收敛到 mvf.api.run_detection（评审 P1-4：CLI 与 API 单一实现，
避免口径分歧）。有 --calib 输出 observations.jsonl（可融合）；
无 --calib 输出 detector_debug.jsonl（像素框调试）。

用法:
    python scripts/run_detector.py data/raw/<session_id> [--camera C3]         [--conf 0.25] [--max-frames 100] [--calib cal_C3_20261101_v1]
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import mvf.api as api  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="液滴检测基线（离线）")
    ap.add_argument("session_dir")
    ap.add_argument("--camera", default=None)
    ap.add_argument("--model", default="models/yolo11n_lm_drop.onnx")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--calib", default=None,
                    help="标定号（data/calibration 下）；提供才输出芯片坐标")
    args = ap.parse_args(argv)

    session = Path(args.session_dir)
    cams = [args.camera] if args.camera else None
    # 相对路径按项目根解析，绝对/以 / 或 \ 开头的路径直通（与默认值 "models/..." 口径一致）
    model = Path(args.model)
    s = str(model)
    if not model.is_absolute() and not s.startswith(("/", "\\")):
        model = PROJECT_ROOT / model
    # 单相机时直接调用；全相机时按会话内相机逐路跑
    from mvf.replay import load_session
    s = load_session(session)
    cam_list = cams or s.camera_ids
    for cam in cam_list:
        rep = api.run_detection(str(session), cam, conf=args.conf,
                                max_frames=args.max_frames,
                                calib_id=args.calib, model_path=model)
        if not rep.get("ok"):
            print(f"{cam}: 检测失败 - {rep.get('error', rep)}", file=sys.stderr)
            sys.exit(1)
        mark = "observations.jsonl（可融合）" if rep["schema_valid"]             else "detector_debug.jsonl（调试）"
        print(f"{cam}: {rep['n_frames']} 帧 → {rep['n_obs']} 检出 → "
              f"{rep['file']} [{mark}]")


if __name__ == "__main__":
    main()
