# -*- coding: utf-8 -*-
"""fit_calibration.py — 从点对应拟合单应标定并输出 CalibrationRecord（Step 5）。

输入 points.json（手工/工具导出的点对应）:
    {
      "camera_id": "C3",
      "image_width": 2592, "image_height": 1944,
      "region": "open",                       // open | closed
      "reference_height_mm": 0.0,
      "operator": "谁标的",
      "image_points": [[x, y], ...],          // 去畸变后像素坐标
      "chip_points_mm": [[x, y], ...],        // 芯片平面 mm
      "n_holdout": 4,                          // 留作独立检查的点数（可选）
      "notes": "..."
    }

输出 data/calibration/cal_<cam>_<date>/calib.json:
    CalibrationRecord + H 矩阵 + 拟合/独立检查误差 + 方向自检结果。

用法:
    python scripts/fit_calibration.py --points points.json
"""

import argparse
import json
import sys
from datetime import date

import numpy as np  # noqa: E402
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mvf.geometry import (check_direction, fit_H_chip_from_image,  # noqa: E402
                          residuals, split_fit_check)
from mvf.schema import CalibrationRecord  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="单应标定拟合（image→chip）")
    ap.add_argument("--points", required=True, help="points.json 路径")
    ap.add_argument("--out-root", default="data/calibration")
    args = ap.parse_args(argv)

    data = json.loads(Path(args.points).read_text(encoding="utf-8"))
    cam = data["camera_id"]
    img_pts = data["image_points"]
    chip_pts = data["chip_points_mm"]
    if len(img_pts) != len(chip_pts) or len(img_pts) < 9:
        raise SystemExit(f"点数不足或不匹配: image={len(img_pts)} "
                         f"chip={len(chip_pts)}（至少 9 点，建议 ≥15）")

    n_holdout = int(data.get("n_holdout", 0))
    result = {"camera_id": cam, "n_points_total": len(img_pts)}
    if n_holdout > 0:
        rep = split_fit_check(img_pts, chip_pts, n_holdout=n_holdout,
                              seed=int(data.get("seed", 0)))
        H = rep["H"]
        result["fit"] = rep["fit"]
        result["independent_check"] = {**rep["check"], "units": "mm"}
        result["direction_check"] = rep["direction"]
    else:
        H = fit_H_chip_from_image(img_pts, chip_pts)
        res = residuals(H, img_pts, chip_pts)
        result["fit"] = {"n": len(img_pts), "mean": float(res.mean()),
                         "median": float(np.median(res)),
                         "rms": float(np.sqrt(float(np.mean(res ** 2))))}
        result["direction_check"] = check_direction(H, img_pts, chip_pts)

    if not result["direction_check"]["ok"]:
        raise SystemExit("方向自检未通过（fwd 残差不显著小于 rev）——"
                         "点对应可能装反或退化，拒绝输出标定。")

    base = f"cal_{cam}_{date.today().strftime('%Y%m%d')}"
    calib_root = PROJECT_ROOT / args.out_root
    v = 1
    while (calib_root / f"{base}_v{v}").exists():
        v += 1
    calib_id = f"{base}_v{v}"
    rec = CalibrationRecord(
        calib_id=calib_id, camera_id=cam, calib_type="homography",
        mapping_from="image_undistorted", mapping_to="chip_plane",
        units_from="px", units_to="mm",
        image_width=int(data["image_width"]),
        image_height=int(data["image_height"]),
        reference_height_mm=float(data.get("reference_height_mm", 0.0)),
        date=date.today().isoformat(), operator=data.get("operator", "unknown"),
        n_points=len(img_pts) - n_holdout,
        rms=result["fit"].get("rms"),
        software_version=f"mvf.geometry@{Path(__file__).stat().st_mtime:.0f}",
        independent_check=result.get("independent_check"),
        notes=(data.get("notes") or "") +
              f"；region={data.get('region', 'unknown')}；"
              f"方向自检 ok=True（fwd/rev 见 direction_check）",
    )
    out_dir = PROJECT_ROOT / args.out_root / calib_id
    out_dir.mkdir(parents=True, exist_ok=False)
    payload = {
        "record": rec.to_dict(),
        "H_chip_from_image": [[float(v) for v in row] for row in H],
        "H_image_from_chip": None,       # 使用时由 invert_H 现算，避免两份拷贝漂移
        "diagnostics": result,
    }
    (out_dir / "calib.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"标定已写入: {out_dir / 'calib.json'}")
    print(f"  拟合误差: {result['fit']}")
    if "independent_check" in result:
        print(f"  独立检查({n_holdout}点): {result['independent_check']}")
    print(f"  方向自检: ok={result['direction_check']['ok']} "
          f"fwd_med={result['direction_check']['fwd']['median']:.4g} "
          f"rev_med={result['direction_check']['rev']['median']:.4g}")


if __name__ == "__main__":
    main()
