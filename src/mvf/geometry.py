# -*- coding: utf-8 -*-
"""mvf.geometry — 平面映射拟合与标定误差评估（P3 基础，纯 numpy + cv2）。

方向约定（与 docs/项目需求与技术约定.md、schema.CalibrationRecord 一致）：

- ``H_chip_from_image``：**去畸变图像点 (px) → 芯片平面点 (mm)**；
  拟合函数 fit_H_chip_from_image(image_pts, chip_pts) 的参数顺序即方向。
- 逆映射记 ``H_image_from_chip = inv(H_chip_from_image)``。
- 标定记录中 homography 类型强制 mapping_from=image_undistorted、
  mapping_to=chip_plane；RMS/重投影误差不能替代独立检查点误差。

背景（P0 盘点 §4.1）：原工程 homography_calib.py 的 findHomography 实参方向
得到 image→world，但注释与 world_to_image/image_to_world 函数名全部写反，
上位机只存不用所以未暴露。本模块从命名到实现固定一个方向，并提供
check_direction() 自检，防止同类错误再次混入。

所有函数不修改输入数组；点一律 (N,2) float，单位由调用方保证
（image=px，chip=mm）。
"""

from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - 标定机器必有 opencv
    cv2 = None


class GeometryError(ValueError):
    """几何输入或拟合不合法。消息必须能定位到参数名。"""


def _as_pts(pts, name):
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise GeometryError(f"{name} 必须是 (N,2) 数组，实际 shape={arr.shape}")
    if arr.shape[0] < 4:
        raise GeometryError(f"{name} 至少 4 个点（单应 8 自由度），实际 {arr.shape[0]}")
    if not np.isfinite(arr).all():
        raise GeometryError(f"{name} 含非有限数值（NaN/Inf）")
    return arr


def _require_not_collinear(pts, name):
    """点集退化检查：全部共线（rank<2）时单应不可解，直接报错。"""
    centered = pts - pts.mean(axis=0)
    s = np.linalg.svd(centered, compute_uv=False)
    if s[1] <= 1e-9 * max(s[0], 1.0):
        raise GeometryError(f"{name} 全部共线（rank<2），无法拟合单应")


def fit_H_chip_from_image(image_pts, chip_pts, ransac=False, ransac_thresh_mm=1.0):
    """拟合 image(px)→chip(mm) 单应矩阵 H_chip_from_image。

    参数顺序就是映射方向：第一参数是源（去畸变图像像素），第二参数是目标
    （芯片平面 mm）。ransac=True 时用 RANSAC 剔除错配点，阈值为目标单位
    （mm）。点数 <4、含 NaN、共线或退化时抛 GeometryError。
    """
    if cv2 is None:
        raise GeometryError("opencv 不可用，无法拟合单应矩阵")
    src = _as_pts(image_pts, "image_pts")
    dst = _as_pts(chip_pts, "chip_pts")
    if len(src) != len(dst):
        raise GeometryError(
            f"image_pts 与 chip_pts 数量不一致: {len(src)} != {len(dst)}")
    _require_not_collinear(src, "image_pts")
    _require_not_collinear(dst, "chip_pts")
    method = cv2.RANSAC if ransac else 0
    H, _mask = cv2.findHomography(
        src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2),
        method=method, ransacReprojThreshold=float(ransac_thresh_mm))
    if H is None:
        raise GeometryError("单应拟合失败：点可能共线或分布退化")
    H = np.asarray(H, dtype=np.float64)
    if not np.isfinite(H).all():
        raise GeometryError("拟合结果含非有限数值（点分布退化）")
    return H


def apply_H(H, pts):
    """用 3x3 单应矩阵映射 (N,2) 点。方向由 H 本身决定，本函数不翻转。"""
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise GeometryError(f"pts 必须是 (N,2) 数组，实际 shape={pts.shape}")
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3):
        raise GeometryError(f"H 必须是 3x3，实际 shape={H.shape}")
    ones = np.ones((pts.shape[0], 1))
    homo = np.hstack([pts, ones]) @ H.T
    w = homo[:, 2:3]
    if np.any(np.abs(w) < 1e-12):
        raise GeometryError("存在 w≈0 的点（映射到无穷远），输入点分布退化")
    return homo[:, :2] / w


def invert_H(H):
    """求逆映射。奇异矩阵抛 GeometryError——逆矩阵就是 H_image_from_chip。"""
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all():
        raise GeometryError("H 必须是有限的 3x3 矩阵")
    if abs(float(np.linalg.det(H))) < 1e-12:
        raise GeometryError("H 近似奇异（det≈0），无法求逆")
    inv = np.linalg.inv(H)
    if abs(inv[2, 2]) < 1e-12:
        raise GeometryError("逆矩阵齐次分量≈0，归一化将产生 inf（点分布极端退化）")
    return inv / inv[2, 2]


def residuals(H, src_pts, dst_pts):
    """逐点欧氏残差（目标单位，chip 侧为 mm）。src 先经 H 映射再比 dst。"""
    mapped = apply_H(H, src_pts)
    return np.linalg.norm(mapped - np.asarray(dst_pts, dtype=np.float64), axis=1)


def error_summary(res):
    """残差摘要 dict。p95 用线性插值分位数，与误差报告口径一致。"""
    r = np.asarray(res, dtype=np.float64)
    if r.size == 0:
        raise GeometryError("residuals 为空")
    return {
        "n": int(r.size),
        "mean": float(r.mean()),
        "median": float(np.median(r)),
        "p95": float(np.percentile(r, 95)),
        "max": float(r.max()),
        "rms": float(np.sqrt(float(np.mean(r ** 2)))),
    }


def check_direction(H, image_pts, chip_pts):
    """拟合方向自检：正向（image→chip）误差应显著小于反向误用。

    返回 dict(fwd=正向残差摘要, rev=反向误用残差摘要,
    ok=是否 fwd 显著更优)。反向误用 = 把 H 直接套在芯片点上、与图像点比较
    ——对应原工程"实现是 image→world 却标成 world→image"的事故形态。
    ok=False 强烈提示 H 方向装反或拟合退化，必须先排查再使用。

    注意：fwd 以目标单位（mm）计、rev 以源单位（px）计，量纲不同；
    阈值 0.1 只作方向粗检，不是精度比较，定位精度看 fwd/error_summary。
    当两个坐标系的尺度接近 1:1 时方向本身不可分辨，此检查失效
    （本项目 px↔mm 相差两个量级，不受影响）。
    """
    src = _as_pts(image_pts, "image_pts")
    dst = _as_pts(chip_pts, "chip_pts")
    fwd = error_summary(residuals(H, src, dst))
    rev = error_summary(residuals(H, dst, src))
    # 正确方向下 fwd 应远小于 rev；阈值取 10 倍留足余量。
    ok = fwd["median"] <= 0.1 * rev["median"]
    return {"fwd": fwd, "rev": rev, "ok": bool(ok)}


def undistort_to_pixel(pts_px, K, dist_coeffs, new_K=None):
    """带畸变图像点 → 去畸变图像点（仍是像素坐标）。

    cv2.undistortPoints 默认输出归一化坐标，这里乘回相机矩阵（P=new_K or K），
    使输出可直接进入 fit_H_chip_from_image / 已标定的 H。
    """
    if cv2 is None:
        raise GeometryError("opencv 不可用，无法去畸变")
    src = _as_pts(pts_px, "pts_px")
    K = np.asarray(K, dtype=np.float64)
    if K.shape != (3, 3):
        raise GeometryError(f"K 必须是 3x3，实际 shape={K.shape}")
    dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(1, -1)
    P = K if new_K is None else np.asarray(new_K, dtype=np.float64)
    out = cv2.undistortPoints(src.reshape(-1, 1, 2), K, dist, P=P)
    return out.reshape(-1, 2)


def split_fit_check(image_pts, chip_pts, n_holdout, seed=0):
    """留出法拟合+独立检查：随机抽 n_holdout 个点做检查，其余拟合。

    返回 dict(H, fit=拟合点误差摘要, check=独立检查点误差摘要,
    direction=check_direction 结果)。检查点不参与拟合，对应
    CalibrationRecord.independent_check 的最小实现。
    """
    src = _as_pts(image_pts, "image_pts")
    dst = _as_pts(chip_pts, "chip_pts")
    n = len(src)
    if n_holdout < 1 or n - n_holdout < 4:
        raise GeometryError(
            f"n_holdout={n_holdout} 不合法：需留 4 点以上拟合，共 {n} 点")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    check_idx = perm[:n_holdout]
    fit_idx = perm[n_holdout:]
    H = fit_H_chip_from_image(src[fit_idx], dst[fit_idx])
    return {
        "H": H,
        "fit": error_summary(residuals(H, src[fit_idx], dst[fit_idx])),
        "check": error_summary(residuals(H, src[check_idx], dst[check_idx])),
        "direction": check_direction(H, src, dst),
    }
