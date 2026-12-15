# -*- coding: utf-8 -*-
"""geometry 单测：合成数据验证拟合方向、误差口径与去畸变。

全部用已知真值的合成点，不依赖任何实拍数据。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from mvf.geometry import (GeometryError, apply_H, check_direction,  # noqa: E402
                          error_summary, fit_H_chip_from_image, invert_H,
                          residuals, split_fit_check, undistort_to_pixel)

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

requires_cv2 = pytest.mark.skipif(not HAS_CV2, reason="opencv 不可用")


def make_grid(n_x=6, n_y=5, w=2592, h=1944):
    """图像内均匀网格 (px)。"""
    xs = np.linspace(100, w - 100, n_x)
    ys = np.linspace(80, h - 80, n_y)
    xx, yy = np.meshgrid(xs, ys)
    return np.column_stack([xx.ravel(), yy.ravel()])


# 真值：2592px ≈ 96mm 视场 → 0.037 mm/px 量级
H_TRUE = np.array([
    [0.037, 0.002, 12.0],
    [-0.001, 0.037, 5.0],
    [0.0, 0.0, 1.0],
])


@requires_cv2
class TestFitDirection:
    def test_fit_recovers_chip_points(self):
        img = make_grid()
        chip = apply_H(H_TRUE, img)
        H = fit_H_chip_from_image(img, chip)
        # 归一化尺度后逐元素比较
        Hn = H / H[2, 2]
        Tn = H_TRUE / H_TRUE[2, 2]
        np.testing.assert_allclose(Hn, Tn, atol=1e-6)

    def test_residuals_near_zero_without_noise(self):
        img = make_grid()
        chip = apply_H(H_TRUE, img)
        H = fit_H_chip_from_image(img, chip)
        res = residuals(H, img, chip)
        assert res.max() < 1e-5  # mm（双精度拟合的数值噪声量级）

    def test_direction_check_passes(self):
        img = make_grid()
        chip = apply_H(H_TRUE, img)
        H = fit_H_chip_from_image(img, chip)
        rep = check_direction(H, img, chip)
        assert rep["ok"] is True
        assert rep["fwd"]["median"] < 1e-5
        # 反向误用应显著更差（这正是原工程出过的 bug 形态）
        assert rep["rev"]["median"] > 100 * rep["fwd"]["median"]

    def test_direction_check_detects_swapped_fit(self):
        """参数顺序装反地拟合，自检必须报 ok=False（原工程事故形态）。"""
        img = make_grid()
        chip = apply_H(H_TRUE, img)
        H_swapped = fit_H_chip_from_image(chip, img)  # 反了
        rep = check_direction(H_swapped, img, chip)
        assert rep["ok"] is False

    def test_fitted_with_noise_stays_correct_direction(self):
        rng = np.random.default_rng(42)
        img = make_grid()
        chip = apply_H(H_TRUE, img)
        chip_noisy = chip + rng.normal(0, 0.01, chip.shape)  # 10 µm 噪声
        H = fit_H_chip_from_image(img, chip_noisy)
        rep = check_direction(H, img, chip_noisy)
        assert rep["ok"] is True
        assert rep["fwd"]["median"] < 0.05  # mm

    def test_ransac_rejects_outliers(self):
        rng = np.random.default_rng(7)
        img = make_grid(8, 6)
        chip = apply_H(H_TRUE, img)
        idx = rng.choice(len(img), size=4, replace=False)
        chip_bad = chip.copy()
        chip_bad[idx] += rng.uniform(5.0, 20.0, (4, 2))  # mm 级错配
        H = fit_H_chip_from_image(img, chip_bad, ransac=True, ransac_thresh_mm=0.5)
        inlier_res = np.delete(residuals(H, img, chip_bad), idx)
        assert inlier_res.max() < 0.05

    def test_collinear_points_raise(self):
        img = np.array([[0.0, 0.0], [100.0, 100.0], [200.0, 200.0],
                        [300.0, 300.0], [400.0, 400.0]])
        chip = apply_H(H_TRUE, img)
        with pytest.raises(GeometryError):
            fit_H_chip_from_image(img, chip)

    def test_too_few_points_raise(self):
        with pytest.raises(GeometryError):
            fit_H_chip_from_image(np.zeros((3, 2)), np.zeros((3, 2)))

    def test_mismatched_counts_raise(self):
        img = make_grid()
        with pytest.raises(GeometryError):
            fit_H_chip_from_image(img, apply_H(H_TRUE, img)[:-1])

    def test_nan_points_raise(self):
        img = make_grid()
        img[2, 0] = np.nan
        with pytest.raises(GeometryError):
            fit_H_chip_from_image(img, apply_H(H_TRUE, img))


class TestInvertAndSummary:
    def test_invert_roundtrip(self):
        pts = make_grid(3, 3)
        chip = apply_H(H_TRUE, pts)
        H_inv = invert_H(H_TRUE)
        np.testing.assert_allclose(apply_H(H_inv, chip), pts, atol=1e-9)

    def test_invert_singular_raises(self):
        with pytest.raises(GeometryError):
            invert_H(np.zeros((3, 3)))

    def test_error_summary_keys(self):
        s = error_summary(np.array([0.1, 0.2, 0.3, 0.4]))
        assert s["n"] == 4
        assert s["median"] == pytest.approx(0.25)
        assert s["max"] == pytest.approx(0.4)
        assert 0.1 <= s["p95"] <= 0.4

    def test_apply_H_rejects_bad_shapes(self):
        with pytest.raises(GeometryError):
            apply_H(np.eye(3), np.zeros((2, 3)))
        with pytest.raises(GeometryError):
            apply_H(np.eye(2), np.zeros((2, 2)))


@requires_cv2
class TestSplitFitCheck:
    def test_holdout_check_close_to_fit(self):
        rng = np.random.default_rng(3)
        img = make_grid(8, 6)
        chip = apply_H(H_TRUE, img) + rng.normal(0, 0.005, (48, 2))
        rep = split_fit_check(img, chip, n_holdout=12, seed=1)
        # 独立检查点误差与拟合误差同量级（无系统外推）
        assert rep["check"]["median"] < 5 * max(rep["fit"]["median"], 1e-9)
        assert rep["check"]["n"] == 12
        assert rep["direction"]["ok"] is True

    def test_holdout_too_large_raises(self):
        img = make_grid()
        with pytest.raises(GeometryError):
            split_fit_check(img, apply_H(H_TRUE, img), n_holdout=27)


@requires_cv2
class TestUndistort:
    def test_recovers_ideal_pixels(self):
        # 视场取现实量级：z=10 处 ±4mm/±3mm → 归一化坐标 ±0.4（约 44° FOV），
        # 极端广角会让迭代去畸变不收敛，不是有效测试。
        K = np.array([[2000.0, 0, 1296.0], [0, 2000.0, 972.0], [0, 0, 1.0]])
        dist = np.array([-0.1, 0.03, 0.0, 0.0, 0.0])
        rng = np.random.default_rng(0)
        objp = np.column_stack([
            rng.uniform(-4, 4, 40), rng.uniform(-3, 3, 40),
            np.full(40, 10.0)])
        rvec = np.zeros(3)
        tvec = np.zeros(3)
        uv_dist, _ = cv2.projectPoints(objp.reshape(-1, 1, 3), rvec, tvec, K, dist)
        uv_dist = uv_dist.reshape(-1, 2)
        # 无畸变的理想像素 = K @ (X/10, Y/10, 1)
        norm = objp[:, :2] / 10.0
        ideal = (K[:2, :2] @ norm.T).T + K[:2, 2]
        recovered = undistort_to_pixel(uv_dist, K, dist)
        np.testing.assert_allclose(recovered, ideal, atol=0.02)  # px
