# -*- coding: utf-8 -*-
"""perception 单测：letterbox 几何确定性验证 + 真实模型冒烟（不依赖检测命中）。"""

import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from mvf.perception import (DropletDetector, letterbox,  # noqa: E402
                            map_boxes_back, validity_of)

MODEL = Path(__file__).resolve().parents[1] / "models" / "yolo11n_lm_drop.onnx"


class TestLetterbox:
    def test_geometry_roundtrip(self):
        img = np.zeros((1944, 2592, 3), dtype=np.uint8)
        canvas, scale, pad_x, pad_y = letterbox(img, 2048)
        assert canvas.shape == (2048, 2048, 3)
        # 点在画布与原图之间往返
        pt_img = (1500.0, 800.0)
        pt_net = (pt_img[0] * scale + pad_x, pt_img[1] * scale + pad_y)
        back = map_boxes_back([[pt_net[0], pt_net[1], pt_net[0] + 1,
                                pt_net[1] + 1]], scale, pad_x, pad_y,
                              img.shape[1], img.shape[0])[0]
        assert back[0] == pytest.approx(pt_img[0], abs=0.01)
        assert back[1] == pytest.approx(pt_img[1], abs=0.01)

    def test_scale_and_centering(self):
        img = np.zeros((1000, 2000, 3), dtype=np.uint8)   # 2:1 宽
        canvas, scale, pad_x, pad_y = letterbox(img, 2048)
        assert scale == pytest.approx(2048 / 2000)
        assert pad_x == 0
        assert pad_y == (2048 - int(round(1000 * scale))) // 2

    def test_map_boxes_back_clips(self):
        out = map_boxes_back([[-50.0, -50.0, 5000.0, 5000.0]], 1.0, 0, 0,
                             100, 100)
        assert out[0] == (0.0, 0.0, 100.0, 100.0)


class TestValidity:
    def test_interior_full(self):
        assert validity_of((10, 10, 50, 50), 100, 100) == "full"

    def test_border_truncated(self):
        assert validity_of((0, 10, 50, 50), 100, 100) == "truncated"
        assert validity_of((10, 10, 100, 50), 100, 100) == "truncated"


class TestDetectorLayout:
    def test_split_output_layouts(self):
        """两种 ultralytics 导出布局都要能拆出 (N,4)+(N,)。"""
        raw_t = np.zeros((1, 5, 7), dtype=np.float32)      # (1,5,N)
        raw_t[0, 0] = np.arange(7)
        raw_t[0, 4] = 0.9
        b, s = DropletDetector._split_output(raw_t)
        assert b.shape == (7, 4) and s.shape == (7,)
        assert s[0] == pytest.approx(0.9)

        raw_n = raw_t.transpose(0, 2, 1)                    # (1,N,5)
        b2, s2 = DropletDetector._split_output(raw_n)
        assert b2.shape == (7, 4) and s2.shape == (7,)

    def test_split_output_rejects_bad_shape(self):
        with pytest.raises(Exception):
            DropletDetector._split_output(np.zeros((1, 3, 10)))


@pytest.mark.skipif(not MODEL.is_file(), reason="模型文件不在 models/")
class TestDetectorSmoke:
    def test_loads_real_model_and_runs(self):
        """真实 ONNX 能加载并跑通整帧管线；不判定检测命中
        （合成图像不在训练分布内，检不检出都不代表好坏）。"""
        det = DropletDetector(MODEL, conf=0.25)
        assert det.input_size == 2048
        # 训练分布近似：2048² 暗场 + 一簇亮斑
        rng = np.random.default_rng(0)
        img = (rng.normal(20, 5, (2048, 2048, 3))).clip(0, 255).astype(np.uint8)
        cv = img[:, :, 0]
        yy, xx = np.mgrid[0:2048, 0:2048]
        blob = 200 * np.exp(-(((xx - 1024) ** 2 + (yy - 1024) ** 2) / 400.0))
        bright = (cv.astype(np.int32) + blob.astype(np.int32)).clip(0, 255)
        img[:, :, 0] = bright[:, :]
        img[:, :, 1] = bright[:, :]
        img[:, :, 2] = bright[:, :]
        dets = det.detect(img)
        assert isinstance(dets, list)
        for d in dets:
            x0, y0, x1, y1, sc = d
            assert 0 <= x0 < x1 <= 2048 and 0 <= y0 < y1 <= 2048
            assert 0.25 <= sc <= 1.0

    def test_missing_model_raises(self, tmp_path):
        with pytest.raises(Exception):
            DropletDetector(tmp_path / "nope.onnx")
