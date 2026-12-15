# -*- coding: utf-8 -*-
"""mvf.chip — EWOD 芯片电极映射（芯片 mm ↔ 电极行列）。

约定（与 docs/技术约定一致）：
- 芯片平面坐标单位 mm；电极阵列 n_rows × n_cols，间距 pitch_mm
  （本平台原工程记录 128×128、250 µm，**尚未现场复核**，此处只作默认值）。
- 电极 (row, col) 中心 = (x0 + col*pitch*sx, y0 + row*pitch*sy)；
  x0/y0 是电极 (0,0) 中心的芯片坐标。sx/sy 允许轴向翻转，
  实际方向由标定时定义并写入 CalibrationRecord，不在代码里默认死。
- 液滴位置 → 电极用最近电极（四舍五入）；出界返回 inside=False。

本模块只做几何换算，不校准、不拟合。
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class ChipGeometry:
    """电极阵列几何。默认值来自原工程记录（未现场复核），使用前必须核对。"""

    n_rows: int = 128
    n_cols: int = 128
    pitch_mm: float = 0.25
    x0_mm: float = 0.0            # 电极 (0,0) 中心的 x
    y0_mm: float = 0.0            # 电极 (0,0) 中心的 y
    sx: float = 1.0               # +col 沿 +x（-1 为翻转）
    sy: float = 1.0               # +row 沿 +y

    def __post_init__(self):
        if self.n_rows < 1 or self.n_cols < 1:
            raise ValueError(f"电极数不合法: {self.n_rows}x{self.n_cols}")
        if self.pitch_mm <= 0:
            raise ValueError(f"pitch_mm 必须 > 0，实际 {self.pitch_mm}")
        if self.sx not in (-1.0, 1.0) or self.sy not in (-1.0, 1.0):
            raise ValueError("sx/sy 只能是 ±1（轴向或翻转，不含缩放）")

    def electrode_center_xy(self, row: int, col: int):
        """电极 (row, col) 中心的芯片 mm 坐标。"""
        if not (0 <= row < self.n_rows and 0 <= col < self.n_cols):
            raise IndexError(f"电极 ({row},{col}) 超出 {self.n_rows}x{self.n_cols} 阵列")
        x = self.x0_mm + self.sx * col * self.pitch_mm
        y = self.y0_mm + self.sy * row * self.pitch_mm
        return (x, y)

    def electrode_of(self, chip_xy_mm, tol_half_pitch: float = 0.5):
        """芯片 mm → 最近电极 (row, col, inside)。

        inside=False 表示落在阵列外；tol_half_pitch 乘以半间距为出界容差
        （0.5 = 严格半格内；>0.5 允许边缘电极外一点点仍归属边缘电极）。
        """
        x, y = float(chip_xy_mm[0]), float(chip_xy_mm[1])
        col_f = (x - self.x0_mm) * self.sx / self.pitch_mm
        row_f = (y - self.y0_mm) * self.sy / self.pitch_mm
        col = int(math.floor(col_f + 0.5))
        row = int(math.floor(row_f + 0.5))
        half = self.pitch_mm * tol_half_pitch
        inside = (0 <= row < self.n_rows and 0 <= col < self.n_cols
                  and abs((col_f - col) * self.pitch_mm) <= half
                  and abs((row_f - row) * self.pitch_mm) <= half)
        return row, col, inside
