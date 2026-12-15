# -*- coding: utf-8 -*-
"""mvf.timecheck — 双路采集的时间质量分析（Step 4 通过标准的量化工具）。

输入是 FramePacket 记录（schema to_dict 后的 dict 或 JSONL 读回）。

两个口径：
1. 单路帧间隔统计：均值/中位数/P95、丢帧间隙（间隔 > 1.5×中位数 记为疑似丢帧）。
2. 双路时钟偏移估计：对 A 路每帧找 B 路最近邻帧，残差 (t_A − t_B) 的
   均值/中位数即偏移估计，标准差即抖动量级。

注意（诚实边界）：最近邻法假设两路都在连续拍摄同一场景，只是时钟不同；
它给出的是**偏移量级**，不是标定。Step 4 的正式对齐仍以"共同事件
（闪光/遮挡起止）"为准，本模块结果用于决定是否需要硬件同步。
"""

from __future__ import annotations

import statistics
from collections import defaultdict


def _check_pkts(pkts, name):
    out = []
    for i, p in enumerate(pkts):
        if not isinstance(p, dict) or p.get("kind") != "frame":
            raise ValueError(f"{name}[{i}] 不是 FramePacket 记录")
        if p.get("timestamp_ns") is None:
            raise ValueError(f"{name}[{i}] 缺 timestamp_ns，无法做时间分析")
        out.append(p)
    if not out:
        raise ValueError(f"{name} 为空")
    return out


def frame_interval_stats(pkts):
    """单路帧间隔统计（ms）。gaps 列出疑似丢帧位置与前帧序号。"""
    pkts = _check_pkts(pkts, "pkts")
    pkts = sorted(pkts, key=lambda p: p["frame_index"])
    ts = [p["timestamp_ns"] for p in pkts]
    idx = [p["frame_index"] for p in pkts]
    iv_ms = [(ts[i + 1] - ts[i]) / 1e6 for i in range(len(ts) - 1)]
    if not iv_ms:
        return {"n_frames": 1, "intervals_ms": [], "median_ms": None,
                "mean_ms": None, "p95_ms": None, "n_gaps": 0, "gaps": []}
    med = statistics.median(iv_ms)
    gaps = [{"after_frame": idx[i], "interval_ms": round(iv, 3)}
            for i, iv in enumerate(iv_ms) if iv > 1.5 * med]
    return {
        "n_frames": len(ts),
        "intervals_ms": [round(v, 3) for v in iv_ms],
        "median_ms": round(med, 3),
        "mean_ms": round(statistics.fmean(iv_ms), 3),
        "p95_ms": round(sorted(iv_ms)[int(0.95 * (len(iv_ms) - 1))], 3),
        "n_gaps": len(gaps),
        "gaps": gaps,
    }


def cross_camera_offset(pkts_a, pkts_b, max_dt_ms=200.0):
    """A→B 最近邻残差 → 偏移估计。返回 None 表示窗口内没有可配对帧。"""
    pkts_a = _check_pkts(pkts_a, "pkts_a")
    pkts_b = _check_pkts(pkts_b, "pkts_b")
    ts_b = sorted(p["timestamp_ns"] for p in pkts_b)
    win = int(max_dt_ms * 1e6)
    residuals_ms = []
    import bisect
    for p in pkts_a:
        t = p["timestamp_ns"]
        j = bisect.bisect_left(ts_b, t)
        cand = []
        if j < len(ts_b):
            cand.append(ts_b[j])
        if j > 0:
            cand.append(ts_b[j - 1])
        best = min(cand, key=lambda s: abs(s - t), default=None)
        if best is not None and abs(best - t) <= win:
            residuals_ms.append((t - best) / 1e6)
    if not residuals_ms:
        return None
    return {
        "n_pairs": len(residuals_ms),
        "offset_mean_ms": round(statistics.fmean(residuals_ms), 3),
        "offset_median_ms": round(statistics.median(residuals_ms), 3),
        "jitter_std_ms": round(statistics.pstdev(residuals_ms), 3)
        if len(residuals_ms) > 1 else 0.0,
        "abs_max_ms": round(max(abs(r) for r in residuals_ms), 3),
        "max_dt_ms": max_dt_ms,
    }


def session_time_report(packets_by_cam, max_dt_ms=200.0):
    """全会话时间报告：每路帧间隔 + 两两偏移。packets_by_cam: {cam_id: [pkt]}。"""
    if not isinstance(packets_by_cam, dict) or not packets_by_cam:
        raise ValueError("packets_by_cam 必须是非空 {camera_id: [FramePacket]}")
    per_cam = {c: frame_interval_stats(p) for c, p in packets_by_cam.items()}
    cams = sorted(packets_by_cam)
    pairwise = {}
    for i, a in enumerate(cams):
        for b in cams[i + 1:]:
            pairwise[f"{a}->{b}"] = cross_camera_offset(
                packets_by_cam[a], packets_by_cam[b], max_dt_ms=max_dt_ms)
    return {"per_camera": per_cam, "pairwise_offset": pairwise}
