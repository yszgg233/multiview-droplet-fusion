# -*- coding: utf-8 -*-
"""mvf.simulate — 合成会话生成器（融合/指标管线的端到端自测数据源）。

生成 schema 合法的 FramePacket / Observation / AnnotationRecord 流：
- 世界：芯片平面 mm 上的匀速液滴（折线航路点），区域 open/closed 显式给定；
- 相机：C3（近正视）与 C5（斜视）各给一张**真值单应**，液滴真值位置投影
  到图像像素只用于可见性/截断判断；观测值直接在芯片坐标上加噪声——
  合成的是"标定+检测后的结果"，不是图像仿真；
- 遮挡：按**相机**整体遮挡（模拟机械臂挡住该路视野），出五类遮挡状态
  中的四种（top_partial 不仿真，见下）；
- 缺检：每路独立随机漏检概率。

诚实边界：本模块产物只用于管线自测与演示（outputs/sim/），
**不得当作实验数据**；标注里的"真值"是仿真器自己写的，真实实验中
位置真值只能来自独立见证视角/静态参考（实验方案 §5）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from mvf.schema import SCHEMA_VERSION

T0_NS = 1_700_000_000_000_000_000


@dataclass
class SimDroplet:
    """液滴航路：[(t_s, x_mm, y_mm), ...] 折线插值；region 显式给定。"""
    name: str
    region: str
    waypoints: list            # [(t_sec, x, y)]，t 单调
    radius_px: float = 12.0


@dataclass
class SimConfig:
    fps: float = 15.0
    n_frames: int = 150
    image_size: tuple = (2592, 1944)
    primary_camera: str = "C1"
    droplets: list = field(default_factory=list)          # [SimDroplet]
    # 真值单应 image→chip（C1 环境，C2 末端/斜视：不同尺度+旋转+剪切）
    H_true: dict = field(default_factory=dict)            # cam -> 3x3 list
    cam_offset_ns: dict = field(default_factory=dict)     # cam -> 时钟偏移
    cam_jitter_ns: float = 2e6                            # 主机时间抖动 σ
    occlusion: dict = field(default_factory=dict)         # cam -> [(f0, f1)]
    miss_prob: dict = field(default_factory=dict)         # cam -> p
    det_noise_mm: dict = field(default_factory=dict)      # cam -> σ
    cov_mm2: dict = field(default_factory=dict)           # cam -> 2x2
    detector_version: str = "sim-detector@v0"
    session_id: str = "20261031_s99_simdemo"
    seed: int = 7

    def __post_init__(self):
        for cam in self.H_true:
            self.occlusion.setdefault(cam, [])
            self.miss_prob.setdefault(cam, 0.0)
            self.det_noise_mm.setdefault(cam, 0.05)
            self.cov_mm2.setdefault(cam, [[2.5e-3, 0.0], [0.0, 2.5e-3]])
            self.cam_offset_ns.setdefault(cam, 0)


def _make_H(roll_deg, scale_mult, shear=0.08, tx=2.0, ty=-1.0):
    """构造一张"斜视真值单应"，与原 C5 矩阵同族：
    [[s·c, −s·sn, tx], [s·(sn+k·c), s·(c−k·sn), ty], [0,0,1]]。"""
    s = 96.0 / 2592.0 * scale_mult
    c, sn = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    return [[s * c, -s * sn, tx],
            [s * (sn + shear * c), s * (c - shear * sn), ty],
            [0.0, 0.0, 1.0]]


def default_two_cam_config(**kw) -> SimConfig:
    """默认双路配置：C1 顶视/环境（96mm 视场），C2 斜视/末端（视场更大+旋转剪切）。"""
    s = 96.0 / 2592.0          # mm/px
    c1, s1 = math.cos(math.radians(1)), math.sin(math.radians(1))
    H_c1 = [[s * c1, -s * s1, 0.0],
            [s * s1, s * c1, 0.0],
            [0.0, 0.0, 1.0]]
    H_c2 = _make_H(roll_deg=12, scale_mult=1.45, shear=0.08, tx=2.0, ty=-1.0)
    cfg = SimConfig(
        primary_camera="C1",
        H_true={"C1": H_c1, "C2": H_c2},
        cam_offset_ns={"C1": 0, "C2": 3_000_000},   # C2 慢 3ms
        det_noise_mm={"C1": 0.05, "C2": 0.09},      # 斜视误差更大
        cov_mm2={"C1": [[2.5e-3, 0.0], [0.0, 2.5e-3]],
                 "C2": [[8.1e-3, 0.0], [0.0, 8.1e-3]]},
        **kw)
    return cfg


def default_three_cam_config(**kw) -> SimConfig:
    """三路配置：C3 顶视 + C5/C6 两个不同方位斜视（验证"任意被挡"组合）。"""
    s = 96.0 / 2592.0
    c1, s1 = math.cos(math.radians(1)), math.sin(math.radians(1))
    H_c3 = [[s * c1, -s * s1, 0.0],
            [s * s1, s * c1, 0.0],
            [0.0, 0.0, 1.0]]
    H_c5 = _make_H(roll_deg=12, scale_mult=1.45, shear=0.08, tx=2.0, ty=-1.0)
    # C6：另一侧斜视（反向滚转、反向剪切、更大视差）
    H_c6 = _make_H(roll_deg=-17, scale_mult=1.6, shear=-0.06, tx=-1.5, ty=1.0)
    cfg = SimConfig(
        H_true={"C3": H_c3, "C5": H_c5, "C6": H_c6},
        cam_offset_ns={"C3": 0, "C5": 3_000_000, "C6": -2_000_000},
        det_noise_mm={"C3": 0.05, "C5": 0.09, "C6": 0.11},
        cov_mm2={"C3": [[2.5e-3, 0.0], [0.0, 2.5e-3]],
                 "C5": [[8.1e-3, 0.0], [0.0, 8.1e-3]],
                 "C6": [[1.21e-2, 0.0], [0.0, 1.21e-2]]},
        **kw)
    return cfg


def default_four_cam_config(**kw) -> SimConfig:
    """默认四路 RGB 环绕配置：C1(西北)、C2(东北)、C3(西南)、C4(东南)。
    
    四个方位交叉对视，提供空间几何冗余：机械臂无论从哪个方位遮挡，
    对面及侧向的其余相机均能保持清晰观测，消除盲区。
    """
    s = 96.0 / 2592.0
    c1, s1 = math.cos(math.radians(1)), math.sin(math.radians(1))
    H_c1 = [[s * c1, -s * s1, 0.0],
            [s * s1, s * c1, 0.0],
            [0.0, 0.0, 1.0]]
    H_c2 = _make_H(roll_deg=12, scale_mult=1.35, shear=0.06, tx=1.5, ty=-1.0)
    H_c3 = _make_H(roll_deg=-15, scale_mult=1.40, shear=-0.05, tx=-1.2, ty=1.0)
    H_c4 = _make_H(roll_deg=18, scale_mult=1.45, shear=0.08, tx=1.8, ty=1.5)

    cfg = SimConfig(
        primary_camera="C1",
        H_true={"C1": H_c1, "C2": H_c2, "C3": H_c3, "C4": H_c4},
        cam_offset_ns={
            "C1": 0,
            "C2": 2_000_000,
            "C3": -1_500_000,
            "C4": 3_500_000,
        },
        det_noise_mm={"C1": 0.05, "C2": 0.07, "C3": 0.08, "C4": 0.09},
        cov_mm2={
            "C1": [[2.5e-3, 0.0], [0.0, 2.5e-3]],
            "C2": [[4.9e-3, 0.0], [0.0, 4.9e-3]],
            "C3": [[6.4e-3, 0.0], [0.0, 6.4e-3]],
            "C4": [[8.1e-3, 0.0], [0.0, 8.1e-3]],
        },
        **kw,
    )
    return cfg


def _H_inv(H):
    H = np.asarray(H, dtype=np.float64)
    inv = np.linalg.inv(H)
    return inv / inv[2, 2]


def _apply(H, pts):
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    homo = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(H).T
    return (homo[:, :2] / homo[:, 2:3]).reshape(-1, 2)


def _pos_at(d: SimDroplet, t_s):
    wp = d.waypoints
    if t_s <= wp[0][0]:
        return wp[0][1], wp[0][2]
    if t_s >= wp[-1][0]:
        return wp[-1][1], wp[-1][2]
    for i in range(len(wp) - 1):
        t0, x0, y0 = wp[i]
        t1, x1, y1 = wp[i + 1]
        if t0 <= t_s <= t1:
            f = (t_s - t0) / (t1 - t0)
            return x0 + f * (x1 - x0), y0 + f * (y1 - y0)
    return wp[-1][1], wp[-1][2]


def _occlusion_state(cam_blocked, primary_camera="C1"):
    """相机级遮挡 → 遮挡状态（top_partial 不由仿真产生）。"""
    blocked = [c for c, b in cam_blocked.items() if b]
    if len(blocked) == len(cam_blocked) and blocked:
        return "all_blocked"
    if primary_camera in blocked:
        return "top_full_aux_ok"      # 主视角（原顶视）被挡、辅助视角仍可用
    if blocked:
        return "side_blocked"
    return "none"


def simulate(cfg: SimConfig):
    """跑一次仿真。返回 dict(frames, observations, annotations, truth, config)。"""
    rng = np.random.default_rng(cfg.seed)
    dt_s = 1.0 / cfg.fps
    w, h = cfg.image_size
    cam_ids = sorted(cfg.H_true)
    primary_cam = getattr(cfg, "primary_camera", "C1")
    H_img = {c: _H_inv(cfg.H_true[c]) for c in cam_ids}

    frames = {c: [] for c in cam_ids}
    observations = {c: [] for c in cam_ids}
    annotations = []
    truth = []                     # [(frame, droplet, x, y)]
    frame_obs_count = {}           # (cam, frame) -> 该帧已产观测数

    for f in range(cfg.n_frames):
        t_s = f * dt_s
        t_ns = T0_NS + int(f * dt_s * 1e9)
        cam_blocked = {c: any(a <= f <= b for a, b in cfg.occlusion.get(c, []))
                       for c in cam_ids}

        # --- 帧记录（每相机一帧；该路被"整体遮挡"仍有图像，只是看不见液滴）---
        for c in cam_ids:
            j = int(rng.normal(0, cfg.cam_jitter_ns))
            pkt = {
                "session_id": cfg.session_id, "camera_id": c,
                "frame_index": f, "image_width": w, "image_height": h,
                "timestamp_ns": t_ns + cfg.cam_offset_ns.get(c, 0) + j,
                "timestamp_source": "host_receive",
                "host_receive_ns": t_ns + cfg.cam_offset_ns.get(c, 0) + j,
                "device_serial": f"SIM{c}", "pixel_format": "BGR8",
                "image_path": f"data/raw/{cfg.session_id}/{c}/{f:06d}.png",
                "valid": True, "invalid_reason": None,
                "kind": "frame", "schema_version": SCHEMA_VERSION,
            }
            frames[c].append(pkt)

        # --- 观测 ---
        occ_state = _occlusion_state(cam_blocked, primary_camera=primary_cam)
        for d in cfg.droplets:
            x, y = _pos_at(d, t_s)
            truth.append({"frame_index": f, "droplet": d.name,
                          "t_s": t_s, "x_mm": x, "y_mm": y})
            for c in cam_ids:
                if cam_blocked[c]:
                    continue                     # 该路整体被挡
                if rng.random() < cfg.miss_prob.get(c, 0.0):
                    continue                     # 随机漏检
                # 投影到图像做截断判断（只判断几何，不产图像）
                px = _apply(H_img[c], [(x, y)])[0]
                if not (-50 <= px[0] < w + 50 and -50 <= px[1] < h + 50):
                    continue                     # 出视场
                truncated = bool(px[0] < 5 or px[1] < 5
                                 or px[0] > w - 5 or px[1] > h - 5)
                sig = cfg.det_noise_mm.get(c, 0.05) * (3.0 if truncated else 1.0)
                noise = rng.normal(0, sig, 2)
                # 截断观测的更大误差必须写进协方差（schema：误差按截断处理），
                # 融合的门控与权重据此适配；只放大噪声不放大会造成慢性门失配
                cov = np.array(cfg.cov_mm2[c], dtype=np.float64) \
                    * (9.0 if truncated else 1.0)
                n = frame_obs_count.get((c, f), 0) + 1
                frame_obs_count[(c, f)] = n
                observations[c].append({
                    "obs_id": f"{c}:{f:06d}:obs{n:03d}",
                    "session_id": cfg.session_id, "camera_id": c,
                    "frame_index": f, "region": d.region,
                    "validity": "truncated" if truncated else "full",
                    "detector_version": cfg.detector_version,
                    "local_track_id": d.name,    # 仿真专用：真身份便于对齐
                    "chip_xy_mm": [float(x + noise[0]), float(y + noise[1])],
                    "cov_mm2": [list(r) for r in cov],
                    "quality": float(0.9 if not truncated else 0.55),
                    "quality_basis": {"sim": "gaussian_noise",
                                      "truncated": truncated},
                    "calibration_id": f"cal_{c}_sim",
                })

        # --- 会话级可见性标注（独立"见证"= 仿真真值，仅限管线自测）---
        annotations.append({
            "session_id": cfg.session_id, "camera_id": "*",
            "frame_index": f, "label_state": "confirmed",
            "annotator": "simulator", "annotated_at": "2026-10-31T00:00:00",
            "region": (cfg.droplets[0].region
                       if len({d.region for d in cfg.droplets}) == 1
                       else "unknown"),
            "occlusion": occ_state,
            "motion": "moving", "target_key": None,
            "ref_xy_mm": None, "ref_source": "none",
            "visible_cameras": [c for c in cam_ids if not cam_blocked[c]],
            "occluded_cameras": [c for c in cam_ids if cam_blocked[c]],
            "notes": "sim-only",
        })
        # --- 逐液滴位置真值标注（coverage 指标的分母/参照）---
        for d in cfg.droplets:
            x, y = _pos_at(d, t_s)
            annotations.append({
                "session_id": cfg.session_id, "camera_id": "*",
                "frame_index": f, "label_state": "confirmed",
                "annotator": "simulator", "annotated_at": "2026-10-31T00:00:00",
                "region": d.region, "occlusion": occ_state, "motion": "moving",
                "target_key": d.name,
                "ref_xy_mm": [float(x), float(y)],
                "ref_source": "manual_known",
                "ref_uncertainty_mm": 0.0,
                "identity_ref": None,   # 由演示脚本映射为融合 track_id
                "visible_cameras": [c for c in cam_ids if not cam_blocked[c]],
                "occluded_cameras": [c for c in cam_ids if cam_blocked[c]],
                "notes": "sim-only：真值来自仿真器，不得当实验数据",
            })

    # 帧记录补 kind/schema（上面手写了帧，observation/annotation 也补全）
    for c in cam_ids:
        for pkt in frames[c]:
            pkt.setdefault("kind", "frame")
            pkt.setdefault("schema_version", "0.1.0")
    for o_list in observations.values():
        for o in o_list:
            o.setdefault("bbox_px", None)
            o.setdefault("mask_path", None)
            o.setdefault("area_px", None)
            o.setdefault("electrode_rc", None)
            o.setdefault("local_track_id", None)
            o.setdefault("kind", "observation")
            o.setdefault("schema_version", SCHEMA_VERSION)
    for a in annotations:
        a.setdefault("identity_ref", None)
        a.setdefault("event", None)
        a.setdefault("kind", "annotation")
        a.setdefault("schema_version", SCHEMA_VERSION)

    return {
        "session_id": cfg.session_id,
        "frames": frames,
        "observations": observations,
        "annotations": annotations,
        "truth": truth,
        "occlusion_states": sorted({a["occlusion"] for a in annotations
                                    if a["target_key"] is None}),
        "config_echo": {
            "fps": cfg.fps, "n_frames": cfg.n_frames,
            "occlusion": {k: list(map(list, v))
                          for k, v in cfg.occlusion.items()},
            "miss_prob": dict(cfg.miss_prob),
            "det_noise_mm": dict(cfg.det_noise_mm),
        },
    }
