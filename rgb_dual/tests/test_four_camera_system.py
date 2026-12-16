# -*- coding: utf-8 -*-
"""test_four_camera_system.py — 四目 RGB 视觉融合系统专项单测。

验证四视角（西北C1、东北C2、西南C3、东南C4）在配置、采集、写盘、时间对齐、
以及跨视角抗遮挡连续融合（多视角互补，遮挡不掉线）下的系统表现。
"""

import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvf.api import Acquisition, evaluate_states, fuse_session  # noqa: E402
from mvf.fusion import FusionConfig, fuse_observations  # noqa: E402
from mvf.replay import Session, sync_pairs, time_alignment_rows  # noqa: E402
from mvf.rgb_camera import CameraConfig  # noqa: E402
from mvf.schema import FramePacket, read_jsonl  # noqa: E402
from mvf.simulate import SimDroplet, default_four_cam_config, simulate  # noqa: E402


class FakeRGBCam:
    def __init__(self, config):
        self.config = config
        self.stop_calls = 0
        self.close_calls = 0
        self.seq = 0

    def open(self):
        return True

    def start(self):
        return True

    def latest(self):
        self.seq += 1
        return {
            "frame_seq": self.seq,
            "host_receive_ns": 1_000_000_000 + self.seq * 66_666_666,
            "bgr": np.full((12, 16, 3), 50 * self.config.index, np.uint8),
            "width": 16,
            "height": 12,
        }

    def stop(self):
        self.stop_calls += 1

    def close(self):
        self.close_calls += 1

    def actual_info(self):
        return {
            "requested": self.config.request,
            "actual": {"width": 16, "height": 12},
            "backend": "fake",
            "timestamp_source": "host_receive",
        }


def make_4cam_configs():
    return [
        CameraConfig("C1", 0, "environment", "fixed", {"width": 16, "height": 12, "fps": 15.0}),
        CameraConfig("C2", 1, "environment", "fixed", {"width": 16, "height": 12, "fps": 15.0}),
        CameraConfig("C3", 2, "environment", "fixed", {"width": 16, "height": 12, "fps": 15.0}),
        CameraConfig("C4", 3, "end_effector", "robot_end_effector", {"width": 16, "height": 12, "fps": 15.0},
                     pose={"frame": "robot_base", "position_mm": [100, 50, 150]}),
    ]


def test_four_camera_acquisition_and_file_structure(tmp_path):
    configs = make_4cam_configs()
    acq = Acquisition(configs, tmp_path, camera_factory=FakeRGBCam)
    start_info = acq.start()
    assert start_info["ok"], start_info.get("error")

    session_dir = Path(start_info["session_dir"])
    deadline = time.monotonic() + 2.0
    while not all(acq.snapshot()["counts"].get(c, 0) >= 1 for c in ("C1", "C2", "C3", "C4")) and time.monotonic() < deadline:
        time.sleep(0.01)

    res = acq.stop()
    assert res["ok"]
    assert all(res["counts"][c] >= 1 for c in ("C1", "C2", "C3", "C4"))

    # 验证四个子目录结构与文件存在性
    for c in ("C1", "C2", "C3", "C4"):
        c_dir = session_dir / c
        assert c_dir.is_dir()
        png_files = list(c_dir.glob("*.png"))
        assert len(png_files) >= 1
        img = cv2.imdecode(np.fromfile(str(png_files[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img is not None and img.shape == (12, 16, 3)

    # 验证 index.jsonl 包含 4 路相机的记录
    packets = read_jsonl(session_dir / "index.jsonl")
    cams_in_index = {p.camera_id for p in packets}
    assert cams_in_index == {"C1", "C2", "C3", "C4"}

    # 验证 session.json
    meta = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    assert len(meta["cameras"]) == 4
    assert [c["camera_id"] for c in meta["cameras"]] == ["C1", "C2", "C3", "C4"]


def test_four_camera_replay_and_alignment():
    def pkt(cam, idx, t_ns):
        return FramePacket(
            session_id="s4", camera_id=cam, frame_index=idx,
            image_width=16, image_height=12, timestamp_ns=t_ns,
            timestamp_source="host_receive", host_receive_ns=t_ns,
            pixel_format="BGR8", image_path=f"{cam}/{idx:06d}.png", valid=True,
        )

    t0 = 1_000_000_000
    packets = {
        "C1": [pkt("C1", 0, t0), pkt("C1", 1, t0 + 66_000_000)],
        "C2": [pkt("C2", 0, t0 + 2_000_000), pkt("C2", 1, t0 + 68_000_000)],
        "C3": [pkt("C3", 0, t0 - 1_000_000), pkt("C3", 1, t0 + 65_000_000)],
        "C4": [pkt("C4", 0, t0 + 3_000_000), pkt("C4", 1, t0 + 70_000_000)],
    }
    session = Session(session_dir=Path("fake"), meta=None, packets=packets)

    rows = time_alignment_rows(session, tol_ms=20.0, anchor_camera="C1")
    assert len(rows) == 2
    # 每一拍都包含了 4 路相机
    for r in rows:
        assert set(r["frames"].keys()) == {"C1", "C2", "C3", "C4"}
        assert all(r["frames"][c] is not None for c in ("C1", "C2", "C3", "C4"))
        assert set(r["delta_ms"].keys()) == {"C1", "C2", "C3", "C4"}

    assert abs(rows[0]["delta_ms"]["C2"] - 2.0) < 0.1
    assert abs(rows[0]["delta_ms"]["C3"] - (-1.0)) < 0.1
    assert abs(rows[0]["delta_ms"]["C4"] - 3.0) < 0.1

    assert abs(rows[1]["delta_ms"]["C2"] - 2.0) < 0.1
    assert abs(rows[1]["delta_ms"]["C3"] - (-1.0)) < 0.1
    assert abs(rows[1]["delta_ms"]["C4"] - 4.0) < 0.1


def test_four_camera_cross_occlusion_fusion_never_drops_tracking():
    """验证核心诉求：机械臂从各方位依次遮挡时，四视角互补保持 100% 连续实测观测，零丢失。"""
    # 模拟机械臂移动依次遮挡 C1, C2, C3, C4
    occlusion = {
        "C1": [(15, 35)],   # 西北被挡
        "C2": [(40, 60)],   # 东北被挡
        "C3": [(65, 85)],   # 西南被挡
        "C4": [(90, 110)],  # 东南被挡
    }
    droplets = [
        SimDroplet("D1", "open", [(0, 4, 8), (10, 28, 8)]),
    ]
    cfg = default_four_cam_config(
        session_id="20261109_s99_quadtest",
        n_frames=120,
        fps=15.0,
        occlusion=occlusion,
        droplets=droplets,
        seed=42,
    )
    sim_data = simulate(cfg)

    # 执行 B4 融合
    result = fuse_observations(
        cfg.session_id,
        sim_data["observations"],
        sim_data["frames"],
        cfg=FusionConfig(match_mode="b4_fusion"),
        anchor_cam="C1",
    )

    # 验证整条轨迹 ID 保持唯一 (G0001)
    assert set(result.tracks) == {"G0001"}

    # 验证关键点：因为任意时刻至少有 3 个视角可见，全过程状态全部为 observed！
    # 没有一帧进入 predicted 或 unknown，完全杜绝了双目被遮挡后丢失的痛点！
    states = [s for s in result.states if s["track_id"] == "G0001"]
    assert len(states) == 120
    for s in states:
        assert s["status"] == "observed", f"帧 {s['frame_index']} 意外状态: {s['status']}"
        assert len(s["source_obs_ids"]) >= 1

    # 验证遮挡时观测来源的真实性切换：
    # 帧 25（C1 被挡）：观测来源绝不包含 C1，但包含其余可用视角
    s_f25 = next(s for s in states if s["frame_index"] == 25)
    assert not any(obs.startswith("C1:") for obs in s_f25["source_obs_ids"])
    assert any(obs.startswith("C2:") or obs.startswith("C3:") or obs.startswith("C4:") for obs in s_f25["source_obs_ids"])

    # 帧 50（C2 被挡）：观测来源包含 C1, C3, C4，绝不包含 C2
    s_f50 = next(s for s in states if s["frame_index"] == 50)
    assert not any(obs.startswith("C2:") for obs in s_f50["source_obs_ids"])
    assert any(obs.startswith("C1:") for obs in s_f50["source_obs_ids"])


def test_four_camera_gui_preview_labels():
    # 只在 Tkinter 不可用/无显示环境时跳过；其他异常（真实回归）应让测试失败
    try:
        import tkinter
        from mvf.gui import HostApp
    except ImportError as e:
        pytest.skip(f"tkinter 不可用: {e}")
    try:
        app = HostApp()
    except tkinter.TclError as e:
        pytest.skip(f"无法创建 Tk 窗口（无显示环境）: {e}")
    assert tuple(app.preview_labels) == ("C1", "C2", "C3", "C4")
    assert app.acquisition is None
    app.close()
