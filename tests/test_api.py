# -*- coding: utf-8 -*-
"""mvf.api 回归测试（评审整改配套）：闭环验证"检测→融合"链与产物 schema 契约。

上一轮评审指出 tests/ 没有 api 层用例，P0-2/P0-3 因此漏网——本文件补上。
策略：run_detection 用真实模型 + 仿真会话的小 PNG 帧（不判定检出数，
只验管线不崩、产物可读）；融合链用构造的 schema 合法观测验证端到端。
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import mvf.api as api  # noqa: E402
from mvf.schema import Observation, read_jsonl  # noqa: E402

REAL_ROOT = api.PROJECT_ROOT
MODEL = REAL_ROOT / "models" / "yolo11n_lm_drop.onnx"


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    """把 api.PROJECT_ROOT 重定向到 tmp（评审整改：测试不得污染真实
    data/ 与 data/calibration），models/ 复制过去供 run_detection 使用。"""
    root = tmp_path_factory.mktemp("sandbox")
    import shutil
    # models/ 不随仓库分发（检测权重需用户自备）；存在时才复制到沙箱。
    if (REAL_ROOT / "models").is_dir():
        shutil.copytree(REAL_ROOT / "models", root / "models")
    (root / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (root / "data" / "calibration").mkdir(parents=True, exist_ok=True)
    old = api.PROJECT_ROOT
    api.PROJECT_ROOT = root
    yield root
    api.PROJECT_ROOT = old


@pytest.fixture(scope="module")
def sim_session(sandbox, tmp_path_factory):
    """生成一个带 PNG 帧的仿真会话（复用 scripts/run_sim_demo 的构造）。"""
    from mvf.fusion import FusionConfig
    from mvf.schema import (AnnotationRecord, CameraRecord, FramePacket,
                            Observation, SessionMeta, write_jsonl)
    from mvf.simulate import SimDroplet, default_two_cam_config, simulate

    import cv2

    sid = "20261101_s98_apitest"
    out_dir = sandbox / "data" / "raw" / sid
    cfg = default_two_cam_config(
        session_id=sid,
        occlusion={"C3": [(40, 69)], "C5": [(70, 89)]},
        droplets=[SimDroplet("D1", "open", [(0, 4, 8), (10, 28, 8)])],
        n_frames=12)
    res = simulate(cfg)
    meta = SessionMeta(
        session_id=sid, date="2026-11-01",
        cameras=[CameraRecord(camera_id=c, role="droplet_observation",
                              mount="fixed", model="SIM", fps=15.0,
                              timestamp_source="host_receive")
                 for c in sorted(res["frames"])],
        time_sync={"method": "software"})
    out_dir.mkdir(parents=True)
    (out_dir / "session.json").write_text(
        json.dumps(meta.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    truth_by_frame = {}
    for t in res["truth"]:
        truth_by_frame.setdefault(t["frame_index"], []).append(t)
    from mvf.geometry import invert_H, apply_H
    for c in sorted(res["frames"]):
        H_img = invert_H(cfg.H_true[c])
        (out_dir / c).mkdir()
        for pkt in res["frames"][c]:
            fi = pkt["frame_index"]
            img = np.full((48, 64, 3), 20, np.uint8)
            for t in truth_by_frame.get(fi, []):
                px = apply_H(H_img, [(t["x_mm"], t["y_mm"])])[0]
                if 0 <= px[0] < 64 and 0 <= px[1] < 48:
                    cv2.circle(img, (int(px[0]), int(px[1])), 4, (210, 210, 210), -1)
            rel = Path("data/raw", sid, c, f"{fi:06d}.png").as_posix()
            ok, buf = cv2.imencode(".png", img)
            buf.tofile(str(out_dir / c / f"{fi:06d}.png"))
            pkt["image_path"] = rel
            pkt["pixel_format"] = "BGR8"
    frames = [p for c in sorted(res["frames"]) for p in res["frames"][c]]
    write_jsonl(out_dir / "index.jsonl", [FramePacket.from_dict(p) for p in frames])
    return {"dir": out_dir, "sid": sid, "res": res}


def test_list_sessions_and_info(sim_session):
    rep = api.list_sessions(sim_session["dir"].parent)
    assert rep["ok"] and any(s["session_id"] == sim_session["sid"]
                             for s in rep["sessions"])


def test_analyze_offsets_report(sim_session):
    rep = api.analyze_offsets(sim_session["dir"])
    assert rep["ok"]
    assert rep["report"]["session_id"] == sim_session["sid"]
    assert rep["verdicts"]


@pytest.mark.skipif(not MODEL.is_file(),
                    reason="模型文件缺失（检测权重不随仓库分发）")
def test_run_detection_without_calib_writes_debug(sim_session):
    """无标定 → detector_debug.jsonl（不是 observations.jsonl，评审 P1-4/P0-3）。"""
    rep = api.run_detection(str(sim_session["dir"]), "C3", conf=0.0, max_frames=2)
    assert rep["ok"] and rep["schema_valid"] is False
    f = Path(rep["file"])
    assert f.name == "detector_debug.jsonl"
    # data/processed 跨测试运行持久：先清残留再断言"未产出"
    (f.parent / "observations.jsonl").unlink(missing_ok=True)
    rep2 = api.run_detection(sim_session["dir"], "C3", conf=0.0, max_frames=2)
    assert not (Path(rep2["file"]).parent / "observations.jsonl").exists()
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)          # 调试记录是普通 JSON，不声称 schema
            assert "kind" not in d


@pytest.mark.skipif(not MODEL.is_file(), reason="模型文件缺失")
def test_run_detection_with_calib_writes_valid_observations(sim_session, tmp_path):
    """带标定 → observations.jsonl 必须能被 schema read_jsonl 读回（评审 P0-3）。"""
    # 用仿真真值造一份合法 points.json（从图像反推）——直接用已知 H 构造
    from mvf.simulate import default_two_cam_config
    cfg = default_two_cam_config()
    from mvf.geometry import apply_H
    img_pts, chip_pts = [], []
    rng = np.random.default_rng(0)
    for _ in range(15):
        chip = [rng.uniform(2, 30), rng.uniform(2, 30)]
        px = apply_H(np.linalg.inv(np.asarray(cfg.H_true["C3"])), [chip])[0]
        img_pts.append([float(px[0]), float(px[1])])
        chip_pts.append([float(chip[0]), float(chip[1])])
    points = {"camera_id": "C3", "image_width": 2592, "image_height": 1944,
              "image_points": img_pts, "chip_points_mm": chip_pts,
              "operator": "test", "n_holdout": 3}
    pfile = tmp_path / "points.json"
    pfile.write_text(json.dumps(points), encoding="utf-8")
    fit = api.fit_calibration(pfile)
    assert fit["ok"], fit.get("diagnostics")
    calib_id = fit["calib_id"]

    rep = api.run_detection(str(sim_session["dir"]), "C3", conf=0.0, max_frames=2,
                            calib_id=calib_id)
    assert rep["ok"] and rep["schema_valid"] is True
    f = Path(rep["file"])
    assert f.name == "observations.jsonl"
    # schema 强校验：read_jsonl 全量读回无错（评审 P0-3 的回归点）
    recs = read_jsonl(f)
    assert len(recs) == rep["n_obs"]
    # 标定记录自身可读回（评审 P1-2 的回归点）
    from mvf.schema import CalibrationRecord
    payload = json.loads(calib_id and
                         (api.PROJECT_ROOT / "data" / "calibration" / calib_id
                          / "calib.json").read_text(encoding="utf-8"))
    CalibrationRecord.from_dict(payload["record"])


def test_fit_calibration_versioning(tmp_path):
    """同日重拟合不静默覆盖：版本号递增（评审 P2-7）。"""
    from mvf.geometry import apply_H, invert_H
    from mvf.simulate import default_two_cam_config
    cfg = default_two_cam_config()
    H_inv = np.linalg.inv(np.asarray(cfg.H_true["C3"]))
    img_pts, chip_pts = [], []
    rng = np.random.default_rng(1)
    for _ in range(12):
        chip = [rng.uniform(2, 30), rng.uniform(2, 30)]
        px = apply_H(H_inv, [chip])[0]
        img_pts.append([float(px[0]), float(px[1])])
        chip_pts.append([float(chip[0]), float(chip[1])])
    points = {"camera_id": "C5", "image_width": 2592, "image_height": 1944,
              "image_points": img_pts, "chip_points_mm": chip_pts,
              "operator": "test"}
    pfile = tmp_path / "points.json"
    pfile.write_text(json.dumps(points), encoding="utf-8")
    r1 = api.fit_calibration(pfile)
    r2 = api.fit_calibration(pfile)
    assert r1["ok"] and r2["ok"]
    assert r1["calib_id"] != r2["calib_id"]       # 版本递增，不覆盖


def test_fuse_session_rejects_debug_file(sim_session):
    """融合页捡到无标定调试文件 → 返回错误 dict 而非抛异常（评审 P0-3）。"""
    debug = (api.PROJECT_ROOT / "data" / "processed" / sim_session["sid"]
             / "C3" / "detector_debug.jsonl")
    rep = api.fuse_session(str(sim_session["dir"]), {"C3": debug})
    assert rep["ok"] is False and "error" in rep


def test_fuse_session_end_to_end(sim_session):
    """schema 合法观测 → 融合 → tracks.jsonl 可读回（主链回归）。"""
    sid = sim_session["sid"]
    obs_file = (api.PROJECT_ROOT / "data" / "processed" / sid / "C3"
                / "observations.jsonl")
    obs_file.parent.mkdir(parents=True, exist_ok=True)
    # 从仿真观测构造 schema 合法 Observation（用仿真自带 H 的标定 id 占位）
    write_jsonl_local = obs_file.open("w", encoding="utf-8", newline="\n")
    n = 0
    with write_jsonl_local as f:
        for o in sim_session["res"]["observations"]["C3"]:
            obs = Observation(
                obs_id=o["obs_id"], session_id=sid, camera_id="C3",
                frame_index=o["frame_index"], region="open",
                validity=o["validity"], detector_version="sim@test",
                chip_xy_mm=o["chip_xy_mm"], cov_mm2=o["cov_mm2"],
                quality=o["quality"], calibration_id="cal_C3_test")
            obs.validate()
            f.write(json.dumps(obs.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    assert n > 0
    rep = api.fuse_session(str(sim_session["dir"]), {"C3": obs_file})
    assert rep["ok"], rep.get("error")
    tracks = read_jsonl(rep["file"])
    assert tracks and all(t.KIND == "track" for t in tracks)


def test_acquisition_rejects_bad_camera_id():
    """serial_map 键校验（评审 P2-2）：非法相机 ID 返回错误 dict。"""
    acq = api.Acquisition({"C9": "DA123"})
    rep = acq.start()
    assert rep["ok"] is False and "C1..C6" in rep["error"]


def test_acquisition_without_sdk_returns_error_dict():
    """无 MVS 机器上 start 返回错误 dict 而非抛异常（api 契约）。"""
    from mvf.hik_camera import HAS_HIK
    if HAS_HIK:
        pytest.skip("本机有 MVS，跳过无 SDK 路径")
    acq = api.Acquisition({"C3": "DA123"})
    rep = acq.start()
    assert rep["ok"] is False and "MVS" in rep["error"]
