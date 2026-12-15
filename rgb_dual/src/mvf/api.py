# -*- coding: utf-8 -*-
"""mvf.api —— 统一 API 入口。

包含本地项目路径约定 (ProjectPaths)、双路 RGB 采集会话管理 (Acquisition) 及后续接口。
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from .fusion import FusionConfig, fuse_observations
from .geometry import (
    check_direction,
    error_summary,
    fit_H_chip_from_image,
    residuals,
    split_fit_check,
)
from .metrics import (
    DEFAULT_TARGET_OCCLUSIONS,
    _target_annotations,
    correct_measured_coverage,
    id_event_counts,
    longest_interruption_s,
    source_camera_fractions,
    state_truthfulness_violations,
)
from .perception import DropletDetector, detections_to_observations
from .replay import load_session, read_raw_frame
from .rgb_camera import CameraConfig, RGBCamera
from .schema import (
    CalibrationRecord,
    CameraRecord,
    FramePacket,
    Observation,
    SessionMeta,
    TrackState,
    read_jsonl,
    write_jsonl,
)


class ProjectPaths:
    """管理 rgb_dual 本地路径约定，隔离父项目与外部目录。"""

    def __init__(self, root: Path | str | None = None) -> None:
        if root is None:
            self.root = Path(__file__).resolve().parents[2]
        else:
            self.root = Path(root).resolve()

        self.raw = self.root / "data" / "raw"
        self.calibration = self.root / "data" / "calibration"
        self.processed = self.root / "data" / "processed"
        self.outputs = self.root / "outputs"

    def ensure_dirs(self) -> None:
        for p in (self.raw, self.calibration, self.processed, self.outputs):
            p.mkdir(parents=True, exist_ok=True)


class Acquisition:
    """多路 / 四路 RGB 相机会话采集管理器。"""

    VALID_CAMERAS = {
        "C1": {"roles": {"environment", "environment_nw", "fixed"}, "mounts": {"fixed"}},
        "C2": {"roles": {"end_effector", "environment", "environment_ne", "fixed"}, "mounts": {"robot_end_effector", "fixed"}},
        "C3": {"roles": {"environment", "environment_sw", "fixed"}, "mounts": {"fixed"}},
        "C4": {"roles": {"environment", "environment_se", "end_effector", "fixed"}, "mounts": {"fixed", "robot_end_effector"}},
    }

    def __init__(
        self,
        configs: list[CameraConfig],
        out_root: Path | str,
        camera_factory: Callable[[CameraConfig], Any] = RGBCamera,
    ) -> None:
        self.configs = configs
        self.out_root = Path(out_root)
        self.camera_factory = camera_factory

        self.session_id: str | None = None
        self.session_dir: Path | None = None
        self._cameras: list[Any] = []
        self._running = False
        self._stopped = False
        self._stop_event = threading.Event()
        self._writer_thread: threading.Thread | None = None
        self._index_file: Any = None
        self._lock = threading.RLock()
        self._counts: dict[str, int] = {c.camera_id: 0 for c in configs}
        self._errors: list[str] = []

    def _validate_configs(self) -> str | None:
        if len(self.configs) < 2:
            return "相机配置至少需要 2 个相机"

        camera_ids = [c.camera_id for c in self.configs]
        if len(set(camera_ids)) != len(camera_ids):
            return f"相机 ID 重复: {camera_ids}"

        indices = [c.index for c in self.configs]
        if len(set(indices)) != len(indices):
            return f"相机设备索引重复: {indices}"

        for c in self.configs:
            if c.camera_id not in self.VALID_CAMERAS:
                return f"未知相机 ID: {c.camera_id}"
            expected = self.VALID_CAMERAS[c.camera_id]
            if c.role not in expected["roles"]:
                return f"相机 {c.camera_id} 角色无效: {c.role} (应为 {sorted(expected['roles'])})"
            if c.mount not in expected["mounts"]:
                return f"相机 {c.camera_id} 安装方式无效: {c.mount} (应为 {sorted(expected['mounts'])})"

        return None

    def start(self) -> dict[str, Any]:
        val_err = self._validate_configs()
        if val_err:
            return {"ok": False, "error": val_err}

        # 排序以确保按 C1, C2, C3, C4 顺序启动
        sorted_configs = sorted(self.configs, key=lambda c: c.camera_id)
        opened: list[Any] = []

        for cfg in sorted_configs:
            cam = self.camera_factory(cfg)
            opened.append(cam)
            if not cam.open():
                for c in opened:
                    c.close()
                return {"ok": False, "error": f"打开相机 {cfg.camera_id} (索引 {cfg.index}) 失败"}
            if not cam.start():
                for c in opened:
                    c.close()
                return {"ok": False, "error": f"启动相机 {cfg.camera_id} (索引 {cfg.index}) 失败"}

        self._cameras = opened

        # 确定会话 ID 并创建目录
        today = time.strftime("%Y%m%d")
        seq = 1
        self.out_root.mkdir(parents=True, exist_ok=True)
        while True:
            candidate_id = f"{today}_s{seq:02d}_rgb"
            candidate_dir = self.out_root / candidate_id
            if not candidate_dir.exists():
                self.session_id = candidate_id
                self.session_dir = candidate_dir
                self.session_dir.mkdir(exist_ok=False)
                break
            seq += 1

        for cfg in sorted_configs:
            (self.session_dir / cfg.camera_id).mkdir(exist_ok=True)

        # 构造 SessionMeta
        camera_records: list[CameraRecord] = []
        acq_configs: dict[str, Any] = {}
        for cfg, cam in zip(sorted_configs, opened):
            info = cam.actual_info()
            actual = info.get("actual", {})
            req = info.get("requested", {})
            w = actual.get("width") or req.get("width") or 0
            h = actual.get("height") or req.get("height") or 0
            fps = actual.get("fps") or req.get("fps") or 15.0
            camera_records.append(CameraRecord(
                camera_id=cfg.camera_id,
                role=cfg.role,
                mount=cfg.mount,
                model="OpenCV_RGB",
                image_width=int(w),
                image_height=int(h),
                fps=float(fps),
                timestamp_source="host_receive",
                pose=cfg.pose.copy() if isinstance(cfg.pose, dict) else cfg.pose,
            ))
            acq_configs[cfg.camera_id] = {
                "config": cfg.to_dict(),
                "actual_info": info,
            }

        meta = SessionMeta(
            session_id=self.session_id,
            date=time.strftime("%Y-%m-%d"),
            cameras=camera_records,
            time_sync={"method": "software", "device_timestamp_used": False},
        )
        meta.validate()
        (self.session_dir / "session.json").write_text(
            json.dumps(meta.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (self.session_dir / "acquisition_config.json").write_text(
            json.dumps(acq_configs, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        self._index_file = open(self.session_dir / "index.jsonl", "w", encoding="utf-8")
        self._running = True
        self._stopped = False
        self._stop_event.clear()
        self._counts = {c.config.camera_id: 0 for c in self._cameras}
        self._errors = []

        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            name=f"AcquisitionWriter-{self.session_id}",
            daemon=True,
        )
        self._writer_thread.start()

        return {
            "ok": True,
            "session_id": self.session_id,
            "session_dir": str(self.session_dir),
        }

    def _writer_loop(self) -> None:
        last_seqs: dict[str, int] = {c.config.camera_id: 0 for c in self._cameras}
        while not self._stop_event.is_set():
            has_new = False
            for cam in self._cameras:
                cam_id = cam.config.camera_id
                frame = cam.latest()
                if frame is not None and frame["frame_seq"] > last_seqs[cam_id]:
                    last_seqs[cam_id] = frame["frame_seq"]
                    has_new = True
                    try:
                        ok, buffer = cv2.imencode(".png", frame["bgr"])
                        if not ok or buffer is None:
                            raise OSError(f"{cam_id} PNG 编码失败")

                        with self._lock:
                            idx = self._counts[cam_id]
                            self._counts[cam_id] += 1

                        frame_path = self.session_dir / cam_id / f"{idx:06d}.png"
                        buffer.tofile(str(frame_path))

                        packet = FramePacket(
                            session_id=self.session_id,
                            camera_id=cam_id,
                            frame_index=idx,
                            image_width=frame["width"],
                            image_height=frame["height"],
                            timestamp_ns=frame["host_receive_ns"],
                            timestamp_source="host_receive",
                            host_receive_ns=frame["host_receive_ns"],
                            device_serial=None,
                            pixel_format="BGR8",
                            image_path=f"{cam_id}/{frame_path.name}",
                            valid=True,
                        )
                        packet.validate()
                        with self._lock:
                            if self._index_file and not self._index_file.closed:
                                self._index_file.write(
                                    json.dumps(packet.to_dict(), ensure_ascii=False) + "\n"
                                )
                                self._index_file.flush()
                    except Exception as e:
                        with self._lock:
                            self._errors.append(f"写盘异常: {e}")
                        self._stop_event.set()
                        break
            if not has_new:
                time.sleep(0.002)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            errs = list(self._errors)
            for cam in self._cameras:
                info = cam.actual_info()
                err = info.get("last_error")
                if err and err not in errs:
                    errs.append(err)
            counts = dict(self._counts)
            running = self._running
            sid = self.session_id
            sdir = str(self.session_dir) if self.session_dir else None

        return {
            "ok": len(errs) == 0,
            "running": running,
            "session_id": sid,
            "session_dir": sdir,
            "counts": counts,
            "errors": errs,
        }

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if self._stopped:
                snap = self.snapshot()
                snap["running"] = False
                snap["ok"] = len(snap["errors"]) == 0
                return snap
            self._stopped = True
            self._running = False
            self._stop_event.set()

        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=2.0)

        with self._lock:
            if self._index_file is not None and not self._index_file.closed:
                self._index_file.close()
                self._index_file = None

        for cam in self._cameras:
            cam.stop()
            cam.close()

        snap = self.snapshot()
        snap["running"] = False
        snap["ok"] = len(snap["errors"]) == 0
        return snap


# ---------------------------------------------------------------------------
# 标定拟合与加载
# ---------------------------------------------------------------------------
def fit_calibration(
    points_path: str | Path,
    paths: ProjectPaths | None = None,
) -> dict[str, Any]:
    """读取标定点集并拟合单应矩阵 H_chip_from_image。

    保存标定记录到 data/calibration/cal_<camera>_<date>_vNN/calib.json。
    """
    if paths is None:
        paths = ProjectPaths()

    p = Path(points_path)
    if not p.is_file():
        return {"ok": False, "error": f"标定点集文件不存在: {p}"}

    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        return {"ok": False, "error": f"解析标定点集 JSON 失败: {e}"}

    points_space = data.get("points_space")
    if points_space != "image_undistorted":
        return {
            "ok": False,
            "error": f"点集空间 points_space={points_space!r} 不合法；标定只允许使用去畸变点集 (image_undistorted)，原始畸变点必须先去畸变",
        }

    camera_id = data.get("camera_id")
    pose = data.get("pose")
    if camera_id in ("C2", "C4") and not pose:
        return {"ok": False, "error": f"移动相机 {camera_id} 标定必须提供采集时刻位姿 pose"}

    img_pts_raw = data.get("image_points")
    chip_pts_raw = data.get("chip_points_mm")
    if not img_pts_raw or not chip_pts_raw:
        return {"ok": False, "error": "image_points 与 chip_points_mm 不能为空"}

    try:
        img_pts = np.asarray(img_pts_raw, dtype=np.float64)
        chip_pts = np.asarray(chip_pts_raw, dtype=np.float64)
    except Exception as e:
        return {"ok": False, "error": f"点集数据格式不合法: {e}"}

    n_holdout = int(data.get("n_holdout", 0))

    try:
        if n_holdout > 0:
            rep = split_fit_check(img_pts, chip_pts, n_holdout=n_holdout)
            H = rep["H"]
            fit_diag = rep["fit"]
            check_diag = {**rep["check"], "units": "mm"}
            dir_diag = rep["direction"]
            independent_check = check_diag
            n_points_fit = len(img_pts) - n_holdout
        else:
            H = fit_H_chip_from_image(img_pts, chip_pts)
            res = residuals(H, img_pts, chip_pts)
            fit_diag = error_summary(res)
            dir_diag = check_direction(H, img_pts, chip_pts)
            independent_check = None
            n_points_fit = len(img_pts)
    except Exception as e:
        return {"ok": False, "error": f"标定拟合失败: {e}"}

    diagnostics: dict[str, Any] = {
        "fit": fit_diag,
        "direction": dir_diag,
    }
    if independent_check is not None:
        diagnostics["independent_check"] = independent_check

    if not dir_diag.get("ok"):
        return {
            "ok": False,
            "error": "单应矩阵方向自检失败（正向误差未显著优于反向，可能点集装反或拟合退化）",
            "diagnostics": diagnostics,
        }

    today = time.strftime("%Y%m%d")
    base = f"cal_{camera_id}_{today}"
    paths.calibration.mkdir(parents=True, exist_ok=True)
    v = 1
    while (paths.calibration / f"{base}_v{v:02d}").exists() or (paths.calibration / f"{base}_v{v}").exists():
        v += 1
    calib_id = f"{base}_v{v:02d}"

    rec = CalibrationRecord(
        calib_id=calib_id,
        camera_id=camera_id,
        calib_type="homography",
        mapping_from="image_undistorted",
        mapping_to="chip_plane",
        units_from="px",
        units_to="mm",
        image_width=int(data["image_width"]),
        image_height=int(data["image_height"]),
        reference_height_mm=float(data.get("reference_height_mm", 0.0)),
        date=time.strftime("%Y-%m-%d"),
        operator=str(data.get("operator", "unknown")),
        file="calib.json",
        rms=fit_diag.get("rms"),
        n_points=n_points_fit,
        max_residual=fit_diag.get("max"),
        pose=pose,
        independent_check=independent_check,
        software_version="0.1.0",
        notes=data.get("notes"),
    )

    try:
        rec.validate()
    except Exception as e:
        return {"ok": False, "error": f"标定记录不合法: {e}", "diagnostics": diagnostics}

    out_dir = paths.calibration / calib_id
    out_dir.mkdir(parents=True, exist_ok=False)
    calib_file = out_dir / "calib.json"
    payload = {
        "record": rec.to_dict(),
        "H_chip_from_image": [[float(val) for val in row] for row in H],
        "H_image_from_chip": None,
        "diagnostics": diagnostics,
    }
    calib_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "calib_id": calib_id,
        "file": str(calib_file),
        "diagnostics": diagnostics,
    }


def load_H(
    calib_id: str,
    paths: ProjectPaths | None = None,
) -> tuple[np.ndarray, CalibrationRecord]:
    """读取已保存的标定记录与单应矩阵 H_chip_from_image。"""
    if paths is None:
        paths = ProjectPaths()
    calib_file = paths.calibration / calib_id / "calib.json"
    if not calib_file.is_file():
        raise FileNotFoundError(f"标定文件不存在: {calib_file}")
    payload = json.loads(calib_file.read_text(encoding="utf-8"))
    H = np.asarray(payload["H_chip_from_image"], dtype=np.float64)
    record = CalibrationRecord.from_dict(payload["record"])
    return H, record


# ---------------------------------------------------------------------------
# 可配置检测基线
# ---------------------------------------------------------------------------
def run_detection(
    session_dir: str | Path,
    camera_id: str,
    model_path: str | Path | None = None,
    conf: float = 0.25,
    max_frames: int = 0,
    calib_id: str | None = None,
    paths: ProjectPaths | None = None,
    detector_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """对会话指定相机运行液滴检测。

    - 无标定: 输出 detector_debug.jsonl (schema_valid=False)
    - 有标定: 经 H 映射转为 chip_xy_mm，输出 observations.jsonl (schema_valid=True)
    """
    if paths is None:
        paths = ProjectPaths()

    if model_path is None:
        resolved_model = paths.root / "models" / "yolo11n_lm_drop.onnx"
        if not resolved_model.is_file():
            return {
                "ok": False,
                "error": f"默认模型文件不存在: {resolved_model}",
            }
    else:
        resolved_model = Path(model_path)
        if not resolved_model.is_file():
            return {
                "ok": False,
                "error": f"指定模型文件不存在: {resolved_model}（禁止回退默认模型）",
            }

    try:
        model_bytes = resolved_model.read_bytes()
        model_hash = hashlib.sha256(model_bytes).hexdigest()[:12]
    except Exception as e:
        return {"ok": False, "error": f"读取模型文件失败: {e}"}

    detector_version = f"{resolved_model.stem}@{model_hash}"

    factory = detector_factory if detector_factory is not None else DropletDetector
    try:
        det = factory(resolved_model, conf)
    except Exception as e:
        return {"ok": False, "error": f"检测器初始化失败: {e}"}

    session_path = Path(session_dir)
    try:
        session = load_session(session_path)
    except Exception as e:
        return {"ok": False, "error": f"会话加载失败: {e}"}

    if camera_id not in session.camera_ids:
        return {"ok": False, "error": f"相机 {camera_id} 不在会话中: {session.camera_ids}"}

    cam_meta = next((c for c in session.meta.cameras if c.camera_id == camera_id), None)
    if cam_meta is None:
        return {"ok": False, "error": f"相机 {camera_id} 不在会话元数据中"}

    H: np.ndarray | None = None
    if calib_id is not None:
        try:
            H, calib_record = load_H(calib_id, paths=paths)
        except Exception as e:
            return {"ok": False, "error": f"标定 {calib_id} 读取失败: {e}"}

        if calib_record.camera_id != camera_id:
            return {
                "ok": False,
                "error": f"标定相机 {calib_record.camera_id} 与待检测相机 {camera_id} 不匹配",
            }

        if cam_meta.image_width and calib_record.image_width != cam_meta.image_width:
            return {
                "ok": False,
                "error": f"标定图像宽度 {calib_record.image_width} 与会话图像宽度 {cam_meta.image_width} 不匹配",
            }
        if cam_meta.image_height and calib_record.image_height != cam_meta.image_height:
            return {
                "ok": False,
                "error": f"标定图像高度 {calib_record.image_height} 与会话图像高度 {cam_meta.image_height} 不匹配",
            }

        if camera_id == "C2":
            if calib_record.pose != cam_meta.pose:
                return {
                    "ok": False,
                    "error": f"C2 相机会话 pose ({cam_meta.pose}) 与标定 pose ({calib_record.pose}) 不一致",
                }

    frames = session.frames_of(camera_id)
    if max_frames and max_frames > 0:
        frames = frames[:max_frames]

    sid = session.meta.session_id
    out_dir = paths.processed / sid / camera_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if calib_id is None:
        out_file = out_dir / "detector_debug.jsonl"
        debug_rows = []
        for pkt in frames:
            img = read_raw_frame(pkt, session.session_dir)
            dets = det.detect(img)
            for i, (x0, y0, x1, y1, sc) in enumerate(dets):
                debug_rows.append({
                    "session_id": sid,
                    "camera_id": camera_id,
                    "frame_index": pkt.frame_index,
                    "detector_version": detector_version,
                    "bbox_px": [float(x0), float(y0), float(x1), float(y1)],
                    "score": float(sc),
                })

        with out_file.open("w", encoding="utf-8", newline="\n") as f:
            for row in debug_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        return {
            "ok": True,
            "schema_valid": False,
            "file": str(out_file),
            "count": len(debug_rows),
            "detector_version": detector_version,
        }
    else:
        out_file = out_dir / "observations.jsonl"
        observations: list[Observation] = []
        for pkt in frames:
            img = read_raw_frame(pkt, session.session_dir)
            dets = det.detect(img)
            obs_dicts = detections_to_observations(
                dets,
                session_id=sid,
                camera_id=camera_id,
                frame_index=pkt.frame_index,
                region="unknown",
                detector_version=detector_version,
                H_chip_from_image=H,
                calibration_id=calib_id,
                image_w=pkt.image_width,
                image_h=pkt.image_height,
            )
            for obs_d in obs_dicts:
                obs_d["kind"] = "observation"
                obs = Observation.from_dict(obs_d)
                obs.validate()
                observations.append(obs)

        write_jsonl(out_file, observations)

        return {
            "ok": True,
            "schema_valid": True,
            "file": str(out_file),
            "count": len(observations),
            "detector_version": detector_version,
        }


# ---------------------------------------------------------------------------
# 融合与状态评价
# ---------------------------------------------------------------------------
def fuse_session(
    session_dir: str | Path,
    observations_by_cam: dict[str, Any],
    anchor_camera: str = "C1",
    match_mode: str = "b4_fusion",
    annotations_path: str | Path | None = None,
    tol_mm: float | None = None,
    paths: ProjectPaths | None = None,
) -> dict[str, Any]:
    """把各相机 Observation 流融合为全局轨迹（TrackState JSONL + 指标）。

    - 若 annotations_path 非空，要求显式提供正的 tol_mm（缺失或 <= 0 返回 ok=False/error）；
    - 将 result.anchor_camera_id 写入返回 dict。
    """
    if paths is None:
        paths = ProjectPaths()

    if annotations_path is not None:
        if tol_mm is None or tol_mm <= 0:
            return {"ok": False, "error": "包含标注评价时必须提供正的 tol_mm 容差"}
        ann_path = Path(annotations_path)
        if not ann_path.is_file():
            return {"ok": False, "error": f"标注文件不存在: {ann_path}"}
        try:
            annotations = [a.to_dict() for a in read_jsonl(ann_path)]
        except Exception as e:
            return {"ok": False, "error": f"读取标注文件失败: {e}"}
    else:
        annotations = []

    try:
        s = load_session(session_dir)
    except Exception as e:
        return {"ok": False, "error": f"会话加载失败: {e}"}

    sid = s.meta.session_id
    obs_by_cam: dict[str, list[dict[str, Any]]] = {}
    for cam, src in observations_by_cam.items():
        if isinstance(src, (str, Path)):
            try:
                obs_by_cam[cam] = [o.to_dict() for o in read_jsonl(src)]
            except Exception as e:
                return {
                    "ok": False,
                    "error": f"{cam} 的观测文件不可读: {e}——确认是带标定产出的 observations.jsonl",
                }
        else:
            obs_by_cam[cam] = src

    usable = {
        c: [o for o in lst if o.get("chip_xy_mm") is not None]
        for c, lst in obs_by_cam.items()
    }
    usable = {c: lst for c, lst in usable.items() if lst}
    if not usable:
        return {"ok": False, "error": "没有任何带 chip_xy_mm 的观测——先做标定+检测"}

    if anchor_camera not in usable:
        return {"ok": False, "error": f"锚点相机 {anchor_camera} 没有带 chip_xy_mm 的有效观测"}

    pkt_by_cam = {c: [p.to_dict() for p in s.frames_of(c)] for c in usable}
    config = FusionConfig(match_mode=match_mode)

    try:
        result = fuse_observations(
            sid, usable, pkt_by_cam, cfg=config, anchor_cam=anchor_camera
        )
    except Exception as e:
        return {"ok": False, "error": f"融合执行失败: {e}"}

    out_path = paths.processed / sid / "tracks.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_path, [TrackState.from_dict(st) for st in result.states])

    # 锚点时间显式传给 evaluate_states
    anchor_frames = s.frames_of(anchor_camera)
    frame_times_ns = {p.frame_index: p.timestamp_ns for p in anchor_frames}
    metrics = evaluate_states(
        result.states, annotations, tol_mm=tol_mm, frame_times_ns=frame_times_ns
    )

    return {
        "ok": True,
        "session_id": sid,
        "anchor_camera_id": result.anchor_camera_id,
        "file": str(out_path),
        "n_states": len(result.states),
        "tracks": result.tracks,
        "warnings": result.warnings,
        "metrics": metrics,
    }


def evaluate_states(
    tracks: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    tol_mm: float | None = None,
    frame_times_ns: dict[int, int] | None = None,
) -> dict[str, Any]:
    """评估融合状态质量与接续核心指标。

    - 始终返回中断、事件和来源统计；
    - 没有 confirmed 的 all_blocked 标注时 truthfulness_violations=None；
    - 有可评价真值且给出 tol_mm 时 correct_measured_coverage 为指标 dict，否则为 None；
    - 两项均为 None 时 evaluation_status="not_evaluated"，仅部分可评价为 "partial"，均可评价为 "evaluated"。
    """
    confirmed_all_blocked = [
        a for a in annotations
        if a.get("camera_id") == "*" and a.get("occlusion") == "all_blocked" and a.get("label_state") == "confirmed"
    ]
    if not confirmed_all_blocked:
        truthfulness_violations = None
    else:
        truthfulness_violations = len(state_truthfulness_violations(tracks, annotations))

    targets = _target_annotations(annotations, DEFAULT_TARGET_OCCLUSIONS)
    if targets and tol_mm is not None and tol_mm > 0:
        cov_metric = correct_measured_coverage(
            tracks, annotations, tol_mm=tol_mm, frame_times_ns=frame_times_ns
        )
    else:
        cov_metric = None

    if truthfulness_violations is None and cov_metric is None:
        status = "not_evaluated"
    elif truthfulness_violations is not None and cov_metric is not None:
        status = "evaluated"
    else:
        status = "partial"

    return {
        "evaluation_status": status,
        "longest_interruption_s": longest_interruption_s(tracks),
        "events": id_event_counts(tracks),
        "source_fractions": source_camera_fractions(tracks),
        "truthfulness_violations": truthfulness_violations,
        "correct_measured_coverage": cov_metric,
    }
