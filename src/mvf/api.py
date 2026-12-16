# -*- coding: utf-8 -*-
"""mvf.api — 多视觉融合系统的高层 API（上位机与外部系统的唯一集成入口）。

设计目标（用户要求："便于以后将这个工作系统集成到其他系统当中"）：
- GUI（mvf.gui）只是本模块的一层薄皮；其他系统（机械臂上位机、流程脚本、
  单元测试）直接 import mvf.api 即可获得全部能力，不依赖任何 GUI；
- 所有函数返回纯 dict/list（可 json.dumps），不返回 Tk/相机对象；
- 数据产物一律走 schema 规范（session.json / index.jsonl / observations.jsonl /
  tracks.jsonl / calib.json），其他系统可以完全绕过本模块消费数据文件；
- 硬件不可用（无 MVS SDK/无相机）时函数返回明确的错误 dict 而不是抛异常，
  方便 GUI 与外部调用方统一处理。

线程模型：acquisition 会话内部有线程（相机取流），其余函数为阻塞式调用，
GUI 侧应放到工作线程。
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from mvf.metrics import (longest_interruption_s,  # noqa: F401
                         state_truthfulness_violations)
from mvf.schema import (CameraRecord, FramePacket, SessionMeta,  # noqa: F401
                        write_jsonl)

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # 项目根（src/mvf/ 的上两级）


# ---------------------------------------------------------------------------
# 设备
# ---------------------------------------------------------------------------
def list_devices():
    """枚举海康设备。返回 {"ok": bool, "devices": [dict], "error": str}。

    device dict 字段：index/transport/model/serial/user_name/ip。
    """
    from mvf.hik_camera import HAS_HIK, HikCamera
    if not HAS_HIK:
        return {"ok": False, "devices": [],
                "error": "MVS SDK 不可用（未安装或 MvImport 未找到）"}
    cam = HikCamera()
    devs = cam.enum_devices()
    return {"ok": True, "devices": devs, "error": cam.last_error or ""}


def probe_environment(out_name=None):
    """采集机环境探测（Step 0）：GPU/磁盘/Python/海康枚举，输出 JSON。

    返回 {"ok": bool, "report": dict, "file": 相对路径或 None}。
    """
    import shutil
    import subprocess
    report = {
        "python": sys_version(),
        "gpu": None, "disk_free_gb": {}, "hik_devices": [],
        "mvs_available": False,
    }
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                            "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=15)
        if r.returncode == 0 and r.stdout.strip():
            report["gpu"] = [line.strip() for line in r.stdout.strip().splitlines()]
    except Exception:
        report["gpu"] = None
    for drive in ("C", "D", "E"):
        try:
            usage = shutil.disk_usage(f"{drive}:\\")
            report["disk_free_gb"][drive] = round(usage.free / 2**30, 1)
        except Exception:
            pass
    devs = list_devices()
    report["mvs_available"] = devs["ok"]
    report["hik_devices"] = devs["devices"]
    if not devs["ok"]:
        report["hik_error"] = devs["error"]

    file_rel = None
    if out_name:
        out_dir = PROJECT_ROOT / "configs"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / out_name
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        file_rel = f"configs/{out_name}"
    return {"ok": True, "report": report, "file": file_rel}


def sys_version():
    import platform
    return f"{platform.python_version()} @ {platform.python_implementation()}"


# ---------------------------------------------------------------------------
# 采集（序列号绑定，先录后算）
# ---------------------------------------------------------------------------
class Acquisition:
    """一次多相机采集会话。用法（GUI 或外部系统一致）：

        acq = api.Acquisition({"C3": "DA1111", "C5": "DA2222"}, fps=15)
        acq.start()                  # 落盘 session.json/index.jsonl/原始帧
        ...
        info = acq.snapshot()        # 线程安全读进度
        acq.stop()                   # 收尾、回填 session.json

    会话 id 自动分配（YYYYMMDD_sNN_multi），输出 data/raw/<session_id>/。
    """

    def __init__(self, serial_map, fps=15.0, save_format="raw", out_root=None):
        self.serial_map = {str(k).upper(): str(v) for k, v in serial_map.items()}
        self.fps = float(fps)
        self.save_format = save_format
        self.out_root = Path(out_root) if out_root else PROJECT_ROOT / "data" / "raw"
        self.session_id = None
        self.session_dir = None
        self._cams = {}
        self._file = None
        self._counts = {}
        self._last_seq = {}
        self._last_devnum = {}
        self._dropped = {}
        self._t_start = None
        self._stop = False
        self._lock = threading.Lock()
        self._writer_thread = None
        self._errors = []

    # -- 生命周期 --
    def start(self):
        # 参数校验在前（不依赖 SDK，任何机器上行为一致）
        if not self.serial_map:
            return {"ok": False, "error": "未指定任何相机（serial_map 为空）"}
        bad = [c for c in self.serial_map
               if c not in ("C1", "C2", "C3", "C4", "C5", "C6")]
        if bad:
            return {"ok": False,
                    "error": f"相机 ID 必须是 C1..C6，收到 {bad}"}
        from mvf.hik_camera import HAS_HIK, HikCamera
        if not HAS_HIK:
            return {"ok": False, "error": "MVS SDK 不可用"}
        # 先开相机，全部成功后才建目录（失败不留垃圾目录）
        opened = {}
        for cam_id, serial in sorted(self.serial_map.items()):
            cam = HikCamera(max_fps=self.fps)
            if not cam.open_by_serial(serial):
                for c in opened.values():   # 关闭已打开的（self._cams 尚未赋值）
                    c.stop()
                    c.close()
                return {"ok": False,
                        "error": f"打开 {cam_id}(serial={serial}) 失败: {cam.last_error}"}
            info = cam.open_info()
            if info["serial"] != serial:
                for c in opened.values():
                    c.stop()
                    c.close()
                return {"ok": False,
                        "error": f"{cam_id} 打开后序列号不符: {info['serial']}"}
            if not cam.start():
                for c in opened.values():
                    c.stop()
                    c.close()
                return {"ok": False,
                        "error": f"{cam_id} StartGrabbing 失败: {cam.last_error}"}
            opened[cam_id] = cam

        base = self.out_root
        base.mkdir(parents=True, exist_ok=True)
        sid = None
        for n in range(1, 100):
            cand = time.strftime("%Y%m%d") + f"_s{n:02d}_multi"
            if not (base / cand).exists():
                sid = cand
                break
        if sid is None:
            for c in opened.values():
                c.stop()
                c.close()
            return {"ok": False, "error": "当日会话编号已用满 s01–s99"}
        self.session_id = sid
        self.session_dir = base / sid
        self.session_dir.mkdir(parents=False, exist_ok=False)
        self._cams = opened
        for cam_id in opened:
            self._counts[cam_id] = 0
            self._last_seq[cam_id] = 0
            self._last_devnum[cam_id] = None
            self._dropped[cam_id] = 0

        meta = SessionMeta(
            session_id=sid, date=time.strftime("%Y-%m-%d"),
            cameras=[CameraRecord(camera_id=c, role="droplet_observation",
                                  mount="fixed",
                                  model=self._cams[c].open_info()["model"] or "unknown",
                                  device_serial=self.serial_map[c], fps=self.fps,
                                  timestamp_source="host_receive")
                     for c in sorted(self._cams)],
            time_sync={"method": "software", "device_timestamp_used": False,
                       "note": "host_receive = 取帧线程 time.time_ns"},
            notes="由上位机/ mvf.api.Acquisition 采集",
        )
        meta.validate()                     # 落盘前强校验（评审 P2-2）
        (self.session_dir / "session.json").write_text(
            json.dumps(meta.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8")
        self._file = (self.session_dir / "index.jsonl").open(
            "w", encoding="utf-8", newline="\n")
        self._t_start = time.perf_counter()
        self._stop = False
        self._writer_thread = threading.Thread(
            target=self._writer_loop, daemon=True, name="mvf-acq-writer")
        self._writer_thread.start()
        return {"ok": True, "session_id": sid, "session_dir": str(self.session_dir)}

    def _writer_loop(self):
        from mvf.hik_camera import pixel_format_name
        from mvf.schema import FramePacket as FP
        import cv2
        # 路径口径：默认输出根用项目相对路径；自定义输出根用其绝对路径
        default_root = (PROJECT_ROOT / "data" / "raw").resolve()
        if self.out_root.resolve() == default_root:
            rel_base = Path("data/raw", self.session_id)
        else:
            rel_base = Path(self.out_root.resolve())
        frame_count = 0
        while not self._stop:
            for cam_id, cam in self._cams.items():
              try:                                   # 写盘异常不得静默杀线程（评审 P1-3）
                info = cam.latest_frame_info()
                if info is None or info["frame_seq"] == self._last_seq[cam_id]:
                    continue
                self._last_seq[cam_id] = info["frame_seq"]
                idx = self._counts[cam_id]
                devnum = info["device_frame_num"]
                if self._last_devnum[cam_id] is not None and devnum is not None:
                    gap = int(devnum) - int(self._last_devnum[cam_id])
                    if gap > 1:
                        self._dropped[cam_id] += gap - 1
                if devnum is not None:
                    self._last_devnum[cam_id] = int(devnum)
                ext = "bin" if self.save_format == "raw" else "png"
                cam_dir = self.session_dir / cam_id
                cam_dir.mkdir(exist_ok=True)
                fname = f"{idx:06d}.{ext}"
                rel = (rel_base / cam_id / fname).as_posix()
                if self.save_format == "raw":
                    (cam_dir / fname).write_bytes(info["raw"])
                else:
                    ok, buf = cv2.imencode(".png", info["bgr"])
                    if ok:
                        buf.tofile(str(cam_dir / fname))
                pkt = FP(
                    session_id=self.session_id, camera_id=cam_id,
                    frame_index=idx, image_width=info["width"],
                    image_height=info["height"],
                    timestamp_ns=info["host_receive_ns"],
                    timestamp_source="host_receive",
                    host_receive_ns=info["host_receive_ns"],
                    device_serial=self.serial_map[cam_id],
                    exposure_us=cam.get_float_value("ExposureTime"),
                    gain_db=cam.get_float_value("Gain"),
                    pixel_format=pixel_format_name(info["pixel_type"]),
                    image_path=rel, valid=True)
                try:
                    pkt.validate()
                    self._file.write(json.dumps(pkt.to_dict(), ensure_ascii=False) + "\n")
                except Exception as e:      # 校验失败不中断采集，记录后跳过
                    self._errors.append(f"{cam_id} f{idx}: {e}")
                self._counts[cam_id] = idx + 1
                frame_count += 1
                if frame_count % 150 == 0:  # 约 10s flush，崩溃不丢全部索引
                    self._file.flush()
              except Exception as e:
                self._errors.append(f"{cam_id} 写盘失败: {e}")
                with self._lock:
                    self._stop = True       # 停止循环；GUI 轮询 snapshot.running 会发现
                break
            time.sleep(0.002)

    def preview(self, cam_id):
        """取某路相机的最新预览帧（BGR ndarray 或 None）。采集运行中调用。"""
        cam = self._cams.get(cam_id)
        return None if cam is None else cam.latest_frame()

    def snapshot(self):
        """线程安全读进度（GUI 轮询用）。"""
        with self._lock:
            elapsed = (time.perf_counter() - self._t_start) if self._t_start else 0.0
            return {"ok": True, "running": bool(self._writer_thread
                                                and self._writer_thread.is_alive()
                                                and not self._stop),
                    "session_id": self.session_id,
                    "elapsed_s": round(elapsed, 1),
                    "frames": dict(self._counts),
                    "dropped": dict(self._dropped),
                    "errors": list(self._errors)[-20:]}

    def stop(self):
        self._stop = True
        if self._writer_thread is not None:
            self._writer_thread.join(timeout=3.0)
        self._close_all()
        if self._file is not None:
            self._file.close()
            self._file = None
        # 回填 session.json 尺寸
        if self.session_dir is not None:
            try:
                self._rewrite_meta_with_sizes()
            except Exception:
                pass
        return self.snapshot()

    def _close_all(self):
        # 快照迭代：writer 线程可能仍持有引用（评审 P2-10）
        for cam in list(self._cams.values()):
            try:
                cam.stop()
                cam.close()
            except Exception:
                pass
        self._cams = {}

    def _rewrite_meta_with_sizes(self):
        meta_path = self.session_dir / "session.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        sizes = {}
        with (self.session_dir / "index.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    sizes[d["camera_id"]] = (d["image_width"], d["image_height"])
        for rec in meta.get("cameras", []):
            if rec["camera_id"] in sizes:
                rec["image_width"], rec["image_height"] = sizes[rec["camera_id"]]
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                             encoding="utf-8")


def preview_frame(serial):
    """取某台相机的最新预览帧（GUI 轮询）。返回 {"ok", "bgr": ndarray|None}。"""
    from mvf.hik_camera import HAS_HIK, HikCamera
    if not HAS_HIK:
        return {"ok": False, "bgr": None, "error": "MVS SDK 不可用"}
    # 预览使用短生命周期相机代价高（独占打开），由调用方持有 HikCamera 实例；
    # 本函数仅用于单台快速看一眼。
    cam = HikCamera()
    if not cam.open_by_serial(serial):
        return {"ok": False, "bgr": None, "error": cam.last_error}
    cam.start()
    time.sleep(0.4)
    frame = cam.latest_frame()
    cam.stop()
    cam.close()
    return {"ok": frame is not None, "bgr": frame, "error": ""}


def list_sessions(out_root=None):
    """列出 data/raw 下的会话（供 GUI/外部系统选择）。"""
    root = Path(out_root) if out_root else PROJECT_ROOT / "data" / "raw"
    sessions = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if d.is_dir() and (d / "session.json").is_file():
                sessions.append(session_info(d))
    return {"ok": True, "sessions": sessions}


def session_info(session_dir):
    """读取会话概况。"""
    from mvf.replay import ReplayError, load_session
    d = Path(session_dir)
    try:
        s = load_session(d)
    except ValueError as e:                  # ReplayError/SchemaError/JSONDecode 同族
        return {"ok": False, "session_dir": str(d), "error": str(e)}
    except FileNotFoundError as e:
        return {"ok": False, "session_dir": str(d), "error": str(e)}
    return {
        "ok": True, "session_dir": str(d), "session_id": s.meta.session_id,
        "cameras": {c: len(s.frames_of(c)) for c in s.camera_ids},
        "notes": s.meta.notes,
    }


# ---------------------------------------------------------------------------
# 时间分析 / 覆盖表
# ---------------------------------------------------------------------------
def analyze_offsets(session_dir, max_dt_ms=200.0):
    """双路时钟偏移/抖动/丢帧报告（Step 4 判定）。"""
    from mvf.replay import load_session
    from mvf.timecheck import session_time_report
    s = load_session(session_dir)
    packets = {c: [p.to_dict() for p in s.frames_of(c)] for c in s.camera_ids}
    report = session_time_report(packets, max_dt_ms=max_dt_ms)
    report["session_id"] = s.meta.session_id
    fps = next((c.fps for c in s.meta.cameras if c.fps), 15.0)
    half = 1000.0 / fps / 2
    verdicts = {}
    for key, rep in report["pairwise_offset"].items():
        verdicts[key] = ("OK" if rep and abs(rep["offset_median_ms"]) < half
                         else "需评估硬件同步")
    return {"ok": True, "report": report, "verdicts": verdicts,
            "half_frame_ms": round(half, 1)}


def coverage_table(annotations_path):
    """条件覆盖表（Markdown）。"""
    import subprocess
    r = subprocess.run([sys_executable(), str(PROJECT_ROOT / "scripts" / "coverage_table.py"),
                        str(annotations_path)], capture_output=True, text=True,
                       cwd=str(PROJECT_ROOT))
    return {"ok": r.returncode == 0,
            "markdown": r.stdout or r.stderr}


def sys_executable():
    import sys
    return sys.executable


# ---------------------------------------------------------------------------
# 标定
# ---------------------------------------------------------------------------
def fit_calibration(points_json_path):
    """从 points.json 拟合单应标定（方向自检不过会拒绝）。返回结果 dict。"""
    from mvf.geometry import (check_direction, fit_H_chip_from_image,
                              residuals, split_fit_check)
    data = json.loads(Path(points_json_path).read_text(encoding="utf-8"))
    img_pts, chip_pts = data["image_points"], data["chip_points_mm"]
    n_hold = int(data.get("n_holdout", 0))
    diag = {"camera_id": data["camera_id"], "n_points": len(img_pts)}
    if n_hold > 0:
        rep = split_fit_check(img_pts, chip_pts, n_holdout=n_hold,
                              seed=int(data.get("seed", 0)))
        H = rep["H"]
        # 独立检查摘要补 units（schema 要求 n/median/units；评审 P1-2）
        diag["independent_check"] = {**rep["check"], "units": "mm"}
        diag["fit"] = rep["fit"]
        diag["direction"] = rep["direction"]
    else:
        H = fit_H_chip_from_image(img_pts, chip_pts)
        res = residuals(H, img_pts, chip_pts)
        diag["fit"] = {"n": len(img_pts),
                       "mean": float(res.mean()), "median": float(np.median(res)),
                       "rms": float(np.sqrt(float(np.mean(res ** 2))))}
        diag["direction"] = check_direction(H, img_pts, chip_pts)
    if not diag["direction"]["ok"]:
        return {"ok": False, "error": "方向自检未通过（点对应可能装反）",
                "diagnostics": diag}
    from datetime import date
    from mvf.schema import CalibrationRecord
    # 同日重拟合不静默覆盖：版本号递增（评审 P2-7）
    base = f"cal_{data['camera_id']}_{date.today().strftime('%Y%m%d')}"
    calib_root = PROJECT_ROOT / "data" / "calibration"
    v = 1
    while (calib_root / f"{base}_v{v}").exists():
        v += 1
    calib_id = f"{base}_v{v}"
    rec = CalibrationRecord(
        calib_id=calib_id, camera_id=data["camera_id"], calib_type="homography",
        mapping_from="image_undistorted", mapping_to="chip_plane",
        units_from="px", units_to="mm",
        image_width=int(data["image_width"]), image_height=int(data["image_height"]),
        reference_height_mm=float(data.get("reference_height_mm", 0.0)),
        date=date.today().isoformat(), operator=data.get("operator", "unknown"),
        n_points=len(img_pts) - n_hold,
        rms=diag["fit"].get("rms"),
        independent_check=diag.get("independent_check"),
        notes=data.get("notes", ""))
    try:
        rec.validate()                 # 落盘前强校验（评审 P1-2）
    except Exception as e:
        return {"ok": False, "error": f"标定记录不合法: {e}", "diagnostics": diag}
    out_dir = calib_root / calib_id
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "calib.json").write_text(json.dumps(
        {"record": rec.to_dict(),
         "H_chip_from_image": [[float(v) for v in row] for row in H],
         "H_image_from_chip": None, "diagnostics": diag},
        ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "calib_id": calib_id, "file": str(out_dir / "calib.json"),
            "diagnostics": diag}


def list_calibrations():
    """列出 data/calibration 下可用标定。"""
    root = PROJECT_ROOT / "data" / "calibration"
    items = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            f = d / "calib.json"
            if f.is_file():
                try:
                    payload = json.loads(f.read_text(encoding="utf-8"))
                    rec = payload["record"]
                    items.append({"calib_id": rec["calib_id"],
                                  "camera_id": rec["camera_id"],
                                  "date": rec["date"],
                                  "n_points": rec.get("n_points"),
                                  "rms": rec.get("rms")})
                except Exception:
                    continue
    return {"ok": True, "calibrations": items}


def load_H(calib_id):
    """读某个标定的 H_chip_from_image（融合/检测映射用）。"""
    f = PROJECT_ROOT / "data" / "calibration" / calib_id / "calib.json"
    payload = json.loads(f.read_text(encoding="utf-8"))
    return payload["H_chip_from_image"], payload["record"]


# ---------------------------------------------------------------------------
# 检测
# ---------------------------------------------------------------------------
def run_detection(session_dir, camera_id, conf=0.25, max_frames=0, calib_id=None,
                  model_path=None):
    """对会话某路跑液滴检测基线。

    有 calib_id → data/processed/<sid>/<cam>/observations.jsonl（schema 合法的
    Observation 流，可直接融合）；无 calib_id → 同目录 detector_debug.jsonl
    （像素框调试用，融合页不会捡取）。两种产物互不混用。
    """
    import cv2
    from mvf.geometry import apply_H
    from mvf.perception import DropletDetector, validity_of
    from mvf.replay import load_session, read_raw_frame
    from mvf.schema import Observation

    # model_path 可覆盖默认模型；相对路径按 PROJECT_ROOT 解析，绝对路径直通
    model = (Path(model_path) if model_path
             else PROJECT_ROOT / "models" / "yolo11n_lm_drop.onnx")
    try:
        det = DropletDetector(model, conf=conf)
    except Exception as e:
        return {"ok": False, "error": f"检测器初始化失败: {e}"}
    H = None
    if calib_id:
        try:
            H, _rec = load_H(calib_id)
        except Exception as e:
            return {"ok": False, "error": f"标定 {calib_id} 读取失败: {e}"}
    try:
        s = load_session(session_dir)
    except Exception as e:
        return {"ok": False, "error": f"会话加载失败: {e}"}
    if camera_id not in s.camera_ids:
        return {"ok": False, "error": f"相机 {camera_id} 不在会话中: {s.camera_ids}"}
    sid = s.meta.session_id
    fname = "observations.jsonl" if calib_id else "detector_debug.jsonl"
    out_path = (PROJECT_ROOT / "data" / "processed" / sid / camera_id / fname)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_obs, n_frames = 0, 0
    recs = []
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for pkt in s.frames_of(camera_id):
            if max_frames and n_frames >= max_frames:
                break
            img = read_raw_frame(pkt, s.session_dir)
            dets = det.detect(img)
            n_frames += 1
            centers = [[(d[0] + d[2]) / 2, (d[1] + d[3]) / 2] for d in dets]
            mapped = (apply_H(np.asarray(H), centers) if (H is not None and centers)
                      else None)
            for i, (x0, y0, x1, y1, sc) in enumerate(dets):
                # numpy float32 → Python float，否则 json.dumps 崩溃（评审 P0-2）
                box = [float(x0), float(y0), float(x1), float(y1)]
                validity = validity_of(box, pkt.image_width, pkt.image_height)
                if calib_id:
                    cx, cy = mapped[i]
                    obs = Observation(
                        obs_id=f"{camera_id}:{pkt.frame_index:06d}:obs{i + 1:03d}",
                        session_id=sid, camera_id=camera_id,
                        frame_index=pkt.frame_index, region="unknown",
                        validity=validity,
                        detector_version=f"yolo11n_lm_drop@{conf}",
                        bbox_px=box, area_px=float((x1 - x0) * (y1 - y0)),
                        chip_xy_mm=[float(cx), float(cy)],
                        quality=float(sc),
                        quality_basis={"detector_score": float(sc)},
                        calibration_id=calib_id)
                    obs.validate()
                    line = json.dumps(obs.to_dict(), ensure_ascii=False)
                else:
                    line = json.dumps({
                        "camera_id": camera_id, "frame_index": pkt.frame_index,
                        "obs_index": i, "score": float(sc), "bbox_px": box,
                        "detector_version": f"yolo11n_lm_drop@{conf}",
                    }, ensure_ascii=False)
                recs.append(line)
                f.write(line + "\n")
                n_obs += 1
            del img, dets, centers, mapped   # 大图及时释放
    _ = cv2                                   # cv2 仅为 read_raw_frame 间接依赖
    return {"ok": True, "file": str(out_path), "n_obs": n_obs,
            "n_frames": n_frames, "schema_valid": calib_id is not None,
            "sample": [json.loads(r) for r in recs[:5]]}


# ---------------------------------------------------------------------------
# 融合 + 指标
# ---------------------------------------------------------------------------
def fuse_session(session_dir, observations_by_cam):
    """把各相机 Observation 流融合为全局轨迹（TrackState JSONL + 指标）。

    observations_by_cam: {camera_id: 文件路径或 [obs dict]}——路径指向
    observations.jsonl。输出 data/processed/<sid>/tracks.jsonl。
    """
    from mvf.replay import load_session
    from mvf.schema import Observation, read_jsonl
    from mvf.fusion import FusionConfig, fuse_observations

    try:
        s = load_session(session_dir)
    except Exception as e:
        return {"ok": False, "error": f"会话加载失败: {e}"}
    sid = s.meta.session_id
    obs_by_cam = {}
    for cam, src in observations_by_cam.items():
        if isinstance(src, (str, Path)):
            try:
                obs_by_cam[cam] = [o.to_dict() for o in read_jsonl(src)]
            except Exception as e:
                # api 契约：错误返回 dict，不抛异常（评审 P0-3）
                return {"ok": False,
                        "error": f"{cam} 的观测文件不可读: {e}——"
                                 f"确认是带标定产出的 observations.jsonl"}
        else:
            obs_by_cam[cam] = src
    usable = {c: [o for o in lst if o.get("chip_xy_mm") is not None]
              for c, lst in obs_by_cam.items()}
    usable = {c: lst for c, lst in usable.items() if lst}
    if not usable:
        return {"ok": False, "error": "没有任何带 chip_xy_mm 的观测——先做标定+检测"}
    result = fuse_observations(sid, usable,
                               {c: [p.to_dict() for p in s.frames_of(c)]
                                for c in usable}, FusionConfig())
    out_path = (PROJECT_ROOT / "data" / "processed" / sid / "tracks.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from mvf.schema import TrackState
    write_jsonl(out_path, [TrackState.from_dict(st) for st in result.states])
    metrics = evaluate_states(result.states, [])
    return {"ok": True, "file": str(out_path), "n_states": len(result.states),
            "tracks": result.tracks, "warnings": result.warnings,
            "metrics": metrics}


def evaluate_states(tracks, annotations):
    """核心指标（coverage 需标注；此处先给无真值可算的子集）。"""
    from mvf.metrics import (id_event_counts, longest_interruption_s,
                             source_camera_fractions,
                             state_truthfulness_violations)
    return {
        "longest_interruption_s": longest_interruption_s(tracks),
        "events": id_event_counts(tracks),
        "source_fractions": source_camera_fractions(tracks),
        "truthfulness_violations": len(
            state_truthfulness_violations(tracks, annotations)),
    }


# ---------------------------------------------------------------------------
# 仿真演示（无硬件可跑全链）
# ---------------------------------------------------------------------------
def sim_demo(out_dir=None):
    """跑一次仿真端到端（生成→融合→指标），返回产物路径与指标摘要。"""
    import matplotlib
    matplotlib.use("Agg")
    from mvf.simulate import SimDroplet, default_two_cam_config, simulate
    from mvf.fusion import FusionConfig, fuse_observations

    sid = time.strftime("%Y%m%d") + "_s99_guidemo"
    cfg = default_two_cam_config(
        session_id=sid,
        occlusion={"C3": [(40, 89)], "C5": [(70, 89)]},
        droplets=[SimDroplet("D1", "open", [(0, 4, 8), (10, 28, 8)]),
                  SimDroplet("D2", "open", [(0, 4, 24), (10, 26, 20)])])
    res = simulate(cfg)
    result = fuse_observations(sid, res["observations"], res["frames"],
                               FusionConfig())
    out = Path(out_dir) if out_dir else (PROJECT_ROOT / "outputs" / "guidemo")
    out.mkdir(parents=True, exist_ok=True)
    from mvf.schema import TrackState
    write_jsonl(out / "tracks.jsonl",
                [TrackState.from_dict(st) for st in result.states])
    truth_by_frame = {}
    for t in res["truth"]:
        truth_by_frame.setdefault(t["frame_index"], []).append(t)
    import numpy as np
    errs = []
    for st in result.states:
        if st["status"] != "observed":
            continue
        cands = truth_by_frame.get(st["frame_index"], [])
        if not cands:
            continue
        # 最近真值液滴口径（演示指标；严格实验按标注身份对齐）
        errs.append(min(np.hypot(st["chip_xy_mm"][0] - c["x_mm"],
                                 st["chip_xy_mm"][1] - c["y_mm"])
                        for c in cands))
    return {"ok": True, "session_id": sid, "out_dir": str(out),
            "tracks": result.tracks,
            "err_median_mm": round(float(np.median(errs)), 3) if errs else None,
            "longest_interruption_s": round(
                longest_interruption_s(result.states), 2),
            "violations": len(state_truthfulness_violations(
                result.states, res["annotations"]))}
