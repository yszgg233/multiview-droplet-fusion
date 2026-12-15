# -*- coding: utf-8 -*-
"""OpenCV RGB 相机封装与设备探测。

提供单线程拥有权的 RGBCamera，确保只有取帧线程调用 VideoCapture.read()，
外部通过 latest() 读取最新帧的安全副本。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import sys
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np


@dataclass
class CameraConfig:
    camera_id: str
    index: int
    role: str
    mount: str
    request: dict[str, Any] = field(default_factory=dict)
    backend: str = "auto"
    pose: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "index": self.index,
            "role": self.role,
            "mount": self.mount,
            "request": dict(self.request),
            "backend": self.backend,
            "pose": self.pose.copy() if isinstance(self.pose, dict) else self.pose,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraConfig:
        return cls(
            camera_id=data["camera_id"],
            index=int(data["index"]),
            role=data.get("role", "environment"),
            mount=data.get("mount", "fixed"),
            request=dict(data.get("request", {})),
            backend=data.get("backend", "auto"),
            pose=data.get("pose"),
        )


def _decode_fourcc(val: float) -> str | None:
    if val <= 0:
        return None
    val_int = int(val)
    chars = []
    for i in range(4):
        c = (val_int >> (8 * i)) & 0xFF
        if 32 <= c <= 126:
            chars.append(chr(c))
        else:
            return None
    res = "".join(chars)
    return res if res else None


class RGBCamera:
    """OpenCV RGB 相机包装类。"""

    def __init__(
        self,
        config: CameraConfig,
        capture_factory: Callable[[int, str], Any] | None = None,
    ) -> None:
        self.config = config
        self._capture_factory = capture_factory
        self._cap: Any = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._last_error: str | None = None
        self._seq = 0
        self._actual: dict[str, Any] = {
            "width": None,
            "height": None,
            "fps": None,
            "fourcc": None,
        }
        self._actual_backend: str | None = None

    def _open_capture(self) -> Any:
        if self._capture_factory is not None:
            self._actual_backend = self.config.backend
            return self._capture_factory(self.config.index, self.config.backend)

        backend_str = (self.config.backend or "auto").lower()
        backend_map = {
            "dshow": cv2.CAP_DSHOW,
            "msmf": cv2.CAP_MSMF,
            "v4l2": cv2.CAP_V4L2,
            "any": cv2.CAP_ANY,
        }

        if backend_str == "auto":
            if sys.platform.startswith("win"):
                candidates = [("dshow", cv2.CAP_DSHOW), ("msmf", cv2.CAP_MSMF), ("any", cv2.CAP_ANY)]
            elif sys.platform.startswith("linux"):
                candidates = [("v4l2", cv2.CAP_V4L2), ("any", cv2.CAP_ANY)]
            else:
                candidates = [("any", cv2.CAP_ANY)]

            for name, api in candidates:
                cap = cv2.VideoCapture(self.config.index, api)
                if cap.isOpened():
                    self._actual_backend = name
                    return cap
                cap.release()
            self._actual_backend = "auto"
            return None
        else:
            api = backend_map.get(backend_str, cv2.CAP_ANY)
            cap = cv2.VideoCapture(self.config.index, api)
            self._actual_backend = backend_str
            return cap

    def open(self) -> bool:
        if self._cap is not None and self._cap.isOpened():
            return True

        self._cap = self._open_capture()
        if self._cap is None or not self._cap.isOpened():
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._last_error = f"无法打开相机索引 {self.config.index}"
            return False

        # 应用请求参数
        req = self.config.request or {}
        if "width" in req and req["width"] is not None:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, req["width"])
        if "height" in req and req["height"] is not None:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req["height"])
        if "fps" in req and req["fps"] is not None:
            self._cap.set(cv2.CAP_PROP_FPS, req["fps"])
        if "fourcc" in req and req["fourcc"] is not None:
            fourcc_val = req["fourcc"]
            if isinstance(fourcc_val, str) and len(fourcc_val) == 4:
                self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc_val))

        # 读取实际参数
        w = self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        h = self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        fourcc = self._cap.get(cv2.CAP_PROP_FOURCC)

        self._actual = {
            "width": int(w) if w > 0 else None,
            "height": int(h) if h > 0 else None,
            "fps": float(fps) if fps > 0 else None,
            "fourcc": _decode_fourcc(fourcc),
        }
        return True

    def start(self) -> bool:
        if self._cap is None or not self._cap.isOpened():
            return False

        if self._thread is not None and self._thread.is_alive():
            return True

        self._stop.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"RGBCamThread-{self.config.camera_id}",
            daemon=True,
        )
        self._thread.start()
        return True

    def _capture_loop(self) -> None:
        while not self._stop.is_set():
            if self._cap is None or not self._cap.isOpened():
                with self._lock:
                    self._last_error = f"相机 {self.config.camera_id} 设备未开启"
                break

            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                with self._lock:
                    self._last_error = f"相机 {self.config.camera_id} 读取帧失败"
                time.sleep(0.01)
                break

            host_receive_ns = time.time_ns()
            with self._lock:
                self._seq += 1
                self._latest = {
                    "frame_seq": self._seq,
                    "host_receive_ns": host_receive_ns,
                    "bgr": bgr.copy(),
                    "width": int(bgr.shape[1]),
                    "height": int(bgr.shape[0]),
                }

    def latest(self) -> dict[str, Any] | None:
        with self._lock:
            if self._latest is None:
                return None
            frame = dict(self._latest)
            frame["bgr"] = self._latest["bgr"].copy()
            return frame

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def close(self) -> None:
        self.stop()
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def actual_info(self) -> dict[str, Any]:
        with self._lock:
            last_err = self._last_error
        return {
            "camera_id": self.config.camera_id,
            "requested": dict(self.config.request) if self.config.request else {},
            "actual": dict(self._actual),
            "requested_backend": self.config.backend,
            "backend": self._actual_backend or self.config.backend,
            "timestamp_source": "host_receive",
            "last_error": last_err,
        }


def probe_cameras(
    indices: list[int],
    backend: str = "auto",
    capture_factory: Callable[[int, str], Any] | None = None,
) -> list[dict[str, Any]]:
    """探测指定索引的相机状态，探测后立即释放。"""
    rows: list[dict[str, Any]] = []
    for idx in indices:
        cfg = CameraConfig(
            camera_id=f"probe_{idx}",
            index=idx,
            role="probe",
            mount="probe",
            request={},
            backend=backend,
        )
        cam = RGBCamera(cfg, capture_factory=capture_factory)
        ok = cam.open()
        info = cam.actual_info()
        cam.close()
        rows.append({
            "index": idx,
            "ok": ok,
            "backend": info["backend"],
            "actual": info["actual"],
            "error": info["last_error"],
        })
    return rows
