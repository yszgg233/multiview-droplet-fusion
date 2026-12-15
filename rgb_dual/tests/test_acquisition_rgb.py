import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvf.api import Acquisition  # noqa: E402
from mvf.rgb_camera import CameraConfig  # noqa: E402
from mvf.schema import read_jsonl  # noqa: E402


class FakeRGBCamera:
    def __init__(self, config, start_ok=True):
        self.config = config
        self.start_ok = start_ok
        self.stop_calls = 0
        self.close_calls = 0
        self.frame = None

    def open(self):
        return True

    def start(self):
        if self.start_ok:
            self.frame = {
                "frame_seq": 1,
                "host_receive_ns": 1_000_000_000,
                "bgr": np.zeros((8, 8, 3), np.uint8),
                "width": 8,
                "height": 8,
            }
        return self.start_ok

    def latest(self):
        return self.frame

    def stop(self):
        self.stop_calls += 1

    def close(self):
        self.close_calls += 1

    def actual_info(self):
        return {
            "requested": self.config.request,
            "actual": {"width": 8, "height": 8},
            "backend": "fake",
            "timestamp_source": "host_receive",
        }


def config_c1():
    return CameraConfig("C1", 0, "environment", "fixed",
                        {"width": 8, "height": 8, "fps": 15.0, "fourcc": "MJPG"})


def config_c2():
    return CameraConfig("C2", 1, "end_effector", "robot_end_effector",
                        {"width": 8, "height": 8, "fps": 15.0, "fourcc": "MJPG"},
                        pose={"frame": "pytest_fake", "position_mm": [0, 0, 0]})


def test_second_camera_failure_closes_current_and_previous(tmp_path):
    made = []

    def factory(config):
        camera = FakeRGBCamera(config, start_ok=len(made) == 0)
        made.append(camera)
        return camera

    acq = Acquisition([config_c1(), config_c2()], tmp_path, camera_factory=factory)
    result = acq.start()
    assert result["ok"] is False
    assert len(made) == 2
    assert all(camera.close_calls == 1 for camera in made)
    assert list(tmp_path.iterdir()) == []


def start_one_frame_session(tmp_path):
    made = []

    def factory(config):
        camera = FakeRGBCamera(config)
        made.append(camera)
        return camera

    acq = Acquisition([config_c1(), config_c2()], tmp_path, camera_factory=factory)
    start_info = acq.start()
    assert start_info["ok"], start_info.get("error")
    deadline = time.monotonic() + 2.0
    expected = {"C1": 1, "C2": 1}
    while acq.snapshot()["counts"] != expected and time.monotonic() < deadline:
        assert not acq.snapshot()["errors"]
        time.sleep(0.005)
    assert acq.snapshot()["counts"] == expected, acq.snapshot()
    return acq, made, start_info


def test_two_cameras_write_readable_png_and_schema_packets(tmp_path):
    acq, _made, start_info = start_one_frame_session(tmp_path)
    stopped = acq.stop()
    assert stopped["ok"], stopped["errors"]
    assert stopped["counts"] == {"C1": 1, "C2": 1}
    session_dir = Path(start_info["session_dir"])
    packets = read_jsonl(session_dir / "index.jsonl")
    assert len(packets) == 2
    for camera_id in ("C1", "C2"):
        packet = next(p for p in packets if p.camera_id == camera_id)
        assert packet.pixel_format == "BGR8"
        assert packet.timestamp_ns == packet.host_receive_ns
        image_path = session_dir / packet.image_path
        encoded = np.fromfile(str(image_path), dtype=np.uint8)
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.shape == (8, 8, 3)
    meta = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    assert meta["time_sync"]["device_timestamp_used"] is False
    assert all(c["timestamp_source"] == "host_receive" for c in meta["cameras"])
    c2_meta = next(c for c in meta["cameras"] if c["camera_id"] == "C2")
    assert c2_meta["pose"] == config_c2().pose


def test_frame_indices_are_monotonic_for_each_camera(tmp_path):
    class TwoFrameRGBCamera(FakeRGBCamera):
        def __init__(self, config):
            super().__init__(config)
            self.latest_calls = 0

        def latest(self):
            if self.frame is None:
                return None
            self.latest_calls += 1
            frame = dict(self.frame)
            frame["frame_seq"] = min(self.latest_calls, 2)
            return frame

    acq = Acquisition([config_c1(), config_c2()], tmp_path,
                      camera_factory=TwoFrameRGBCamera)
    start_info = acq.start()
    assert start_info["ok"], start_info.get("error")
    deadline = time.monotonic() + 2.0
    expected = {"C1": 2, "C2": 2}
    while acq.snapshot()["counts"] != expected and time.monotonic() < deadline:
        assert not acq.snapshot()["errors"]
        time.sleep(0.005)
    assert acq.stop()["ok"]
    packets = read_jsonl(Path(start_info["session_dir"]) / "index.jsonl")
    for camera_id in ("C1", "C2"):
        indices = [p.frame_index for p in packets if p.camera_id == camera_id]
        assert indices == [0, 1]


def test_duplicate_index_is_rejected_before_opening(tmp_path):
    made = []

    def factory(config):
        camera = FakeRGBCamera(config)
        made.append(camera)
        return camera

    duplicate = CameraConfig("C2", 0, "end_effector", "robot_end_effector",
                             dict(config_c2().request))
    acq = Acquisition([config_c1(), duplicate], tmp_path, camera_factory=factory)
    result = acq.start()
    assert result["ok"] is False
    assert "重复" in result["error"] and "0" in result["error"]
    assert made == []
    assert list(tmp_path.iterdir()) == []


def test_invalid_camera_id_and_role_are_rejected_before_opening(tmp_path):
    cases = [
        (CameraConfig("C9", 2, "environment", "fixed", {}), "相机"),
        (CameraConfig("C1", 0, "invalid_role", "fixed", {}), "角色"),
    ]
    for bad_config, message in cases:
        made = []

        def factory(config):
            camera = FakeRGBCamera(config)
            made.append(camera)
            return camera

        acq = Acquisition([bad_config, config_c2()], tmp_path, camera_factory=factory)
        result = acq.start()
        assert result["ok"] is False and message in result["error"]
        assert made == []
    assert list(tmp_path.iterdir()) == []


def test_png_encode_failure_is_reported_and_closes_cameras(tmp_path, monkeypatch):
    monkeypatch.setattr(cv2, "imencode", lambda extension, image: (False, None))
    made = []

    def factory(config):
        camera = FakeRGBCamera(config)
        made.append(camera)
        return camera

    acq = Acquisition([config_c1(), config_c2()], tmp_path, camera_factory=factory)
    assert acq.start()["ok"]
    deadline = time.monotonic() + 2.0
    while not acq.snapshot()["errors"] and time.monotonic() < deadline:
        time.sleep(0.005)
    stopped = acq.stop()
    assert stopped["ok"] is False
    assert stopped["running"] is False
    assert stopped["counts"] == {"C1": 0, "C2": 0}
    assert any("PNG" in error or "写盘" in error for error in stopped["errors"])
    assert all(camera.close_calls == 1 for camera in made)


def test_acquisition_stop_is_idempotent(tmp_path):
    acq, made, _start_info = start_one_frame_session(tmp_path)
    first = acq.stop()
    second = acq.stop()
    assert first["ok"] and second["ok"]
    assert second["running"] is False
    assert all(camera.stop_calls == 1 for camera in made)
    assert all(camera.close_calls == 1 for camera in made)
