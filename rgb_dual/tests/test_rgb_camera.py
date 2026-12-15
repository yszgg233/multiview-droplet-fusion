import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvf.rgb_camera import CameraConfig, RGBCamera, probe_cameras  # noqa: E402


class FakeCapture:
    def __init__(self, opened=True):
        self._opened = opened
        self.values = {3: 640, 4: 480, 5: 15.0, 6: 0.0}
        self.released = False
        self.release_calls = 0
        self.read_count = 0

    def isOpened(self):
        return self._opened

    def set(self, key, value):
        self.values[key] = value
        return True

    def get(self, key):
        return self.values.get(key, 0.0)

    def read(self):
        self.read_count += 1
        return True, np.full((480, 640, 3), self.read_count % 255, np.uint8)

    def release(self):
        self.release_calls += 1
        self.released = True
        self._opened = False


def config():
    return CameraConfig("C1", 0, "environment", "fixed",
                        {"width": 640, "height": 480, "fps": 15.0, "fourcc": "MJPG"})


def test_rgb_camera_returns_timestamped_bgr_and_closes():
    capture = FakeCapture()
    camera = RGBCamera(config(), capture_factory=lambda index, backend: capture)
    assert camera.open()
    assert camera.start()
    deadline = time.monotonic() + 1.0
    while camera.latest() is None and time.monotonic() < deadline:
        time.sleep(0.005)
    frame = camera.latest()
    assert frame is not None
    assert frame["frame_seq"] >= 1
    assert frame["host_receive_ns"] > 0
    assert frame["bgr"].shape == (480, 640, 3)
    assert frame["width"] == 640 and frame["height"] == 480
    camera.stop()
    camera.close()
    assert capture.released
    assert camera.actual_info()["timestamp_source"] == "host_receive"


def test_configured_backend_reaches_capture_factory():
    seen = {}
    capture = FakeCapture()

    def factory(index, backend):
        seen["index"] = index
        seen["backend"] = backend
        return capture

    configured = CameraConfig("C1", 0, "environment", "fixed", {}, backend="fake")
    camera = RGBCamera(configured, capture_factory=factory)
    assert camera.open()
    assert seen == {"index": 0, "backend": "fake"}
    assert camera.actual_info()["backend"] == "fake"
    camera.close()


def test_open_failure_does_not_start_thread():
    capture = FakeCapture(opened=False)
    camera = RGBCamera(config(), capture_factory=lambda index, backend: capture)
    assert camera.open() is False
    assert camera.start() is False
    assert camera._thread is None
    camera.close()
    assert capture.release_calls == 1


def test_stop_and_close_are_idempotent():
    capture = FakeCapture()
    camera = RGBCamera(config(), capture_factory=lambda index, backend: capture)
    assert camera.open() and camera.start()
    camera.stop()
    camera.stop()
    camera.close()
    camera.close()
    assert capture.release_calls == 1
    assert camera._thread is None or not camera._thread.is_alive()


def test_read_failure_is_visible_and_thread_stops():
    capture = FakeCapture()
    capture.read = lambda: (False, None)
    camera = RGBCamera(config(), capture_factory=lambda index, backend: capture)
    assert camera.open() and camera.start()
    deadline = time.monotonic() + 1.0
    while not camera.actual_info()["last_error"] and time.monotonic() < deadline:
        time.sleep(0.005)
    assert camera.actual_info()["last_error"]
    assert camera.latest() is None
    camera.stop()
    camera.close()
    assert camera._thread is None or not camera._thread.is_alive()
    assert capture.release_calls == 1


def test_probe_releases_and_reports_actual_or_none():
    captures = []

    def factory(index, backend):
        capture = FakeCapture()
        if index == 1:
            capture.values = {3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0}
        captures.append(capture)
        return capture

    rows = probe_cameras([0, 1], backend="auto", capture_factory=factory)
    assert [row["index"] for row in rows] == [0, 1]
    assert all(row["ok"] for row in rows)
    assert rows[0]["actual"] == {
        "width": 640, "height": 480, "fps": 15.0, "fourcc": None}
    assert rows[1]["actual"] == {
        "width": None, "height": None, "fps": None, "fourcc": None}
    assert all(capture.release_calls == 1 for capture in captures)
