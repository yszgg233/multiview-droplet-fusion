import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvf.schema import CameraRecord, FramePacket, SessionMeta, write_jsonl  # noqa: E402


@pytest.fixture
def rgb_session(tmp_path):
    session_dir = tmp_path / "data" / "raw" / "20261109_s99_rgbtest"
    session_dir.mkdir(parents=True)
    packets = []
    cameras = []
    for offset, camera_id in enumerate(("C1", "C2")):
        (session_dir / camera_id).mkdir()
        image = np.full((8, 8, 3), 40 + offset * 80, np.uint8)
        ok, buffer = cv2.imencode(".png", image)
        assert ok
        buffer.tofile(str(session_dir / camera_id / "000000.png"))
        timestamp = 1_000_000_000 + offset * 3_000_000
        packets.append(FramePacket(
            session_id=session_dir.name, camera_id=camera_id, frame_index=0,
            image_width=8, image_height=8, timestamp_ns=timestamp,
            timestamp_source="host_receive", host_receive_ns=timestamp,
            pixel_format="BGR8", image_path=f"{camera_id}/000000.png", valid=True))
        cameras.append(CameraRecord(
            camera_id=camera_id, role="rgb_test",
            mount="robot_end_effector" if camera_id == "C2" else "fixed",
            model="FakeRGB", image_width=8, image_height=8, fps=15.0,
            timestamp_source="host_receive",
            pose={"frame": "pytest_fake", "position_mm": [0, 0, 0]}
            if camera_id == "C2" else None))
    meta = SessionMeta(session_id=session_dir.name, date="2026-11-09",
                       cameras=cameras,
                       time_sync={"method": "software", "device_timestamp_used": False})
    meta.validate()
    (session_dir / "session.json").write_text(
        json.dumps(meta.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    write_jsonl(session_dir / "index.jsonl", packets)
    return session_dir
