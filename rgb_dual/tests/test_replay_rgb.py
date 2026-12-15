# -*- coding: utf-8 -*-
"""mvf.replay / session_tools 单测。

测试会话相对路径读取、时间戳最近邻配对与时间对齐行生成。
"""

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvf.replay import Session, read_raw_frame, sync_pairs, time_alignment_rows  # noqa: E402
from mvf.schema import FramePacket  # noqa: E402
import mvf.session_tools as session_tools  # noqa: E402


def packet_at(camera_id, frame_index, timestamp_ns, image_path=None, width=8, height=8):
    return FramePacket(
        session_id="20261109_s99_rgbtest",
        camera_id=camera_id,
        frame_index=frame_index,
        image_width=width,
        image_height=height,
        timestamp_ns=timestamp_ns,
        timestamp_source="host_receive",
        host_receive_ns=timestamp_ns,
        pixel_format="BGR8",
        image_path=image_path or f"{camera_id}/{frame_index:06d}.png",
        valid=True,
    )


def test_sync_pairs_uses_timestamps_not_matching_frame_indices():
    c1 = [packet_at("C1", 10, 1_000_000_000), packet_at("C1", 20, 1_100_000_000)]
    c2 = [packet_at("C2", 0, 1_003_000_000), packet_at("C2", 1, 1_180_000_000)]
    session = Session(session_dir=Path("unused"), meta=None, packets={"C1": c1, "C2": c2})
    rows = list(sync_pairs(session, tol_ms=10))
    assert rows[0][2]["C2"].frame_index == 0
    assert rows[1][2]["C2"] is None


def test_sync_pairs_skips_early_frames_and_chooses_closer_next_candidate():
    c1 = [packet_at("C1", 0, 1_000_000_000)]
    c2 = [
        packet_at("C2", 0, 900_000_000),
        packet_at("C2", 1, 991_000_000),
        packet_at("C2", 2, 1_004_000_000),
    ]
    session = Session(session_dir=Path("unused"), meta=None, packets={"C1": c1, "C2": c2})
    rows = list(sync_pairs(session, tol_ms=10))
    assert len(rows) == 1
    assert rows[0][2]["C2"].frame_index == 2


def test_read_png_from_session_relative_path(tmp_path):
    path = tmp_path / "C1"
    path.mkdir()
    image = np.full((4, 5, 3), 127, np.uint8)
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    buffer.tofile(str(path / "000000.png"))
    pkt = packet_at("C1", 0, 1, image_path="C1/000000.png", width=5, height=4)
    assert np.array_equal(read_raw_frame(pkt, tmp_path), image)


def test_time_alignment_rows():
    c1 = [packet_at("C1", 10, 1_000_000_000), packet_at("C1", 20, 1_100_000_000)]
    c2 = [packet_at("C2", 0, 1_004_000_000), packet_at("C2", 1, 1_200_000_000)]
    session = Session(session_dir=Path("unused"), meta=None, packets={"C1": c1, "C2": c2})

    rows = time_alignment_rows(session, tol_ms=10.0)
    assert len(rows) == 2
    assert rows[0] == {
        "anchor_camera": "C1",
        "anchor_frame": 10,
        "frames": {"C1": 10, "C2": 0},
        "delta_ms": {"C1": 0.0, "C2": pytest.approx(4.0)},
    }
    assert rows[1] == {
        "anchor_camera": "C1",
        "anchor_frame": 20,
        "frames": {"C1": 20, "C2": None},
        "delta_ms": {"C1": 0.0, "C2": None},
    }

    # Verify session_tools exports identical function
    assert session_tools.time_alignment_rows is time_alignment_rows
