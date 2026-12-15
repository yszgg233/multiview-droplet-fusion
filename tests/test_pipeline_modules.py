# -*- coding: utf-8 -*-
"""chip / timecheck / replay 单测（合成数据，无相机依赖）。"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from mvf.chip import ChipGeometry  # noqa: E402
from mvf.timecheck import (cross_camera_offset, frame_interval_stats,  # noqa: E402
                           session_time_report)
from mvf.schema import FramePacket  # noqa: E402


# ---------------------------------------------------------------------------
# ChipGeometry
# ---------------------------------------------------------------------------
class TestChip:
    def test_roundtrip(self):
        g = ChipGeometry()
        for rc in [(0, 0), (5, 7), (127, 127), (64, 63)]:
            x, y = g.electrode_center_xy(*rc)
            row, col, inside = g.electrode_of((x, y))
            assert (row, col) == rc and inside

    def test_pitch(self):
        g = ChipGeometry()
        x0, y0 = g.electrode_center_xy(0, 0)
        x1, _ = g.electrode_center_xy(0, 1)
        _, y2 = g.electrode_center_xy(1, 0)
        assert x1 - x0 == pytest.approx(0.25)
        assert y2 - y0 == pytest.approx(0.25)

    def test_axis_flip(self):
        g = ChipGeometry(sx=-1.0)
        x0, _ = g.electrode_center_xy(0, 0)
        x1, _ = g.electrode_center_xy(0, 1)
        assert x1 < x0

    def test_outside_array(self):
        g = ChipGeometry()
        row, col, inside = g.electrode_of((200.0, 0.0))   # 128*0.25=32mm
        assert not inside

    def test_electrode_of_quarter_offset(self):
        g = ChipGeometry()
        # 半格内归最近电极
        x, y = g.electrode_center_xy(3, 4)
        row, col, inside = g.electrode_of((x + 0.1, y - 0.1))
        assert (row, col) == (3, 4) and inside

    def test_invalid_config(self):
        with pytest.raises(ValueError):
            ChipGeometry(pitch_mm=0)
        with pytest.raises(ValueError):
            ChipGeometry(sx=2.0)

    def test_index_error(self):
        g = ChipGeometry()
        with pytest.raises(IndexError):
            g.electrode_center_xy(128, 0)


# ---------------------------------------------------------------------------
# timecheck
# ---------------------------------------------------------------------------
def mk_pkt(cam, fi, t_ns):
    return FramePacket(session_id="20261031_s01_t", camera_id=cam,
                       frame_index=fi, image_width=100, image_height=100,
                       timestamp_ns=t_ns, timestamp_source="host_receive",
                       host_receive_ns=t_ns).to_dict()


class TestTimecheck:
    def test_interval_stats_constant(self):
        pkts = [mk_pkt("C3", i, 1_700_000_000_000_000_000 + i * 66_666_667)
                for i in range(100)]
        rep = frame_interval_stats(pkts)
        assert rep["n_frames"] == 100
        assert rep["median_ms"] == pytest.approx(66.667, abs=0.01)
        assert rep["n_gaps"] == 0

    def test_gap_detected(self):
        ts = [i * 66_666_667 for i in range(50)]
        ts[25] += 200_000_000          # 一处 200ms 间隙
        base = 1_700_000_000_000_000_000
        pkts = [mk_pkt("C3", i, base + t) for i, t in enumerate(ts)]
        rep = frame_interval_stats(pkts)
        assert rep["n_gaps"] == 1
        assert rep["gaps"][0]["after_frame"] == 24

    def test_cross_offset_recovers_shift(self):
        base = 1_700_000_000_000_000_000
        a = [mk_pkt("C3", i, base + i * 66_666_667) for i in range(100)]
        b = [mk_pkt("C5", i, base + 5_000_000 + i * 66_666_667)
             for i in range(100)]      # B 慢 5ms
        rep = cross_camera_offset(a, b)
        assert rep["offset_median_ms"] == pytest.approx(-5.0, abs=1.0)

    def test_cross_offset_no_overlap(self):
        base = 1_700_000_000_000_000_000
        a = [mk_pkt("C3", i, base + i * 66_666_667) for i in range(10)]
        b = [mk_pkt("C5", i, base + 1_500_000_000 + i * 66_666_667)
             for i in range(10)]       # 1.5s 之后才开始，窗口外
        assert cross_camera_offset(a, b, max_dt_ms=100) is None

    def test_session_report(self):
        base = 1_700_000_000_000_000_000
        pkts = {"C3": [mk_pkt("C3", i, base + i * 66_666_667) for i in range(50)],
                "C5": [mk_pkt("C5", i, base + i * 66_666_667 + 3_000_000)
                       for i in range(50)]}
        rep = session_time_report(pkts)
        assert set(rep["per_camera"]) == {"C3", "C5"}
        assert rep["pairwise_offset"]["C3->C5"] is not None

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError):
            frame_interval_stats([])
        with pytest.raises(ValueError):
            frame_interval_stats([{"kind": "track"}])


# ---------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------
def write_session(tmp_path, n_frames=6):
    """写一个最小合成会话（BayerRG8 原始字节）。"""
    import cv2
    sid = "20261031_s05_rep"
    d = tmp_path / sid
    (d / "C3").mkdir(parents=True)
    (d / "C5").mkdir(parents=True)
    meta = {
        "session_id": sid, "date": "2026-10-31",
        "cameras": [
            {"camera_id": "C3", "role": "primary", "mount": "fixed",
             "device_serial": "S3", "timestamp_source": "host_receive",
             "kind": "camera", "schema_version": "0.1.0"},
            {"camera_id": "C5", "role": "aux", "mount": "fixed",
             "device_serial": "S5", "timestamp_source": "host_receive",
             "kind": "camera", "schema_version": "0.1.0"},
        ],
        "kind": "session", "schema_version": "0.1.0",
    }
    (d / "session.json").write_text(json.dumps(meta, ensure_ascii=False),
                                    encoding="utf-8")
    base = 1_700_000_000_000_000_000
    lines = []
    for cam, dt in (("C3", 0), ("C5", 3_000_000)):
        for i in range(n_frames):
            # BayerRG8：8x8 交错的规则图案
            arr = np.zeros((8, 8), dtype=np.uint8)
            arr[0::2, 0::2] = 200 + i     # R
            arr[0::2, 1::2] = 40          # G
            arr[1::2, 0::2] = 40          # G
            arr[1::2, 1::2] = 80          # B
            t = base + i * 66_666_667 + dt
            rel = f"data/raw/{sid}/{cam}/{i:06d}.bin"
            (d / cam / f"{i:06d}.bin").write_bytes(arr.tobytes())
            pkt = FramePacket(
                session_id=sid, camera_id=cam, frame_index=i,
                image_width=8, image_height=8, timestamp_ns=t,
                timestamp_source="host_receive", host_receive_ns=t,
                device_serial="S3" if cam == "C3" else "S5",
                pixel_format="BayerRG8", image_path=rel, valid=True)
            lines.append(json.dumps(pkt.to_dict(), ensure_ascii=False))
    (d / "index.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d


class TestReplay:
    def test_load_and_decode_roundtrip(self, tmp_path):
        from mvf.replay import load_session, read_raw_frame
        d = write_session(tmp_path)
        s = load_session(d)
        assert set(s.camera_ids) == {"C3", "C5"}
        assert len(s.frames_of("C3")) == 6
        pkt = s.frames_of("C3")[2]
        img = read_raw_frame(pkt, d)
        assert img.shape == (8, 8, 3)
        # BayerRG8 解码：B 位置应为蓝色主导
        assert img[4, 4, 0] > img[4, 4, 2]      # BGR: 蓝分量大

    def test_sync_pairs_alignment(self, tmp_path):
        from mvf.replay import load_session, sync_pairs
        d = write_session(tmp_path)
        s = load_session(d)
        pairs = list(sync_pairs(s, tol_ms=10))
        assert len(pairs) == 6
        for _anchor, apkt, group in pairs:
            assert group["C3"] is not None and group["C5"] is not None
            # 同拍时间差 ≤ 3ms + 1 jitter
            dt = abs(group["C3"].timestamp_ns - group["C5"].timestamp_ns)
            assert dt <= 5_000_000

    def test_sync_pairs_tolerance_gap(self, tmp_path):
        from mvf.replay import load_session, sync_pairs
        d = write_session(tmp_path)
        # 破坏 C5 的时间戳：偏移 500ms，超出容差
        lines = (d / "index.jsonl").read_text(encoding="utf-8").splitlines()
        out = []
        for line in lines:
            rec = json.loads(line)
            if rec["camera_id"] == "C5":
                rec["timestamp_ns"] += 500_000_000
                rec["host_receive_ns"] = rec["timestamp_ns"]
            out.append(json.dumps(rec, ensure_ascii=False))
        (d / "index.jsonl").write_text("\n".join(out) + "\n", encoding="utf-8")
        s = load_session(d)
        pairs = list(sync_pairs(s, tol_ms=10))
        # 两路完全错开：不存在双路同拍；C3 锚点拍缺 C5、C5 锚点拍缺 C3
        assert len(pairs) == 12
        assert all(g["C3"] is None or g["C5"] is None for _a, _p, g in pairs)
        assert sum(1 for _a, _p, g in pairs if g["C5"] is None) == 6

    def test_missing_session_json(self, tmp_path):
        from mvf.replay import load_session
        with pytest.raises(Exception):
            load_session(tmp_path / "nope")

    def test_unknown_pixel_format(self, tmp_path):
        from mvf.replay import load_session, read_raw_frame
        d = write_session(tmp_path)
        lines = (d / "index.jsonl").read_text(encoding="utf-8").splitlines()
        rec = json.loads(lines[0])
        rec["pixel_format"] = "MysteryFormat"
        lines[0] = json.dumps(rec, ensure_ascii=False)
        (d / "index.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        s = load_session(d)
        with pytest.raises(Exception):
            read_raw_frame(s.frames_of("C3")[0], d)
