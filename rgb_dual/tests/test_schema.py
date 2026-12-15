# -*- coding: utf-8 -*-
"""mvf.schema 的单元测试：三态轨迹、观测定位约束、标定方向与 JSONL 往返。"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvf.schema import (  # noqa: E402
    SCHEMA_VERSION,
    AnnotationRecord,
    CalibrationRecord,
    CameraRecord,
    FramePacket,
    Observation,
    SchemaError,
    SessionMeta,
    TrackState,
    condition_slot,
    parse_slot,
    read_jsonl,
    record_from_dict,
    write_jsonl,
)

SESSION = "20261030_s01_open_occl"


def frame(**kw):
    base = dict(
        session_id=SESSION,
        camera_id="C3",
        frame_index=42,
        image_width=2592,
        image_height=1944,
        timestamp_ns=1_700_000_000_000_000_000,
        timestamp_source="host_receive",
        host_receive_ns=1_700_000_000_000_100_000,
    )
    base.update(kw)
    return FramePacket(**base)


def obs(**kw):
    base = dict(
        obs_id="C3:000042:obs001",
        session_id=SESSION,
        camera_id="C3",
        frame_index=42,
        region="open",
        validity="full",
        detector_version="yolo11n_lm_drop@9cc5ba7f",
        chip_xy_mm=[12.5, 7.25],
        electrode_rc=[50, 29],
        cov_mm2=[[0.0004, 0.0], [0.0, 0.0004]],
        quality=0.87,
        quality_basis={"score": 0.87, "edge_margin_px": 3.2},
        calibration_id="cal_C3_20261030",
    )
    base.update(kw)
    return Observation(**base)


def track(**kw):
    base = dict(
        track_id="G0007",
        session_id=SESSION,
        frame_index=42,
        timestamp_ns=1_700_000_000_000_100_000,
        status="observed",
        position_kind="measured",
        region="open",
        chip_xy_mm=[12.5, 7.25],
        cov_mm2=[[0.0004, 0.0], [0.0, 0.0004]],
        source_obs_ids=["C3:000042:obs001"],
        last_measured_ns=1_700_000_000_000_100_000,
    )
    base.update(kw)
    return TrackState(**base)


def test_frame_roundtrip_and_kind():
    f = frame()
    f.validate()
    d = f.to_dict()
    assert d["kind"] == "frame"
    assert d["schema_version"] == SCHEMA_VERSION
    back = record_from_dict(d)
    assert isinstance(back, FramePacket)
    assert back.to_dict() == d


def test_frame_requires_timestamp_when_source_known():
    f = frame(timestamp_ns=None)
    with pytest.raises(SchemaError, match="timestamp_ns"):
        f.validate()


def test_frame_invalid_requires_reason():
    with pytest.raises(SchemaError, match="invalid_reason"):
        frame(valid=False).validate()


def test_host_receive_before_exposure_rejected():
    with pytest.raises(SchemaError, match="早于"):
        frame(timestamp_ns=100, host_receive_ns=50).validate()


def test_observation_unlocalizable_cannot_have_position():
    o = obs(validity="unlocalizable")
    with pytest.raises(SchemaError, match="chip_xy_mm"):
        o.validate()
    ok = obs(validity="unlocalizable", chip_xy_mm=None, cov_mm2=None,
             electrode_rc=None, calibration_id=None)
    ok.validate()


def test_observation_localizable_requires_calibration():
    with pytest.raises(SchemaError, match="calibration_id"):
        obs(calibration_id=None).validate()


def test_observation_covariance_must_be_psd():
    with pytest.raises(SchemaError, match="半正定|对称"):
        obs(cov_mm2=[[1.0, 0.0], [0.0, -1.0]]).validate()
    with pytest.raises(SchemaError, match="对称"):
        obs(cov_mm2=[[1.0, 0.2], [0.0, 1.0]]).validate()


def test_track_observed_cannot_lack_source():
    with pytest.raises(SchemaError, match="source_obs_ids"):
        track(source_obs_ids=[]).validate()


def test_track_predicted_cannot_claim_measurement():
    t = track(status="predicted", position_kind="predicted")
    with pytest.raises(SchemaError, match="source_obs_ids"):
        t.validate()
    ok = track(status="predicted", position_kind="predicted",
               source_obs_ids=[], last_measured_ns=1_700_000_000_000_000_000)
    ok.validate()


def test_track_unknown_must_not_have_position():
    with pytest.raises(SchemaError, match="位置"):
        track(status="unknown", position_kind="none", source_obs_ids=[],
              chip_xy_mm=[1.0, 2.0], cov_mm2=None,
              last_measured_ns=1_700_000_000_000_000_000).validate()
    ok = track(status="unknown", position_kind="none", source_obs_ids=[],
               chip_xy_mm=None, cov_mm2=None, electrode_rc=None,
               last_measured_ns=1_700_000_000_000_000_000)
    ok.validate()


def test_track_status_position_kind_must_agree():
    with pytest.raises(SchemaError, match="position_kind"):
        track(status="observed", position_kind="predicted").validate()


def test_track_split_requires_related_ids():
    with pytest.raises(SchemaError, match="related_track_ids"):
        track(event="split").validate()


def test_annotation_requires_reference_uncertainty():
    a = AnnotationRecord(
        session_id=SESSION, camera_id="C3", frame_index=42,
        label_state="confirmed", annotator="user", annotated_at="2026-10-30",
        ref_source="independent_camera", ref_xy_mm=[12.5, 7.25],
    )
    with pytest.raises(SchemaError, match="ref_uncertainty_mm"):
        a.validate()
    a.ref_uncertainty_mm = 0.05
    a.validate()


def test_annotation_no_ground_truth_must_not_have_ref():
    with pytest.raises(SchemaError, match="ref_source"):
        AnnotationRecord(
            session_id=SESSION, camera_id="C3", frame_index=42,
            label_state="no_ground_truth", annotator="user",
            annotated_at="2026-10-30", ref_source="manual_known",
            ref_xy_mm=[1.0, 2.0], ref_uncertainty_mm=0.1,
        ).validate()


def test_homography_direction_naming_enforced():
    c = CalibrationRecord(
        calib_id="cal_C3_20261030", camera_id="C3", calib_type="homography",
        mapping_from="image_raw", mapping_to="chip_plane",
        units_from="px", units_to="mm", image_width=2592, image_height=1944,
        reference_height_mm=0.0, date="2026-10-30", operator="user",
    )
    with pytest.raises(SchemaError, match="image_undistorted"):
        c.validate()
    c.mapping_from = "image_undistorted"
    c.validate()


def test_moving_camera_calibration_requires_pose():
    c = CalibrationRecord(
        calib_id="cal_C4_20261030", camera_id="C4", calib_type="homography",
        mapping_from="image_undistorted", mapping_to="chip_plane",
        units_from="px", units_to="mm", image_width=1920, image_height=1080,
        reference_height_mm=0.0, date="2026-10-30", operator="user",
    )
    with pytest.raises(SchemaError, match="pose"):
        c.validate()


def test_condition_slots():
    slot = condition_slot("closed", "top_full_aux_ok", "moving")
    assert slot == "CLOSED__TOP_FULL_AUX_OK__MOVING"
    assert parse_slot(slot) == {
        "region": "closed", "occlusion": "top_full_aux_ok", "motion": "moving"}
    with pytest.raises(SchemaError):
        parse_slot("CLOSED__TOP_OCCLUDED__MOVING")


def test_session_nested_cameras_roundtrip():
    cam = CameraRecord(camera_id="C3", role="primary_droplet_observation",
                       mount="fixed", model="CA050", device_serial="DA1234567",
                       image_width=2592, image_height=1944, fps=15.0)
    s = SessionMeta(
        session_id=SESSION, date="2026-10-30", cameras=[cam],
        regions_covered=["open"],
        condition_slots=[condition_slot("open", "none", "static")],
        time_sync={"method": "host_receive", "offset_ms": 0.0},
        random_seed=7,
    )
    s.validate()
    d = s.to_dict()
    assert isinstance(d["cameras"][0], dict)
    back = record_from_dict(d)
    assert isinstance(back, SessionMeta)
    assert isinstance(back.cameras[0], CameraRecord)
    assert back.to_dict() == d


def test_session_requires_unique_cameras():
    cam = CameraRecord(camera_id="C3", role="r", mount="fixed")
    with pytest.raises(SchemaError, match="重复"):
        SessionMeta(session_id=SESSION, date="2026-10-30",
                    cameras=[cam, cam]).validate()


def test_jsonl_roundtrip(tmp_path):
    records = [frame(), obs(), track()]
    p = tmp_path / "records.jsonl"
    assert write_jsonl(p, records) == 3
    back = read_jsonl(p)
    assert [type(r).__name__ for r in back] == ["FramePacket", "Observation", "TrackState"]
    assert back[1].chip_xy_mm == [12.5, 7.25]


def test_jsonl_reports_line_number(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text(
        json.dumps(frame().to_dict(), ensure_ascii=False) + "\n"
        + '{"kind": "track", "bogus": 1}\n',
        encoding="utf-8",
    )
    with pytest.raises(SchemaError, match=":2"):
        read_jsonl(p)


def test_unknown_kind_rejected():
    with pytest.raises(SchemaError, match="未知记录 kind"):
        record_from_dict({"kind": "mystery"})
