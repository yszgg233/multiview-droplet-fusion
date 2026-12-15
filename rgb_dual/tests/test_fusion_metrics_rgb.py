# -*- coding: utf-8 -*-
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvf.api import evaluate_states
from mvf.fusion import FusionConfig, fuse_observations
from mvf.metrics import correct_measured_coverage
from mvf.simulate import SimDroplet, default_two_cam_config, simulate


def one_tick(camera_id):
    return {"frame_index": 0, "timestamp_ns": 1_000_000_000}


def one_observation(camera_id):
    return {
        "obs_id": f"{camera_id}:000000:obs001", "frame_index": 0,
        "chip_xy_mm": [4.0, 8.0], "region": "open", "validity": "full",
        "quality": 0.9, "cov_mm2": [[0.01, 0.0], [0.0, 0.01]],
    }


def test_fusion_result_records_explicit_anchor():
    result = fuse_observations(
        "20261109_s99_rgbtest",
        {"C1": [one_observation("C1")], "C2": [one_observation("C2")]},
        {"C1": [one_tick("C1")], "C2": [one_tick("C2")]}, anchor_cam="C2")
    assert result.anchor_camera_id == "C2"
    assert all(isinstance(s["frame_index"], int) for s in result.states)


def test_no_annotations_is_not_evaluated():
    metrics = evaluate_states([], [])
    assert metrics["evaluation_status"] == "not_evaluated"
    assert metrics["truthfulness_violations"] is None
    assert metrics["correct_measured_coverage"] is None


def target_annotation(target_key, frame_index, x_mm, y_mm):
    return {
        "kind": "annotation", "session_id": "20261109_s99_rgbtest",
        "camera_id": "*", "frame_index": frame_index, "label_state": "confirmed",
        "annotator": "pytest", "annotated_at": "2026-11-09T00:00:00",
        "region": "open", "occlusion": "top_full_aux_ok", "motion": "moving",
        "target_key": target_key, "identity_ref": "G0001",
        "ref_xy_mm": [x_mm, y_mm], "ref_source": "manual_known",
        "ref_uncertainty_mm": 0.0,
    }


def observed_track(track_id, frame_index, x_mm, y_mm):
    timestamp_ns = 1_000_000_000 + frame_index * 100_000_000
    return {
        "kind": "track", "session_id": "20261109_s99_rgbtest",
        "track_id": track_id, "frame_index": frame_index,
        "timestamp_ns": timestamp_ns, "status": "observed",
        "position_kind": "measured", "region": "open",
        "chip_xy_mm": [x_mm, y_mm],
        "source_obs_ids": [f"C1:{frame_index:06d}:obs001"],
        "last_measured_ns": timestamp_ns,
    }


def test_missing_track_state_stays_in_coverage_denominator():
    annotations = [target_annotation("D1", 0, 0, 0), target_annotation("D1", 1, 1, 0)]
    tracks = [observed_track("G0001", 0, 0, 0)]
    result = correct_measured_coverage(
        tracks, annotations, tol_mm=0.1,
        frame_times_ns={0: 1_000_000_000, 1: 1_100_000_000,
                        2: 1_200_000_000})
    assert result["n_frames"] == 2
    assert result["n_correct"] == 1
    assert result["coverage"] == 0.5


def run_occlusion_case():
    config = default_two_cam_config(
        session_id="20261109_s99_rgbtest", n_frames=30, fps=15.0,
        droplets=[SimDroplet("D1", "open", [(0, 4, 8), (2, 4, 8)])],
        occlusion={"C1": [(5, 19)], "C2": [(10, 19)]},
        miss_prob={"C1": 0.0, "C2": 0.0})
    simulated = simulate(config)
    result = fuse_observations(
        config.session_id, simulated["observations"], simulated["frames"],
        cfg=FusionConfig(max_coast_frames=2), anchor_cam="C1")
    return result


def g0001_state(result, frame_index):
    return next(state for state in result.states
                if state["track_id"] == "G0001"
                and state["frame_index"] == frame_index)


def test_c2_continues_same_id_while_c1_is_occluded():
    result = run_occlusion_case()
    assert set(result.tracks) == {"G0001"}
    for frame_index in range(5, 10):
        state = g0001_state(result, frame_index)
        assert state["status"] == "observed"
        assert state["source_obs_ids"]
        assert all(obs_id.startswith("C2:") for obs_id in state["source_obs_ids"])


def test_all_occluded_frames_are_predicted_then_unknown_never_observed():
    result = run_occlusion_case()
    states = [g0001_state(result, frame_index) for frame_index in range(10, 20)]
    assert [state["status"] for state in states[:2]] == ["predicted", "predicted"]
    assert all(state["status"] == "unknown" for state in states[2:])
    assert all(state["source_obs_ids"] == [] for state in states)
    assert all(state["status"] != "observed" for state in states)


def test_reappearance_within_reacquire_radius_recovers_g0001():
    result = run_occlusion_case()
    assert set(result.tracks) == {"G0001"}
    for frame_index in range(20, 30):
        state = g0001_state(result, frame_index)
        assert state["track_id"] == "G0001"
        assert state["status"] == "observed"
        assert state["source_obs_ids"]


def test_fuse_session_requires_positive_tol_mm_with_annotations(tmp_path):
    from mvf.api import ProjectPaths, fuse_session
    dummy_ann = tmp_path / "annotations.jsonl"
    dummy_ann.write_text("", encoding="utf-8")
    ret = fuse_session(
        session_dir=tmp_path,
        observations_by_cam={},
        annotations_path=dummy_ann,
        tol_mm=None,
    )
    assert not ret["ok"]
    assert "tol_mm" in ret["error"]

    ret2 = fuse_session(
        session_dir=tmp_path,
        observations_by_cam={},
        annotations_path=dummy_ann,
        tol_mm=-0.5,
    )
    assert not ret2["ok"]
    assert "tol_mm" in ret2["error"]


def test_fuse_session_end_to_end(rgb_session, tmp_path):
    from mvf.api import ProjectPaths, fuse_session
    paths = ProjectPaths(root=tmp_path)
    obs = [
        {
            "obs_id": "C1:000000:obs001", "session_id": rgb_session.name,
            "camera_id": "C1", "frame_index": 0, "region": "open",
            "chip_xy_mm": [5.0, 10.0], "validity": "full", "quality": 0.9,
            "cov_mm2": [[0.01, 0.0], [0.0, 0.01]],
        }
    ]
    ret = fuse_session(
        session_dir=rgb_session,
        observations_by_cam={"C1": obs},
        anchor_camera="C1",
        paths=paths,
    )
    assert ret["ok"]
    assert ret["anchor_camera_id"] == "C1"
    assert ret["n_states"] == 1
    assert "tracks" in ret
    assert ret["metrics"]["evaluation_status"] == "not_evaluated"
    assert Path(ret["file"]).is_file()

