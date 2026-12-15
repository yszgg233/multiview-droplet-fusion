import json
from pathlib import Path

from mvf.api import ProjectPaths, fit_calibration, load_H, run_detection
from mvf.schema import Observation, read_jsonl


def valid_points_payload(camera_id):
    return {
        "camera_id": camera_id,
        "points_space": "image_undistorted",
        "image_width": 8,
        "image_height": 8,
        "image_points": [[0, 0], [4, 0], [4, 4], [0, 4], [2, 2], [1, 3]],
        "chip_points_mm": [[0, 0], [10, 0], [10, 10], [0, 10], [5, 5], [2.5, 7.5]],
        "operator": "pytest",
        "reference_height_mm": 0.0,
        "pose": None,
        "n_holdout": 1,
    }


def test_c2_calibration_requires_pose(tmp_path):
    points = valid_points_payload("C2")
    path = tmp_path / "points.json"
    path.write_text(json.dumps(points), encoding="utf-8")
    result = fit_calibration(path, ProjectPaths(tmp_path))
    assert result["ok"] is False
    assert "pose" in result["error"]


def test_raw_distorted_points_are_rejected_instead_of_relabelled(tmp_path):
    points = valid_points_payload("C1")
    points["points_space"] = "image_raw"
    path = tmp_path / "raw_points.json"
    path.write_text(json.dumps(points), encoding="utf-8")
    result = fit_calibration(path, ProjectPaths(tmp_path))
    assert result["ok"] is False
    assert "去畸变" in result["error"]


def test_calibration_stores_direction_and_independent_holdout(tmp_path):
    points_path = tmp_path / "points_with_holdout.json"
    points_path.write_text(json.dumps(valid_points_payload("C1")), encoding="utf-8")
    paths = ProjectPaths(tmp_path)
    fit = fit_calibration(points_path, paths)
    assert fit["ok"], fit.get("error")
    assert fit["diagnostics"]["direction"]["ok"] is True
    assert fit["diagnostics"]["direction"]["fwd"]["median"] < 1e-6
    assert fit["diagnostics"]["independent_check"]["n"] == 1
    assert fit["diagnostics"]["independent_check"]["units"] == "mm"
    assert fit["diagnostics"]["independent_check"]["median"] < 1e-6
    H, record = load_H(fit["calib_id"], paths)
    assert H.shape == (3, 3)
    assert record.n_points == 5
    assert record.independent_check == fit["diagnostics"]["independent_check"]


def test_c2_detection_rejects_calibration_from_other_pose(rgb_session, tmp_path):
    points = valid_points_payload("C2")
    points["pose"] = {"frame": "different_pytest_pose"}
    points_path = tmp_path / "points_c2_wrong_pose.json"
    points_path.write_text(json.dumps(points), encoding="utf-8")
    paths = ProjectPaths(tmp_path)
    fit = fit_calibration(points_path, paths)
    assert fit["ok"], fit.get("error")
    model = tmp_path / "c2_model.onnx"
    model.write_bytes(b"fake-c2-model")

    class FakeDetector:
        def __init__(self, model_path, conf):
            self.model_path = Path(model_path)
            self.conf = conf

        def detect(self, image):
            return []

    result = run_detection(rgb_session, "C2", model_path=model,
                           calib_id=fit["calib_id"], detector_factory=FakeDetector,
                           paths=paths)
    assert result["ok"] is False
    assert "pose" in result["error"]


def test_custom_model_is_used_and_recorded(rgb_session, tmp_path):
    custom = tmp_path / "custom_rgb.onnx"
    custom.write_bytes(b"fake-model-for-mock")
    captured = {}

    class FakeDetector:
        def __init__(self, model_path, conf):
            captured["model_path"] = Path(model_path)
            captured["conf"] = conf

        def detect(self, image):
            return [(1.0, 1.0, 5.0, 5.0, 0.8)]

    result = run_detection(rgb_session, "C1", model_path=custom,
                           detector_factory=FakeDetector, paths=ProjectPaths(tmp_path))
    assert result["ok"]
    assert captured["model_path"] == custom
    assert captured["conf"] == 0.25
    debug = Path(result["file"]).read_text(encoding="utf-8")
    assert "custom_rgb" in debug
    assert "yolo11n_lm_drop@" not in debug


def test_default_model_is_local_to_project_paths(rgb_session, tmp_path):
    default_model = tmp_path / "models" / "yolo11n_lm_drop.onnx"
    default_model.parent.mkdir(parents=True)
    default_model.write_bytes(b"fake-default-model")
    captured = {}

    class FakeDetector:
        def __init__(self, model_path, conf):
            captured["model_path"] = Path(model_path)

        def detect(self, image):
            return []

    result = run_detection(rgb_session, "C1", detector_factory=FakeDetector,
                           paths=ProjectPaths(tmp_path))
    assert result["ok"]
    assert captured["model_path"] == default_model


def test_without_calibration_only_debug_json_is_written(rgb_session, tmp_path):
    model = tmp_path / "debug_model.onnx"
    model.write_bytes(b"fake-debug-model")

    class FakeDetector:
        def __init__(self, model_path, conf):
            self.model_path = Path(model_path)
            self.conf = conf

        def detect(self, image):
            return [(1.0, 1.0, 5.0, 5.0, 0.8)]

    result = run_detection(rgb_session, "C1", model_path=model,
                           detector_factory=FakeDetector, paths=ProjectPaths(tmp_path))
    assert result["ok"] and result["schema_valid"] is False
    debug_path = Path(result["file"])
    assert debug_path.name == "detector_debug.jsonl"
    assert not debug_path.with_name("observations.jsonl").exists()
    rows = [json.loads(line) for line in debug_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["bbox_px"] == [1.0, 1.0, 5.0, 5.0]
    assert "kind" not in rows[0] and "chip_xy_mm" not in rows[0]


def test_calibrated_observations_pass_schema_readback(rgb_session, tmp_path):
    points_path = tmp_path / "points_c1.json"
    points_path.write_text(json.dumps(valid_points_payload("C1")), encoding="utf-8")
    paths = ProjectPaths(tmp_path)
    fit = fit_calibration(points_path, paths)
    assert fit["ok"], fit.get("error")
    model = tmp_path / "calibrated_model.onnx"
    model.write_bytes(b"fake-calibrated-model")

    class FakeDetector:
        def __init__(self, model_path, conf):
            self.model_path = Path(model_path)
            self.conf = conf

        def detect(self, image):
            return [(1.0, 1.0, 5.0, 5.0, 0.8)]

    result = run_detection(rgb_session, "C1", model_path=model, calib_id=fit["calib_id"],
                           detector_factory=FakeDetector, paths=paths)
    assert result["ok"], result.get("error")
    assert result["schema_valid"] is True
    records = read_jsonl(result["file"])
    assert len(records) == 1 and isinstance(records[0], Observation)
    observation = records[0]
    assert observation.calibration_id == fit["calib_id"]
    assert observation.detector_version.startswith("calibrated_model@")
    assert observation.quality_basis["detector_score"] == 0.8
    assert len(observation.chip_xy_mm) == 2


def test_missing_custom_model_fails_without_default_fallback(rgb_session, tmp_path):
    missing = tmp_path / "missing_custom.onnx"
    result = run_detection(rgb_session, "C1", model_path=missing,
                           paths=ProjectPaths(tmp_path))
    assert result["ok"] is False
    assert "missing_custom.onnx" in result["error"]
    assert "不存在" in result["error"]


def test_detector_initialization_failure_is_reported(rgb_session, tmp_path):
    model = tmp_path / "broken_model.onnx"
    model.write_bytes(b"broken-model")

    class BrokenDetector:
        def __init__(self, model_path, conf):
            raise RuntimeError("synthetic detector init failure")

    result = run_detection(rgb_session, "C1", model_path=model,
                           detector_factory=BrokenDetector,
                           paths=ProjectPaths(tmp_path))
    assert result["ok"] is False
    assert "初始化" in result["error"]
    assert "synthetic detector init failure" in result["error"]
