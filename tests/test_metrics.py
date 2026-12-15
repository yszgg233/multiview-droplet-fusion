# -*- coding: utf-8 -*-
"""metrics 单测：合成会话验证主要终点、中断、状态真实性与视角贡献。

场景构造对应实验方案 E2：100 帧会话，帧距 100 ms。
- 0-39 帧   无遮挡（不在主要终点分母）
- 40-69 帧  top_full_aux_ok（目标时段，分母）
- 70-89 帧  all_blocked（状态转换检查）
- 90-99 帧  top_full_aux_ok（目标时段，分母）
"""

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from mvf.schema import AnnotationRecord, TrackState  # noqa: E402
import mvf.metrics as M  # noqa: E402

SESSION = "20261031_s01_open_occl"
T0 = 1_700_000_000_000_000_000  # ns 基准
STEP_MS = 100


def ts(i):
    return T0 + i * STEP_MS * 1_000_000


def make_track(i, status, *, chip=(12.0, 8.0), src=("C5",), track_id="G0001",
               event=None, ambiguous=False):
    return TrackState(
        track_id=track_id, session_id=SESSION, frame_index=i, timestamp_ns=ts(i),
        status=status,
        position_kind={"observed": "measured", "predicted": "predicted",
                       "unknown": "none"}[status],
        region="open",
        chip_xy_mm=list(chip) if status == "observed" else None,
        source_obs_ids=[f"{c}:{i:06d}:obs001" for c in src] if status == "observed" else [],
        last_measured_ns=ts(i) if status == "observed" else T0,
        identity_ambiguous=ambiguous, event=event,
    ).to_dict()


def make_ann(i, occlusion, *, ref=(12.0, 8.0), label="confirmed", target="G0001",
             identity_ref="G0001", ref_source="independent_camera"):
    return AnnotationRecord(
        session_id=SESSION, camera_id="*", frame_index=i, label_state=label,
        annotator="tester", annotated_at="2026-10-31T12:00:00",
        region="open", occlusion=occlusion, motion="moving",
        target_key=target,
        ref_xy_mm=list(ref) if ref_source != "none" else None,
        ref_source=ref_source if ref_source != "none" else "none",
        ref_uncertainty_mm=0.1 if ref_source != "none" else None,
        identity_ref=identity_ref,
    ).to_dict()


def build_tracks(observed_range, *, chip=(12.0, 8.0)):
    """observed_range 内 observed，其余 predicted。"""
    out = []
    for i in range(100):
        status = "observed" if i in observed_range else "predicted"
        out.append(make_track(i, status, chip=chip))
    return out


def build_annotations():
    anns = []
    for i in range(40):
        anns.append(make_ann(i, "none"))
    for i in range(40, 70):
        anns.append(make_ann(i, "top_full_aux_ok"))
    for i in range(70, 90):
        anns.append(make_ann(i, "all_blocked"))
    for i in range(90, 100):
        anns.append(make_ann(i, "top_full_aux_ok"))
    return anns


class TestCoverage:
    def test_perfect_continuity_full_coverage(self):
        """目标时段 40 帧（40-69 共 30 帧 + 90-99 共 10 帧）全部正确实测。"""
        tracks = build_tracks(set(range(100)))
        rep = M.correct_measured_coverage(tracks, build_annotations(), tol_mm=0.5)
        assert rep["coverage"] == pytest.approx(1.0)
        assert rep["n_frames"] == 40
        assert rep["denom_s"] == pytest.approx(4.0)  # 40 帧 × 100 ms（末帧沿用步长）

    def test_outage_lowers_coverage_by_time_weight(self):
        """50-59 帧 predicted：中断 1.0 s / 分母 4.0 s → coverage = 0.75。"""
        observed = set(range(100)) - set(range(50, 60))
        tracks = build_tracks(observed)
        rep = M.correct_measured_coverage(tracks, build_annotations(), tol_mm=0.5)
        assert rep["coverage"] == pytest.approx(0.75)
        assert rep["n_correct"] == 30

    def test_position_error_beyond_tolerance_not_correct(self):
        """观测位置偏 1 mm（>容差 0.5）→ 覆盖为 0。"""
        tracks = build_tracks(set(range(100)), chip=(13.0, 8.0))
        rep = M.correct_measured_coverage(tracks, build_annotations(), tol_mm=0.5)
        assert rep["coverage"] == pytest.approx(0.0)
        assert rep["n_correct"] == 0

    def test_wrong_identity_not_correct(self):
        anns = build_annotations()
        for a in anns:
            if a["occlusion"] == "top_full_aux_ok":
                a["identity_ref"] = "G0002"
        tracks = build_tracks(set(range(100)))
        rep = M.correct_measured_coverage(tracks, anns, tol_mm=0.5)
        assert rep["coverage"] == pytest.approx(0.0)

    def test_predicted_never_counts_as_measured(self):
        tracks = build_tracks(set())  # 全程 predicted
        rep = M.correct_measured_coverage(tracks, build_annotations(), tol_mm=0.5)
        assert rep["coverage"] == pytest.approx(0.0)

    def test_all_blocked_excluded_from_denominator(self):
        """主要终点分母只含指定遮挡条件；all_blocked 帧不进分母。"""
        tracks = build_tracks(set(range(100)))
        rep = M.correct_measured_coverage(tracks, build_annotations(), tol_mm=0.5)
        assert rep["n_frames"] == 40  # 不含 70-89 的 all_blocked（30 帧）

    def test_no_evaluable_period_returns_none(self):
        tracks = build_tracks(set(range(100)))
        rep = M.correct_measured_coverage(tracks, [], tol_mm=0.5)
        assert rep["coverage"] is None
        assert rep["denom_s"] == 0.0

    def test_uncertain_label_excluded(self):
        anns = build_annotations()
        for a in anns:
            if a["occlusion"] == "top_full_aux_ok":
                a["label_state"] = "uncertain"
        tracks = build_tracks(set(range(100)))
        rep = M.correct_measured_coverage(tracks, anns, tol_mm=0.5)
        assert rep["coverage"] is None


class TestInterruption:
    def test_gap_detected_with_duration(self):
        observed = set(range(100)) - set(range(50, 60))
        tracks = build_tracks(observed)
        gaps = M.interruptions(tracks)
        assert len(gaps) == 1
        g = gaps[0]
        assert g["duration_s"] == pytest.approx(1.0)  # 10 帧 × 100 ms
        assert g["trailing"] is False
        assert g["n_states"] == 10
        assert g["statuses"] == {"predicted": 10}

    def test_trailing_gap_marked(self):
        tracks = build_tracks(set(range(50)))  # 50-99 一直 predicted
        gaps = M.interruptions(tracks)
        assert len(gaps) == 1
        assert gaps[0]["trailing"] is True
        # 从首帧 predicted（idx50）到最后状态帧（idx99）为 49 个帧距
        assert gaps[0]["duration_s"] == pytest.approx(4.9)

    def test_leading_gap(self):
        tracks = build_tracks(set(range(40, 100)))
        gaps = M.interruptions(tracks)
        assert len(gaps) == 1
        assert gaps[0]["start_ts"] == ts(0)
        assert gaps[0]["duration_s"] == pytest.approx(4.0)

    def test_longest_across_tracks(self):
        a = build_tracks(set(range(100)))
        b = build_tracks(set(range(100)) - set(range(20, 50)), )
        for s in b:
            s["track_id"] = "G0002"
        tracks = a + b
        assert M.longest_interruption_s(tracks) == pytest.approx(3.0)

    def test_no_gap(self):
        assert M.interruptions(build_tracks(set(range(100)))) == []
        assert M.longest_interruption_s(build_tracks(set(range(100)))) == 0.0


class TestTruthfulness:
    def test_observed_during_all_blocked_is_violation(self):
        """70-79 帧全遮挡仍输出 observed——硬约束违反，必须逐帧报出。"""
        tracks = build_tracks(set(range(100)))
        rep = M.state_truthfulness_violations(tracks, build_annotations())
        assert len(rep) == 20
        t, a = rep[0]
        assert t["frame_index"] == 70 and a["occlusion"] == "all_blocked"

    def test_predicted_during_all_blocked_ok(self):
        tracks = build_tracks(set(range(70)))
        assert M.state_truthfulness_violations(tracks, build_annotations()) == []

    def test_unconfirmed_annotation_not_a_violation_source(self):
        anns = build_annotations()
        for a in anns:
            if a["occlusion"] == "all_blocked":
                a["label_state"] = "uncertain"
        tracks = build_tracks(set(range(100)))
        assert M.state_truthfulness_violations(tracks, anns) == []


class TestEventsAndSources:
    def test_event_counts(self):
        tracks = build_tracks(set(range(100)))
        tracks[45]["event"] = "reassign"
        tracks[45]["related_track_ids"] = ["G0002"]
        tracks[46]["event"] = "split"
        tracks[46]["related_track_ids"] = ["G0002"]
        tracks[47]["identity_ambiguous"] = True
        rep = M.id_event_counts(tracks)
        assert rep["events"] == {"reassign": 1, "split": 1}
        assert rep["identity_ambiguous_frames"] == 1

    def test_source_fractions(self):
        tracks = build_tracks(set(range(100)))
        rep = M.source_camera_fractions(tracks)
        assert rep["n_observed"] == 100
        assert rep["by_camera"]["C5"] == pytest.approx(1.0)

    def test_source_fractions_mixed(self):
        tracks = build_tracks(set(range(100)))
        for i in range(0, 50):
            tracks[i]["source_obs_ids"] = [
                f"C3:{i:06d}:obs001", f"C5:{i:06d}:obs002"]
        rep = M.source_camera_fractions(tracks)
        assert rep["by_camera"]["C3"] == pytest.approx(0.25)
        assert rep["by_camera"]["C5"] == pytest.approx(0.75)

    def test_group_rejects_cross_session(self):
        tracks = build_tracks(set(range(100)))
        tracks[0]["session_id"] = "20261031_s02_open_occl"
        with pytest.raises(ValueError, match="跨.*会话|会话"):
            M.group_tracks(tracks)


def test_target_occlusion_override():
    """side_blocked 也可通过参数纳入主要终点（实验设计可配置）。"""
    anns = []
    for i in range(100):
        anns.append(make_ann(i, "side_blocked"))
    tracks = build_tracks(set(range(100)))
    rep = M.correct_measured_coverage(
        tracks, anns, tol_mm=0.5, occlusions=("side_blocked",))
    assert rep["coverage"] == pytest.approx(1.0)
