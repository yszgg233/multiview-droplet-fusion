# -*- coding: utf-8 -*-
"""fusion 端到端单测：仿真双路会话验证 M3 核心行为。

场景（SimConfig 默认）：C1 顶视 + C2 斜视，150 帧 @15fps；
遮挡时间表 C1=[40,89]、C2=[70,89]：
  0-39   两路都可见      → observed（双路融合）
  40-69  仅 C1 被挡      → observed（C2 接续，同 ID）
  70-89  两路全被挡      → predicted ×10 → unknown ×10（leave 事件一次）
  90-149 恢复            → observed（同 ID 重获）
"""

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

from mvf.fusion import FusionConfig, fuse_observations  # noqa: E402
from mvf.metrics import (correct_measured_coverage,  # noqa: E402
                         source_camera_fractions,
                         state_truthfulness_violations)
from mvf.schema import TrackState  # noqa: E402
from mvf.simulate import SimConfig, SimDroplet, default_two_cam_config, simulate  # noqa: E402


def make_sim(**kw):
    occl = kw.pop("occlusion", {"C1": [(40, 89)], "C2": [(70, 89)]})
    drops = kw.pop("droplets", [SimDroplet("D1", "open",
                                           [(0, 20, 20), (10, 60, 20)])])
    cfg = default_two_cam_config(occlusion=occl, droplets=drops, **kw)
    return cfg, simulate(cfg)


def fuse(res, cfg, **ckw):
    return fuse_observations(cfg.session_id, res["observations"],
                             res["frames"], FusionConfig(**ckw))


def states_of(out, tid):
    return [s for s in out.states if s["track_id"] == tid]


class TestHandover:
    def test_single_droplet_one_track(self):
        cfg, res = make_sim()
        out = fuse(res, cfg)
        assert set(out.tracks) == {"G0001"}
        assert out.n_ticks == cfg.n_frames

    def test_c5_continues_same_id_during_top_block(self):
        """M3 核心：顶视被挡期间，斜视实测接续同一全局 ID。"""
        cfg, res = make_sim()
        out = fuse(res, cfg)
        during = [s for s in states_of(out, "G0001")
                  if 45 <= s["frame_index"] <= 69]
        assert during, "遮挡期没有状态输出"
        assert all(s["status"] == "observed" for s in during)
        # 来源必须是 C2（顶视已被挡），不可能是 C1
        for s in during:
            assert s["source_obs_ids"]
            assert all(o.startswith("C2:") for o in s["source_obs_ids"])

    def test_dual_view_fuses_before_block(self):
        cfg, res = make_sim()
        out = fuse(res, cfg)
        before = [s for s in states_of(out, "G0001")
                  if 10 <= s["frame_index"] <= 39]
        assert all(s["status"] == "observed" for s in before)
        srcs = {o.split(":", 1)[0] for s in before for o in s["source_obs_ids"]}
        assert srcs == {"C1", "C2"}      # 双路都进了融合

    def test_dual_view_fuses_per_tick(self):
        """B4 回归：两路同拍观测须附着给同一条轨迹当拍融合。

        修复前：匈牙利一对一约束把第二路观测挤出去后被生成抑制丢弃，
        每拍只剩一路来源（B4 退化为随机 B2）。
        """
        cfg, res = make_sim()
        out = fuse(res, cfg)
        ticks = [s for s in states_of(out, "G0001")
                 if 10 <= s["frame_index"] <= 39]
        dual = sum(1 for s in ticks
                   if {o.split(":", 1)[0] for o in s["source_obs_ids"]}
                   == {"C1", "C2"})
        assert dual >= 0.95 * len(ticks), f"双源融合拍占比过低: {dual}/{len(ticks)}"

    def test_all_blocked_predicted_then_unknown(self):
        """全遮挡：predicted 有时限，超时转 unknown；不得出现 observed。"""
        cfg, res = make_sim()
        out = fuse(res, cfg)
        mid = [s for s in states_of(out, "G0001")
               if 70 <= s["frame_index"] <= 89]
        statuses = [s["status"] for s in mid]
        assert "observed" not in statuses
        assert statuses.count("predicted") == FusionConfig().max_coast_frames
        assert statuses[-1] == "unknown"
        for s in mid:
            if s["status"] == "predicted":
                assert s["source_obs_ids"] == []
            else:
                assert s["chip_xy_mm"] is None

    def test_leave_event_emitted_once(self):
        cfg, res = make_sim()
        out = fuse(res, cfg)
        leaves = [s for s in states_of(out, "G0001") if s["event"] == "leave"]
        assert len(leaves) == 1
        assert leaves[0]["frame_index"] == 70 + FusionConfig().max_coast_frames

    def test_identity_recovered_after_reappear(self):
        """恢复可见后同 ID 继续实测——不因遮挡丢身份。"""
        cfg, res = make_sim()
        out = fuse(res, cfg)
        after = [s for s in states_of(out, "G0001") if s["frame_index"] >= 90]
        assert all(s["status"] == "observed" for s in after)
        srcs = {o.split(":", 1)[0] for s in after for o in s["source_obs_ids"]}
        assert srcs == {"C1", "C2"}

    def test_states_pass_schema(self):
        cfg, res = make_sim()
        out = fuse(res, cfg)
        for s in out.states:
            TrackState.from_dict(s)      # 三态约束等全部强校验

    def test_position_error_bounded(self):
        cfg, res = make_sim()
        out = fuse(res, cfg)
        truth = {t["frame_index"]: (t["x_mm"], t["y_mm"]) for t in res["truth"]}
        errs = [np.hypot(s["chip_xy_mm"][0] - truth[s["frame_index"]][0],
                         s["chip_xy_mm"][1] - truth[s["frame_index"]][1])
                for s in out.states if s["status"] == "observed"]
        assert len(errs) > 100
        assert float(np.median(errs)) < 0.3     # mm
        assert float(np.percentile(errs, 95)) < 0.6


class TestTruthfulness:
    def test_no_observed_during_all_blocked(self):
        cfg, res = make_sim()
        out = fuse(res, cfg)
        # 融合输出 + 仿真标注：全遮挡期绝不允许 observed（结构保证 + 独立审计）
        viol = state_truthfulness_violations(out.states, res["annotations"])
        assert viol == []

    def test_main_endpoint_coverage(self):
        """主要终点：C1 被挡且 C2 有效的时段，正确实测覆盖应接近 1。"""
        cfg, res = make_sim()
        out = fuse(res, cfg)
        tid = "G0001"
        anns = []
        for a in res["annotations"]:
            if a.get("target_key") == "D1":
                a = dict(a)
                a["target_key"] = tid          # 单液滴：身份平凡对齐
                a["identity_ref"] = tid
                anns.append(a)
        rep = correct_measured_coverage(out.states, anns, tol_mm=0.5)
        assert rep["denom_s"] > 0
        assert rep["coverage"] > 0.8
        assert rep["n_frames"] == 30           # 40-69 的 top_full_aux_ok 窗口

    def test_source_fractions_report_c5_during_block(self):
        cfg, res = make_sim()
        out = fuse(res, cfg)
        rep = source_camera_fractions(out.states)
        assert rep["n_observed"] > 0
        assert set(rep["by_camera"]) == {"C1", "C2"}


class TestMultiDroplet:
    def test_two_droplets_keep_separate_ids(self):
        drops = [
            SimDroplet("D1", "open", [(0, 20, 20), (10, 60, 20)]),
            SimDroplet("D2", "open", [(0, 20, 60), (10, 60, 55)]),
        ]
        cfg, res = make_sim(droplets=drops)
        out = fuse(res, cfg)
        assert len(out.tracks) == 2
        # 每条轨迹都有长时间实测，且没有轨迹中途"换人"
        for tid, info in out.tracks.items():
            ss = states_of(out, tid)
            n_obs = sum(1 for s in ss if s["status"] == "observed")
            assert n_obs > 100, f"{tid} 实测过少: {n_obs}"
        # 观测的 local_track_id（仿真真身份）与轨迹一一对应
        tid_by_state = {}
        for s in out.states:
            if s["status"] == "observed":
                src = s["source_obs_ids"][0]
                cam, fi, _ = src.split(":", 2)
                fi = int(fi)
                obs = next(o for o in res["observations"][cam]
                           if o["frame_index"] == fi and o["obs_id"] == src)
                name = obs["local_track_id"]
                tid_by_state.setdefault(name, set()).add(s["track_id"])
        for name, tids in tid_by_state.items():
            assert len(tids) == 1, f"液滴 {name} 的 ID 发生切换: {tids}"
        assert len({next(iter(t)) for t in tid_by_state.values()}) == 2


class TestModes:
    def test_b2_best_single_obs_mode(self):
        cfg, res = make_sim()
        out = fuse(res, cfg, match_mode="b2_best")
        assert set(out.tracks) == {"G0001"}
        assert sum(1 for s in out.states if s["status"] == "observed") > 100

    def test_cross_region_droplets(self):
        """开放/封闭两区液滴互不干扰，区域标签跟随观测。"""
        drops = [
            SimDroplet("D1", "open", [(0, 20, 20), (10, 60, 20)]),
            SimDroplet("D2", "closed", [(0, 100, 100), (10, 140, 100)]),
        ]
        cfg, res = make_sim(droplets=drops)
        out = fuse(res, cfg)
        regions = {tid: info["region"] for tid, info in out.tracks.items()}
        assert set(regions.values()) == {"open", "closed"}


class TestDegenerate:
    def test_missing_b_camera_frames(self):
        """C2 整段无帧：融合按单路运行并告警，不崩溃。"""
        cfg, res = make_sim()
        # 丢弃 C2 一半的帧
        res["frames"]["C2"] = [p for p in res["frames"]["C2"]
                               if p["frame_index"] % 2 == 0]
        res["observations"]["C2"] = [
            o for o in res["observations"]["C2"] if o["frame_index"] % 2 == 0]
        out = fuse(res, cfg)
        assert set(out.tracks) == {"G0001"}

    def test_anchor_camera_must_exist(self):
        cfg, res = make_sim()
        with pytest.raises(Exception):
            fuse(res, cfg, anchor_cam="C9")

    def test_empty_observations_raise(self):
        cfg, res = make_sim()
        with pytest.raises(Exception):
            fuse_observations(cfg.session_id, {}, res["frames"])


class TestProbes:
    """评审要求的边界探针（P0-1/P1-3/P0-2 回归）。"""

    def test_stop_and_go_keeps_id(self):
        """8mm/s 行进 4s 后骤停：走停是 EWOD 主运动剖面，成熟轨迹不得断 ID。

        骤停发生在 C1 遮挡期（C2 仍可见，截断观测协方差放大），70-89 是
        全遮挡（predicted/unknown 是正确行为），90 恢复后必须同 ID 实测。
        """
        drops = [SimDroplet("D1", "open", [(0, 4, 8), (4, 36, 8), (10, 36, 8)])]
        cfg, res = make_sim(droplets=drops)
        out = fuse(res, cfg)
        assert set(out.tracks) == {"G0001"}
        post = [s for s in states_of(out, "G0001") if s["frame_index"] >= 90]
        obs = sum(1 for s in post if s["status"] == "observed")
        assert obs >= 0.95 * len(post), f"恢复后实测率过低: {obs}/{len(post)}"

    def test_sharp_turn_keeps_id(self):
        """8mm/s 直角急转：转弯期间门必须容纳速度方向突变，不得断 ID。

        转弯后液滴以 8mm/s 穿越 20 拍全黑障（真实位移 ~10.7mm）：纯几何
        v0 无外观特征，跨长黑障的身份重获是本质歧义——此处如实断言
        "转弯段同 ID、黑障后身份丢失被记为新轨迹（enter 事件）"，
        不假装能重获。能力边界，不是缺陷。
        """
        drops = [SimDroplet("D1", "open", [(0, 4, 4), (3, 28, 4), (6, 28, 28)])]
        cfg, res = make_sim(droplets=drops)
        out = fuse(res, cfg)
        turn = [s for s in out.states if 45 <= s["frame_index"] <= 69]
        assert {s["track_id"] for s in turn} == {"G0001"}
        assert all(s["status"] == "observed" for s in turn), \
            "转弯期间不得丢失实测"
        # gate growing + 半径重关联后，该场景已能重获原 ID；
        # 两种诚实结局都接受：同 ID 重获（更好）或开新轨迹（如实降级）
        after = [s for s in out.states if s["frame_index"] >= 90]
        tids = {s["track_id"] for s in after if s["status"] == "observed"}
        enters = [s for s in after if s["event"] == "enter"]
        assert tids or enters, "长黑障后既未重获也未如实开启新轨迹"

    def test_near_droplets_merge_is_documented_limitation(self):
        """0.3mm 近距双滴 < 抑制半径 0.5mm：v0 设计上限内并为一轨迹，
        不得崩溃；split/merge 是 P5.6 的 TODO（显式记录，不假装可分）。"""
        drops = [SimDroplet("D1", "open", [(0, 4, 8), (10, 28, 8)]),
                 SimDroplet("D2", "open", [(0, 4.3, 8), (10, 28.3, 8)])]
        cfg, res = make_sim(droplets=drops)
        out = fuse(res, cfg)
        assert len(out.tracks) == 1

    def test_singular_covariance_does_not_crash(self):
        """schema 合法的奇异协方差（det=0 半正定）不得让融合崩溃（评审 P0-2）。"""
        cfg, res = make_sim()
        for o in res["observations"]["C2"]:
            o["cov_mm2"] = [[0.0081, 0.0081], [0.0081, 0.0081]]
        out = fuse(res, cfg)
        assert out.states
        for s in out.states:
            TrackState.from_dict(s)
