# -*- coding: utf-8 -*-
"""mvf.metrics — 遮挡接续核心指标（实验方案 E2/E4 的 v0 实现，纯标准库）。

对应 docs/实验与对照方案_v2.md §1/§6 的指标定义与 docs/数据接口与标注草案_20261030.md
§8 的计算约定。输入是 schema 记录 ``to_dict()`` 后的 dict 列表（与 JSONL 读回
内容一致），不做平滑、不补数据：缺失帧就是缺失，指标如实反映。

主要终点（correct_measured_coverage）：在"有独立位置/身份真值且人工判定存在
有效辅助观测"的目标时段里，系统输出正确实测的时间比例。时间加权按相邻帧
timestamp_ns 差累计，末帧权重沿用其前一步长——帧率不均时不受采样影响。

所有结果都分母显式：denominator=0 时返回 None 并说明原因，不输出伪装的 0。
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

#: 默认纳入主要终点的遮挡条件：顶视被挡但辅助视角有效的场景。
#: all_blocked 用于状态转换检查，不属于"至少一路辅助视角有效"的分母。
DEFAULT_TARGET_OCCLUSIONS = ("top_partial", "top_full_aux_ok")


def _err(msg):
    raise ValueError(msg)


def _check_records(records, name, kind):
    if not isinstance(records, (list, tuple)):
        _err(f"{name} 必须是记录列表")
    for i, r in enumerate(records):
        if not isinstance(r, dict):
            _err(f"{name}[{i}] 必须是 dict（schema 记录 to_dict() 后的格式）")
        if kind is not None and r.get("kind") != kind:
            _err(f"{name}[{i}] kind 应为 {kind!r}，实际 {r.get('kind')!r}")


def group_tracks(tracks):
    """按 track_id 分组并按 frame_index 排序。要求同一会话、ID 唯一。"""
    _check_records(tracks, "tracks", "track")
    groups = defaultdict(list)
    for t in tracks:
        groups[t["track_id"]].append(t)
    out = {}
    for tid, states in groups.items():
        sessions = {s["session_id"] for s in states}
        if len(sessions) > 1:
            _err(f"track {tid} 横跨多个会话: {sorted(sessions)}")
        states_sorted = sorted(states, key=lambda s: s["frame_index"])
        idxs = [s["frame_index"] for s in states_sorted]
        if len(set(idxs)) != len(idxs):
            _err(f"track {tid} 存在重复 frame_index")
        out[tid] = states_sorted
    return dict(out)


def interruptions(track_states):
    """一条轨迹的实测中断段列表。

    返回每段 {start_ts, end_ts, duration_s, trailing, n_states, statuses}：
    status != observed 的连续段。duration 用 timestamp_ns 差（秒）；
    trailing=True 表示直到数据结束仍未恢复实测（末段无恢复时刻）。
    """
    _check_records(track_states, "track_states", "track")
    states = sorted(track_states, key=lambda s: s["frame_index"])
    gaps = []
    gap = None
    for s in states:
        if s["status"] == "observed":
            if gap is not None:
                gap["end_ts"] = s["timestamp_ns"]
                gap["duration_s"] = (gap["end_ts"] - gap["start_ts"]) / 1e9
                gaps.append(gap)
                gap = None
        else:
            if gap is None:
                gap = {"start_ts": s["timestamp_ns"], "end_ts": None,
                       "duration_s": None, "trailing": False,
                       "n_states": 0, "statuses": Counter()}
            gap["n_states"] += 1
            gap["statuses"][s["status"]] += 1
    if gap is not None:
        # 数据结束仍未恢复；时长只能记到最后一个状态帧为止。
        gap["end_ts"] = states[-1]["timestamp_ns"]
        gap["duration_s"] = (gap["end_ts"] - gap["start_ts"]) / 1e9
        gap["trailing"] = True
        gaps.append(gap)
    return [{"start_ts": g["start_ts"], "end_ts": g["end_ts"],
             "duration_s": g["duration_s"], "trailing": g["trailing"],
             "n_states": g["n_states"], "statuses": dict(g["statuses"])}
            for g in gaps]


def longest_interruption_s(tracks):
    """全部轨迹中最长实测中断（秒）；无中断返回 0.0。"""
    groups = group_tracks(tracks)
    worst = 0.0
    for states in groups.values():
        for g in interruptions(states):
            if g["duration_s"] is not None and g["duration_s"] > worst:
                worst = g["duration_s"]
    return worst


def _frame_weight(ts_list, i):
    """帧 i 的时间权重：与后一帧的时间差；末帧沿用前一步长。"""
    if i + 1 < len(ts_list):
        return max(0.0, (ts_list[i + 1] - ts_list[i]) / 1e9)
    if len(ts_list) >= 2:
        return max(0.0, (ts_list[-1] - ts_list[-2]) / 1e9)
    return 0.0  # 目标时段内只有一帧且无步长可依——分母显式变 0，如实报告


def _target_annotations(annotations, occlusions):
    """主要终点的目标时段标注：confirmed + 有独立位置真值 + 指定遮挡条件。"""
    _check_records(annotations, "annotations", "annotation")
    out = []
    for a in annotations:
        if a.get("label_state") != "confirmed":
            continue
        if a.get("ref_source", "none") == "none" or a.get("ref_xy_mm") is None:
            continue
        occ = a.get("occlusion")
        if occ is None or occ not in occlusions:
            continue
        out.append(a)
    return out


def correct_measured_coverage(tracks, annotations, tol_mm,
                              occlusions=DEFAULT_TARGET_OCCLUSIONS,
                              require_identity=True,
                              frame_times_ns=None):
    """主要终点：目标时段内正确实测的时间加权覆盖率。

    目标时段 = annotations 中 label_state=confirmed、ref_source!=none 且
    occlusion 在指定集合内的帧，以标注目标帧为遍历主体。
    require_identity=True 时用 (identity_ref, frame_index) 查找 TrackState，
    否则用 (target_key, frame_index) 查找。缺失状态保留分母且不计正确。
    "正确" = status=observed 且 |chip_xy - ref_xy| <= tol_mm。
    predicted/unknown 不计入分子；无法给真值的时段不在分母。

    返回 dict(coverage, correct_s, denom_s, n_frames, n_correct)；
    分母为 0 时 coverage=None（没有可评价时段，不是 0% 覆盖）。
    """
    _check_records(tracks, "tracks", "track")
    targets = _target_annotations(annotations, occlusions)
    if not targets:
        return {
            "coverage": None,
            "correct_s": 0.0,
            "denom_s": 0.0,
            "n_frames": 0,
            "n_correct": 0,
        }

    if frame_times_ns is None:
        frame_times_ns = {}
        for s in tracks:
            fi = s.get("frame_index")
            ts = s.get("timestamp_ns")
            if fi is not None and ts is not None and fi not in frame_times_ns:
                frame_times_ns[fi] = ts

    # 检查任一可评价标注是否缺少锚点时间
    for a in targets:
        fi = a.get("frame_index")
        if fi not in frame_times_ns:
            _err(f"可评价标注帧 {fi} 缺少锚点时间")

    sorted_frames = sorted(frame_times_ns.keys())
    n_total = len(sorted_frames)
    weights = {}
    if n_total == 1:
        weights[sorted_frames[0]] = 0.0
    elif n_total >= 2:
        weights[sorted_frames[0]] = max(0.0, (frame_times_ns[sorted_frames[1]] - frame_times_ns[sorted_frames[0]]) / 1e9)
        weights[sorted_frames[-1]] = max(0.0, (frame_times_ns[sorted_frames[-1]] - frame_times_ns[sorted_frames[-2]]) / 1e9)
        for idx in range(1, n_total - 1):
            prev_f = sorted_frames[idx - 1]
            next_f = sorted_frames[idx + 1]
            weights[sorted_frames[idx]] = max(0.0, (frame_times_ns[next_f] - frame_times_ns[prev_f]) / (2.0 * 1e9))

    # 建立 (track_id, frame_index) -> TrackState 索引
    track_map = {}
    for s in tracks:
        tid = s.get("track_id")
        fi = s.get("frame_index")
        if tid is not None and fi is not None:
            track_map[(tid, fi)] = s

    # 保证同一目标同一帧只计一次
    seen = set()
    eval_targets = []
    for a in targets:
        key = (a.get("target_key"), a.get("frame_index"))
        if key in seen:
            continue
        seen.add(key)
        eval_targets.append(a)

    denom_s = 0.0
    correct_s = 0.0
    n_frames = 0
    n_correct = 0

    for a in eval_targets:
        fi = a["frame_index"]
        w = weights[fi]
        denom_s += w
        n_frames += 1

        lookup_id = a.get("identity_ref") if (require_identity and a.get("identity_ref") is not None) else a.get("target_key")
        s = track_map.get((lookup_id, fi))

        ok = False
        if s is not None and s.get("status") == "observed" and s.get("chip_xy_mm") is not None:
            dx = s["chip_xy_mm"][0] - a["ref_xy_mm"][0]
            dy = s["chip_xy_mm"][1] - a["ref_xy_mm"][1]
            if math.hypot(dx, dy) <= tol_mm:
                ok = True

        if ok:
            correct_s += w
            n_correct += 1

    return {
        "coverage": (correct_s / denom_s) if denom_s > 0 else None,
        "correct_s": correct_s,
        "denom_s": denom_s,
        "n_frames": n_frames,
        "n_correct": n_correct,
    }


def state_truthfulness_violations(tracks, annotations):
    """状态真实性审计：人工判定 all_blocked 的帧仍输出 observed 的记录。

    违反 docs/技术约定"全部视角不可见时不输出实测"的硬约束，逐条返回
    (track_dict, annotation_dict) 元组列表，供报告定位到帧。
    """
    _check_records(annotations, "annotations", "annotation")
    blocked = {}
    for a in annotations:
        if (a.get("camera_id") == "*" and a.get("occlusion") == "all_blocked"
                and a.get("label_state") == "confirmed"):
            blocked[(a["session_id"], a["frame_index"])] = a
    if not blocked:
        return []
    _check_records(tracks, "tracks", "track")
    out = []
    for t in tracks:
        key = (t["session_id"], t["frame_index"])
        if key in blocked and t["status"] == "observed":
            out.append((t, blocked[key]))
    return out


def id_event_counts(tracks):
    """事件计数：reassign/split/merge 单列，另计 identity_ambiguous 帧数。"""
    _check_records(tracks, "tracks", "track")
    events = Counter()
    ambiguous = 0
    for t in tracks:
        if t.get("event"):
            events[t["event"]] += 1
        if t.get("identity_ambiguous"):
            ambiguous += 1
    return {"events": dict(events), "identity_ambiguous_frames": ambiguous}


def source_camera_fractions(tracks):
    """视角贡献：observed 状态的实测来源相机占比（source_obs_ids 前缀）。

    一帧多来源时按每帧计 1/len(source_obs_ids) 权重，合计为 1。
    """
    groups = group_tracks(tracks)
    weight = Counter()
    total = 0
    for states in groups.values():
        for s in states:
            srcs = s.get("source_obs_ids") or []
            if s["status"] == "observed" and srcs:
                total += 1
                cams = {o.split(":", 1)[0] for o in srcs if ":" in o}
                for c in cams:
                    weight[c] += 1.0 / len(srcs)
    if total == 0:
        return {"n_observed": 0, "by_camera": {}}
    return {"n_observed": total,
            "by_camera": {c: w / total for c, w in weight.items()}}
