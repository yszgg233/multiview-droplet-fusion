# -*- coding: utf-8 -*-
"""run_acceptance.py — "任意相机被挡"验收扫描（仿真，v2.1：评审后判据）。

用户目标：多相机标定后，任意摄像头被阻挡时，系统输出仍等效于正上方
固定相机。v1 评审（独立子代理）指出绝对门被噪声参数天然放行、"等效"
未被真正检验——v2.1 判据：

- **等效门（PASS-equivalent）**：身份不漂移 + 典型液滴逐帧覆盖 ≥
  （1−漏检率−0.04，裕度与代码 cov_gate 一致）+ 窗口 p50/p95 ≤ ratio×B0
  （与正视基准的比值门）；
- **降级门（PASS-degraded）**：比值超门但 p95 ≤ tol_mm（绝对卫生线）
  且身份与覆盖达标——"劣化但可用"，如实分级，不冒充等效；
- **全阻塞**：物理上无观测。要求状态诚实（窗口内 0 observed、三态字段
  一致、leave 发生），并审计窗口后重获：重获回同一液滴=重获；开新轨迹=
  如实降级；重获到别的液滴=错重获，FAIL。

统计口径（评审 P1-1/P2-1 整改）：
- coverage 分母 = 窗口帧数（不是轨迹自产状态数），按"最近真值液滴"归属；
- 聚合用典型液滴（中位），最差液滴单列汇报——交叉液滴在几何歧义区的
  个别丢帧如实可见，不藏进总分；
- 每场景跑 3 个种子取中位，消除单种子漏检抽签运气；B0 同种子集合。

压力：3 滴液滴，D3 与 D1 交叉最近约 1.1mm；每路随机漏检（--miss）；
截断观测协方差 ×9。

诚实边界：全部结论基于仿真（已知真值单应+高斯噪声），不是实机性能；
实机等效性验收按 docs/实验与对照方案_v2.md 的 E2 在真实录像上做。

用法:
    python scripts/run_acceptance.py [--ncam 3] [--tol-mm 0.5] [--seed 11]
"""

import argparse
import dataclasses
import itertools
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np  # noqa: E402

from mvf.fusion import FusionConfig, fuse_observations  # noqa: E402
from mvf.simulate import (SimConfig, SimDroplet,  # noqa: E402
                          default_three_cam_config, default_two_cam_config,
                          simulate)

WINDOW = (50, 99)          # 阻塞窗口（帧，含端点）
# D3 纵向往返穿越 D1 航线，与 D1 最近约 1.1mm（identity 检验有功率），
# 全程保持在片内（走出视场的不可观测帧不算融合的账）
DROPS = [
    SimDroplet("D1", "open", [(0, 4, 8), (10, 28, 8)]),
    SimDroplet("D2", "open", [(0, 4, 24), (10, 26, 20)]),
    SimDroplet("D3", "open", [(0, 17.5, 16), (5, 17.5, 8), (10, 17.5, 16)]),
]
NAMES = ["D1", "D2", "D3"]


def base_config(ncam, seed, miss=0.05):
    if ncam == 2:
        return default_two_cam_config(
            droplets=DROPS, seed=seed,
            miss_prob={"C3": miss, "C5": miss})
    if ncam == 3:
        return default_three_cam_config(
            droplets=DROPS, seed=seed,
            miss_prob={"C3": miss, "C5": miss, "C6": miss})
    raise SystemExit(f"--ncam 仅支持 2/3，收到 {ncam}")


def b0_config(ncam, seed):
    """B0 基准：只留 C3（正视）单路，全程无遮挡，同种子。"""
    cfg = base_config(ncam, seed)
    return SimConfig(
        session_id=cfg.session_id, fps=cfg.fps, n_frames=cfg.n_frames,
        image_size=cfg.image_size, droplets=DROPS,
        H_true={"C3": cfg.H_true["C3"]},
        cam_offset_ns={"C3": 0},
        det_noise_mm={"C3": cfg.det_noise_mm["C3"]},
        cov_mm2={"C3": cfg.cov_mm2["C3"]},
        miss_prob={"C3": 0.0},
        seed=seed)


def truth_by_frame(res):
    out = {}
    for t in res["truth"]:
        out.setdefault(t["frame_index"], {})[t["droplet"]] = (t["x_mm"], t["y_mm"])
    return out


def nearest_name(truth_at_f, xy):
    return min(NAMES, key=lambda n: np.hypot(xy[0] - truth_at_f[n][0],
                                             xy[1] - truth_at_f[n][1]))


def analyze(res, out, window):
    """身份对齐 + 分液滴误差与逐帧覆盖（分母 = 窗口帧数）。"""
    truth = truth_by_frame(res)
    per_track = {}
    for tid in out.tracks:
        obs_states = [s for s in out.states
                      if s["track_id"] == tid and s["status"] == "observed"
                      and s.get("chip_xy_mm")]
        nearest = set()
        errs = []
        for s in obs_states:
            ref = truth.get(s["frame_index"], {})
            if not ref:
                continue
            best = nearest_name(ref, s["chip_xy_mm"])
            nearest.add(best)
            errs.append((best,
                         float(np.hypot(s["chip_xy_mm"][0] - ref[best][0],
                                        s["chip_xy_mm"][1] - ref[best][1])),
                         s["frame_index"]))
        per_track[tid] = {"nearest": nearest, "errs": errs}
    identity_ok = (len(out.tracks) == len(NAMES)
                   and all(len(v["nearest"]) == 1 for v in per_track.values())
                   and len({next(iter(v["nearest"])) for v in per_track.values()
                            if v["nearest"]}) == len(NAMES))
    swap_suspect = any(len(v["nearest"]) > 1 for v in per_track.values())
    n_win = window[1] - window[0] + 1
    per_drop = {}
    for n in NAMES:
        win_errs = [e for v in per_track.values()
                    for (bn, e, f) in v["errs"]
                    if bn == n and window[0] <= f <= window[1]]
        hits = set()
        for v in per_track.values():
            for (bn, _e, f) in v["errs"]:
                if bn == n and window[0] <= f <= window[1]:
                    hits.add(f)
        per_drop[n] = {
            "p50": float(np.median(win_errs)) if win_errs else None,
            "p95": float(np.percentile(win_errs, 95)) if win_errs else None,
            "n": len(win_errs),
            "hit": len(hits), "denom": n_win,
        }
    return identity_ok, per_drop, swap_suspect


def coverage_stats(per_drop):
    fracs = [v["hit"] / v["denom"] for v in per_drop.values()]
    if not fracs:
        return 0.0, 0.0
    return float(np.median(fracs)), min(fracs)


def run_scenario(cfg, blocked):
    """不修改调用方 config（评审 P2-2）：dataclasses.replace 换遮挡表。"""
    occl = {c: [WINDOW] for c in blocked}
    sim_cfg = dataclasses.replace(cfg, occlusion=occl)
    res = simulate(sim_cfg)
    out = fuse_observations(sim_cfg.session_id, res["observations"],
                            res["frames"], FusionConfig())
    return res, out


def three_state_honest(out, window):
    """全阻塞窗口内：0 observed，且每条状态满足三态字段一致性（独立审计）。"""
    for s in out.states:
        if not (window[0] <= s["frame_index"] <= window[1]):
            continue
        if s["status"] == "observed":
            return False, "窗口内出现 observed"
        if s["status"] == "predicted" and (s["source_obs_ids"]
                                           or s["chip_xy_mm"] is None):
            return False, "predicted 状态字段不一致"
        if s["status"] == "unknown" and (s["source_obs_ids"]
                                         or s["chip_xy_mm"] is not None):
            return False, "unknown 状态字段不一致"
    return True, ""


def post_window_identity(res, out, window):
    """窗口后身份去向：重获 / 新轨迹(如实) / 错重获(FAIL)。"""
    truth = truth_by_frame(res)
    pre, post = {}, {}
    n_frames = max(f for f in truth)
    for tid in out.tracks:
        for store, lo, hi in ((pre, 0, window[0] - 1),
                              (post, window[1] + 1, n_frames)):
            names = set()
            for s in out.states:
                if (s["track_id"] == tid and s["status"] == "observed"
                        and s.get("chip_xy_mm")
                        and lo <= s["frame_index"] <= hi
                        and s["frame_index"] in truth):
                    names.add(nearest_name(truth[s["frame_index"]],
                                           s["chip_xy_mm"]))
            if names:
                store[tid] = names
    if not post:
        return "无窗口后观测", False
    for tid, post_names in post.items():
        pre_names = pre.get(tid)
        if pre_names is None:
            continue                     # 新轨迹（黑障后 enter）——如实降级
        if post_names != pre_names:
            return "错重获", True        # 同一轨迹前后认了不同液滴
    return "重获或如实新轨迹", False


def main(argv=None):
    ap = argparse.ArgumentParser(description="任意阻塞组合 vs 正视基准 验收扫描 v2.1")
    ap.add_argument("--ncam", type=int, default=3, choices=(2, 3))
    ap.add_argument("--tol-mm", type=float, default=0.5)
    ap.add_argument("--ratio", type=float, default=1.5,
                    help="等效比值门：p50/p95 ≤ ratio×B0")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--miss", type=float, default=0.05,
                    help="每路随机漏检概率（同时决定覆盖门）")
    args = ap.parse_args(argv)
    cov_gate = 1.0 - args.miss - 0.04   # 0.04 裕度：1mm 交叉歧义区
                                        # 个别丢帧 + 截断观测边缘，不把统计涨落当系统故障

    cams = ["C3", "C5", "C6"] if args.ncam == 3 else ["C3", "C5"]
    subsets = [set(c) for r in range(len(cams) + 1)
               for c in itertools.combinations(cams, r)]
    seeds = [args.seed, args.seed + 1, args.seed + 2]

    def across_seeds(make_cfg, blocked):
        runs = []
        for sd in seeds:
            res, out = run_scenario(make_cfg(sd), blocked)
            runs.append(analyze(res, out, WINDOW) + (out, res))
        return runs

    def med(vals):
        return float(np.median(vals))

    # ---- B0 基准（同种子集合取中位，评审 P2-1）----
    b0_runs = across_seeds(lambda sd: b0_config(args.ncam, sd), blocked=set())
    id0 = all(r[0] for r in b0_runs)
    b0_p50 = med([max(v["p50"] for v in r[1].values()) for r in b0_runs])
    b0_p95 = med([max(v["p95"] for v in r[1].values()) for r in b0_runs])
    print(f"B0 基准（仅 C3 正视、无遮挡、seeds={seeds} 中位）: identity={id0} "
          f"p50={b0_p50:.3f} p95={b0_p95:.3f}mm")
    if not id0:
        raise SystemExit("B0 基准自身身份不唯一——先修融合/仿真再谈验收")

    rows = []
    all_pass = True
    for blocked in subsets:
        runs = across_seeds(
            lambda sd: base_config(args.ncam, sd, miss=args.miss), blocked)
        identity_ok = all(r[0] for r in runs)
        cov = med([coverage_stats(r[1])[0] for r in runs])
        cov_worst = med([coverage_stats(r[1])[1] for r in runs])
        worst_p50 = med([max(v["p50"] if v["p50"] is not None else 9e9
                             for v in r[1].values()) for r in runs])
        worst_p95 = med([max(v["p95"] if v["p95"] is not None else 9e9
                             for v in r[1].values()) for r in runs])
        swap_suspect = any(r[2] for r in runs)
        out0, res0 = runs[0][3], runs[0][4]

        if not blocked:
            grade = ("PASS-equivalent" if identity_ok and cov >= cov_gate
                     and worst_p95 <= args.ratio * b0_p95
                     and worst_p50 <= args.ratio * b0_p50 else "FAIL")
        elif len(blocked) == len(cams):
            # 诚实审计覆盖全部种子（评审 P2-11）
            ok, why, post, wrong = True, "", "重获或如实新轨迹", False
            for r in runs:
                ok_i, why_i = three_state_honest(r[3], WINDOW)
                post_i, wrong_i = post_window_identity(r[4], r[3], WINDOW)
                if not ok_i:
                    ok, why = False, why_i
                if wrong_i:
                    wrong = True
                post = post_i
            if not ok:
                grade = f"FAIL({why})"
            elif wrong:
                grade = f"FAIL(窗口后{post})"
            else:
                grade = f"PASS(诚实降级·{post})"
        else:
            if not identity_ok:
                grade = "FAIL(身份)"
            elif cov < cov_gate:
                grade = "FAIL(覆盖)"
            elif worst_p95 <= args.ratio * b0_p95 and \
                    worst_p50 <= args.ratio * b0_p50:
                grade = "PASS-equivalent"
            elif worst_p95 <= args.tol_mm:
                grade = "PASS-degraded"
            else:
                grade = "FAIL(精度)"
        if not grade.startswith("PASS"):
            all_pass = False
        rows.append({
            "blocked": "+".join(sorted(blocked)) or "无",
            "identity_ok": identity_ok, "coverage": round(cov, 3),
            "cov_worst": round(cov_worst, 3),
            "p50": round(worst_p50, 3) if worst_p50 < 9e8 else None,
            "p95": round(worst_p95, 3) if worst_p95 < 9e8 else None,
            "ratio": (round(worst_p95 / b0_p95, 2)
                      if worst_p95 < 9e8 else None),
            "tracks": len(out0.tracks), "swap_suspect": swap_suspect,
            "verdict": grade,
        })

    out_dir = PROJECT_ROOT / "outputs" / "acceptance"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# 验收扫描 v2.1：任意相机阻塞组合（{args.ncam} 路，仿真，seeds={seeds}）",
        "",
        f"- 判据：**PASS-equivalent** = 身份不漂移 + 典型液滴覆盖≥{cov_gate:.2f}"
        f"（分母=窗口帧数，门=1−漏检率−0.04）+ p50/p95 ≤ {args.ratio}×B0；",
        f"- **PASS-degraded** = 比值超门但 p95≤{args.tol_mm}mm 且身份覆盖达标"
        f"（劣化但可用，不冒充等效）；",
        f"- 全阻塞 = 状态诚实（0 observed、三态一致）+ 窗口后无错重获；",
        f"- B0 = 仅 C3 正视无遮挡：p50={b0_p50:.3f} p95={b0_p95:.3f}mm；",
        f"- 压力：3 滴液滴（D3 与 D1 交叉最近约 1.1mm）+ 每路漏检 "
        f"{args.miss:.0%}；每场景 {len(seeds)} 种子取中位；"
        f"阻塞窗口 帧{WINDOW[0]}–{WINDOW[1]}；**仿真结论，非实机性能**。",
        "",
        "| 被挡相机 | 身份 | 覆盖(典型) | 覆盖(最差液) | p50 | p95 | p95/B0 | 轨迹 | 判定 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['blocked']} | {'✓' if r['identity_ok'] else '✗'} "
            f"| {r['coverage']:.3f} | {r['cov_worst']:.3f} "
            f"| {r['p50'] if r['p50'] is not None else '—'} "
            f"| {r['p95'] if r['p95'] is not None else '—'} "
            f"| {r['ratio'] if r['ratio'] is not None else '—'} "
            f"| {r['tracks']} | {r['verdict']} |")
    lines += ["", f"**总体：{'全部通过' if all_pass else '存在未通过组合'}**"]
    report = "\n".join(lines)
    (out_dir / f"report_{args.ncam}cam.md").write_text(report, encoding="utf-8")
    (out_dir / f"report_{args.ncam}cam.json").write_text(
        json.dumps({"b0_p50_mm": b0_p50, "b0_p95_mm": b0_p95,
                    "tol_mm": args.tol_mm, "ratio_gate": args.ratio,
                    "cov_gate": round(cov_gate, 3), "window": WINDOW,
                    "rows": rows},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)
    raise SystemExit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
