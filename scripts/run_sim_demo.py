# -*- coding: utf-8 -*-
"""run_sim_demo.py — 仿真端到端演示：合成会话 → 融合 → 指标 → 图表。

产物（全部落在 outputs/sim/<session_id>/ 与 outputs/figures/）：
    session.json / index.jsonl / C3,C5/observations.jsonl / annotations.jsonl
    tracks.jsonl / report.json / report.md
    outputs/figures/sim_demo_trajectory.png   轨迹+遮挡带+三态时序
    outputs/figures/sim_demo_chipmap.png      四个关键拍的芯片地图快照

声明：这是管线自测演示，数据是仿真器生成的，不是实验数据、不是性能结论。
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np  # noqa: E402

from mvf.schema import (AnnotationRecord, FramePacket, Observation,  # noqa: E402
                        TrackState, write_jsonl)
from mvf.schema import CameraRecord, SessionMeta  # noqa: E402
from mvf.simulate import SimDroplet, default_two_cam_config, simulate  # noqa: E402
from mvf.fusion import FusionConfig, fuse_observations  # noqa: E402
from mvf.metrics import (correct_measured_coverage, id_event_counts,  # noqa: E402
                         interruptions, longest_interruption_s,
                         source_camera_fractions, state_truthfulness_violations)

SID = "20261031_s99_simdemo"
OUT_DIR = PROJECT_ROOT / "outputs" / "sim" / SID
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

OCC = {"C3": [(40, 89)], "C5": [(70, 89)]}   # C3 先被挡 50 拍，70-89 全遮挡
# 运动范围必须落在真实芯片内：128×0.25mm = 32mm 见方
DROPS = [
    SimDroplet("D1", "open", [(0, 4, 8), (10, 28, 8)]),
    SimDroplet("D2", "open", [(0, 4, 24), (10, 26, 20)]),
]


def write_session_files(res, cfg):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = SessionMeta(
        session_id=SID, date="2026-10-31",
        cameras=[CameraRecord(camera_id=c, role="droplet_observation",
                              mount="fixed", model="SIM-CA050",
                              device_serial=f"SIM{c}", fps=15.0,
                              timestamp_source="host_receive")
                 for c in sorted(res["frames"])],
        operator="simulator", chip_id="SIM-CHIP", assembly="sim",
        lighting="sim", regions_covered=["open"],
        time_sync={"method": "software",
                   "note": "仿真时钟，C5 慢 3ms + 抖动"},
        notes="仿真演示会话：非实验数据",
    )
    (OUT_DIR / "session.json").write_text(
        json.dumps(meta.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8")

    # 合成暗场小图（64×48 PNG，亮斑=液滴投影），让回放/视频导出可端到端运行。
    # 真实采集时这里就是原始 Bayer；仿真用 PNG 只是演示。
    import cv2
    from mvf.geometry import invert_H, apply_H
    truth_by_frame = {}
    for t in res["truth"]:
        truth_by_frame.setdefault(t["frame_index"], []).append(t)
    for c in sorted(res["frames"]):
        H_img = invert_H(cfg.H_true[c])
        (OUT_DIR / c).mkdir(parents=True, exist_ok=True)
        for pkt in res["frames"][c]:
            fi = pkt["frame_index"]
            img = np.full((48, 64, 3), 20, dtype=np.uint8)
            for t in truth_by_frame.get(fi, []):
                px = apply_H(H_img, [(t["x_mm"], t["y_mm"])])[0]
                if 0 <= px[0] < 64 and 0 <= px[1] < 48:
                    cv2.circle(img, (int(px[0]), int(px[1])), 4, (210, 210, 210), -1)
            rel = f"outputs/sim/{SID}/{c}/{fi:06d}.png"
            # cv2.imwrite 对中文路径静默失败（项目根含中文，manifest 已知坑），
            # 一律 imencode + tofile。
            ok, buf = cv2.imencode(".png", img)
            if not ok:
                raise RuntimeError(f"PNG 编码失败: {rel}")
            buf.tofile(str(OUT_DIR / c / f"{fi:06d}.png"))
            pkt["image_path"] = rel
            pkt["pixel_format"] = "BGR8"

    frames = [p for c in sorted(res["frames"]) for p in res["frames"][c]]
    write_jsonl(OUT_DIR / "index.jsonl",
                [FramePacket.from_dict(p) for p in frames])
    for c, obs in res["observations"].items():
        write_jsonl(OUT_DIR / f"{c}" / "observations.jsonl",
                    [Observation.from_dict(o) for o in obs])
    write_jsonl(OUT_DIR / "annotations.jsonl",
                [AnnotationRecord.from_dict(a) for a in res["annotations"]])


def map_truth_to_tracks(res, out):
    """演示用身份对齐：融合轨迹 ↔ 仿真液滴（按观测时段位置中位数最近）。

    真实实验里身份对齐必须由标注提供，不能用这种方式——此处仅用于演示指标。
    """
    truth_by_name = {}
    for t in res["truth"]:
        truth_by_name.setdefault(t["droplet"], []).append((t["x_mm"], t["y_mm"]))
    mapping = {}
    for tid in out.tracks:
        ss = [s for s in out.states
              if s["track_id"] == tid and s["status"] == "observed"]
        if not ss:
            continue
        med = np.median([[s["chip_xy_mm"][0], s["chip_xy_mm"][1]] for s in ss],
                        axis=0)
        best = min(truth_by_name,
                   key=lambda n: np.hypot(med[0] - np.mean([p[0] for p in truth_by_name[n]]),
                                          med[1] - np.mean([p[1] for p in truth_by_name[n]])))
        mapping[tid] = best
    return mapping


def compute_metrics(res, out, mapping):
    anns = []
    for a in res["annotations"]:
        if a.get("target_key") in mapping.values():
            tid = next(k for k, v in mapping.items() if v == a["target_key"])
            a = dict(a)
            a["target_key"] = tid
            a["identity_ref"] = tid
            anns.append(a)
    coverage = {}
    for tid, name in mapping.items():
        coverage[name] = correct_measured_coverage(
            [s for s in out.states if s["track_id"] == tid],
            anns, tol_mm=0.5)
    truth = {}
    for t in res["truth"]:
        truth.setdefault(t["frame_index"], {})[t["droplet"]] = (t["x_mm"], t["y_mm"])
    errs = []
    for s in out.states:
        if s["status"] != "observed":
            continue
        name = mapping.get(s["track_id"])
        ref = truth.get(s["frame_index"], {}).get(name)
        if ref:
            errs.append(np.hypot(s["chip_xy_mm"][0] - ref[0],
                                 s["chip_xy_mm"][1] - ref[1]))
    report = {
        "coverage_by_droplet": coverage,
        "localization_error_mm": {
            "n": len(errs), "median": float(np.median(errs)),
            "p95": float(np.percentile(errs, 95)),
            "max": float(np.max(errs))},
        "longest_interruption_s": longest_interruption_s(out.states),
        "interruptions": {tid: interruptions([s for s in out.states
                                              if s["track_id"] == tid])
                          for tid in out.tracks},
        "events": id_event_counts(out.states),
        "source_fractions": source_camera_fractions(out.states),
        "truthfulness_violations": len(
            state_truthfulness_violations(out.states, res["annotations"])),
        "fusion_warnings": out.warnings,
        "tracks": out.tracks,
    }
    return report, anns, errs


def fig_trajectory(res, out, mapping):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=False,
                             gridspec_kw={"height_ratios": [2, 1]})
    ax = axes[0]
    colors = {"D1": "tab:blue", "D2": "tab:green"}
    for tid, name in mapping.items():
        ss = sorted([s for s in out.states if s["track_id"] == tid],
                    key=lambda s: s["frame_index"])
        obs_f = [s["frame_index"] for s in ss if s["status"] == "observed"]
        obs_xy = [s["chip_xy_mm"] for s in ss if s["status"] == "observed"]
        pre_xy = [s["chip_xy_mm"] for s in ss if s["status"] != "observed"
                  and s["chip_xy_mm"]]
        truth = {t["frame_index"]: (t["x_mm"], t["y_mm"])
                 for t in res["truth"] if t["droplet"] == name}
        tf = sorted(truth)
        ax.plot([truth[f][0] for f in tf], [truth[f][1] for f in tf],
                ":", color=colors[name], alpha=0.5, label=f"{name} 真值")
        ax.plot([p[0] for p in obs_xy], [p[1] for p in obs_xy], "-",
                color=colors[name], label=f"{name} 融合实测 ({tid})")
        if pre_xy:
            ax.plot([p[0] for p in pre_xy], [p[1] for p in pre_xy], "x",
                    color="gray", alpha=0.6,
                    label="预测/未知（灰色叉）" if tid == list(mapping)[0] else None)
    ax.set_ylabel("芯片 Y (mm)")
    ax.set_xlabel("芯片 X (mm)")
    ax.set_title("M3 行为演示：C3 被挡→C5 接续同 ID；全遮挡→预测/未知（灰叉，时序见下图）；恢复→同 ID 实测")
    ax.legend(fontsize=8)
    ax.set_aspect("equal")

    ax2 = axes[1]
    for tid, name in mapping.items():
        ss = sorted([s for s in out.states if s["track_id"] == tid],
                    key=lambda s: s["frame_index"])
        status_code = [{"observed": 2, "predicted": 1, "unknown": 0}[s["status"]]
                       for s in ss]
        fs = [s["frame_index"] for s in ss]
        ax2.step(fs, status_code, where="post", color=colors[name], label=name)
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(["unknown", "predicted", "observed"])
    ax2.axvspan(40, 89, color="orange", alpha=0.15)
    ax2.axvspan(70, 89, color="red", alpha=0.15)
    ax2.set_xlabel("帧号")
    ax2.set_ylabel("轨迹状态")
    ax2.set_ylim(-0.2, 2.4)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sim_demo_trajectory.png", dpi=130)
    plt.close(fig)


def fig_chipmap(res, out, mapping, geom_pitch=0.25):
    """四个关键拍的芯片地图快照：全芯片电极网格 + 液滴位置 + 观测来源。

    坐标即真实芯片平面：128×128 电极、0.25mm 间距（32mm 见方）。
    """
    key_frames = [30, 55, 80, 110]
    titles = ["f30 双路正常", "f55 仅 C3 被挡(C5 接续)",
              "f80 全遮挡(预测/未知)", "f110 恢复(同 ID)"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
    truth_by_frame = {}
    for t in res["truth"]:
        truth_by_frame.setdefault(t["frame_index"], {})[t["droplet"]] = \
            (t["x_mm"], t["y_mm"])
    from mvf.chip import ChipGeometry
    geom = ChipGeometry()
    chip = geom.n_cols * geom.pitch_mm          # 32mm，与电极映射模块同源
    grid = np.arange(0, chip + geom.pitch_mm, geom.pitch_mm * 4)
    for ax, fi, title in zip(axes, key_frames, titles):
        for g in grid:
            ax.plot([0, chip], [g, g], color="0.92", lw=0.3, zorder=0)
            ax.plot([g, g], [0, chip], color="0.92", lw=0.3, zorder=0)
        ax.add_patch(plt.Rectangle((0, 0), chip, chip, fill=False,
                                   edgecolor="0.6", lw=0.8))
        states = [s for s in out.states
                  if s["frame_index"] == fi and s["track_id"] in mapping]
        for s in states:
            name = mapping[s["track_id"]]
            xy = s["chip_xy_mm"] or truth_by_frame.get(fi, {}).get(name)
            if xy is None:
                continue
            color = {"observed": "tab:blue", "predicted": "orange",
                     "unknown": "gray"}[s["status"]]
            src = "+".join(sorted({o.split(":")[0] for o in s["source_obs_ids"]})) \
                if s["source_obs_ids"] else s["status"]
            ax.plot(xy[0], xy[1], "o", color=color, ms=10, zorder=3)
            ax.annotate(f"{name}\n{src}", xy, fontsize=7,
                        textcoords="offset points", xytext=(6, 6), zorder=4)
        ax.set_xlim(-1, chip + 1)
        ax.set_ylim(-1, chip + 1)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("X (mm)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("Y (mm)")
    fig.suptitle("芯片地图快照（蓝=实测，橙=预测，灰=未知；标注=液滴名/来源相机；"
                 "网格=电极阵列 128×128@0.25mm）", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sim_demo_chipmap.png", dpi=130)
    plt.close(fig)


def main():
    print("== 仿真会话生成 ==")
    cfg = default_two_cam_config(session_id=SID, occlusion=OCC, droplets=DROPS)
    res = simulate(cfg)
    write_session_files(res, cfg)
    print(f"会话文件 → {OUT_DIR}")

    print("== 融合 ==")
    out = fuse_observations(SID, res["observations"], res["frames"],
                            FusionConfig())
    write_jsonl(OUT_DIR / "tracks.jsonl",
                [TrackState.from_dict(s) for s in out.states])
    mapping = map_truth_to_tracks(res, out)
    print(f"身份对齐（演示用）: {mapping}")

    print("== 指标 ==")
    report, _anns, errs = compute_metrics(res, out, mapping)
    report["session_id"] = SID
    report["identity_mapping_sim_only"] = mapping
    (OUT_DIR / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")

    lines = [f"# 仿真演示报告 — {SID}", "",
             "> 管线自测演示。数据由 `mvf.simulate` 生成，",
             "> 不是实验数据、不是性能结论。", "",
             "## 行为结果", ""]
    for tid, name in mapping.items():
        info = out.tracks[tid]
        lines.append(f"- **{name} → {tid}**：观测 {info['n_obs']} 拍，"
                     f"末态 {info['last_status']}")
    cov = report["coverage_by_droplet"]
    for name, c in cov.items():
        lines.append(f"- {name} 主要终点覆盖率（C3 被挡且 C5 有效时段，容差 0.5mm）: "
                     f"{c['coverage']:.3f}（{c['n_correct']}/{c['n_frames']} 拍）")
    e = report["localization_error_mm"]
    lines += ["", "## 定位误差（相对仿真真值）", "",
              f"- n={e['n']}，中位数 {e['median']:.3f} mm，"
              f"P95 {e['p95']:.3f} mm，最大 {e['max']:.3f} mm", "",
              "## 状态与身份", "",
              f"- 最长实测中断：{report['longest_interruption_s']:.2f} s",
              f"- 事件计数：{report['events']}",
              f"- 来源占比：{report['source_fractions']}",
              f"- 状态真实性违规（全遮挡仍输出 observed）："
              f"{report['truthfulness_violations']} 条", "",
              "## 融合器告警", ""]
    lines += [f"- {w}" for w in report["fusion_warnings"]] or ["- 无"]
    (OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    print("== 图表 ==")
    fig_trajectory(res, out, mapping)
    fig_chipmap(res, out, mapping)
    print(f"图表 → {FIG_DIR / 'sim_demo_trajectory.png'} / sim_demo_chipmap.png")


if __name__ == "__main__":
    main()
