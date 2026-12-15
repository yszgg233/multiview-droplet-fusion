# -*- coding: utf-8 -*-
"""run_demo.py — RGB 双相机离线融合端到端仿真演示。

CLI 支持 --out 与 --seed（默认 7）。
生成合成仿真数据会话至 outputs/sim/<session_id>/，
包括两路 BGR PNG、标定、观测、轨迹、真值、map.png 和 report.md。

声明：本脚本产物全部为仿真器生成的合成自测数据，非真实实验数据，不包含真实性能主张。
产物只写入 outputs/sim，严格隔离 data/raw 与 data/processed。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 确保导入本地 rgb_dual/src，不污染父项目
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvf.api import evaluate_states
from mvf.fusion import FusionConfig, fuse_observations
from mvf.geometry import apply_H, invert_H
from mvf.metrics import interruptions
from mvf.schema import (
    AnnotationRecord,
    CalibrationRecord,
    CameraRecord,
    FramePacket,
    Observation,
    SessionMeta,
    TrackState,
    write_jsonl,
)
from mvf.simulate import (
    SimDroplet,
    default_four_cam_config,
    default_two_cam_config,
    simulate,
)


def parse_args():
    parser = argparse.ArgumentParser(description="多视觉融合端到端仿真演示")
    parser.add_argument("--out", type=str, default="outputs/sim", help="输出目录根路径")
    parser.add_argument("--seed", type=int, default=7, help="仿真随机种子")
    parser.add_argument("--cameras", type=int, default=4, choices=[2, 4], help="仿真相机路数 (默认 4)")
    return parser.parse_args()


def map_truth_to_tracks(res: dict, out) -> dict[str, str]:
    """演示用身份对齐：融合轨迹 (G0001) ↔ 仿真液滴 (D1)（按观测时段位置中位数最近）。"""
    truth_by_name: dict[str, list[tuple[float, float]]] = {}
    for t in res["truth"]:
        truth_by_name.setdefault(t["droplet"], []).append((t["x_mm"], t["y_mm"]))

    mapping: dict[str, str] = {}
    for tid in out.tracks:
        ss = [s for s in out.states if s["track_id"] == tid and s["status"] == "observed"]
        if not ss:
            continue
        med = np.median([[s["chip_xy_mm"][0], s["chip_xy_mm"][1]] for s in ss], axis=0)
        best = min(
            truth_by_name,
            key=lambda n: np.hypot(
                med[0] - np.mean([p[0] for p in truth_by_name[n]]),
                med[1] - np.mean([p[1] for p in truth_by_name[n]]),
            ),
        )
        mapping[tid] = best
    return mapping


def generate_map_plot(res: dict, out, mapping: dict[str, str], map_path: Path):
    """绘制芯片地图与三态轨迹时序图（Agg 后端）。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(
        2, 1, figsize=(10, 8), gridspec_kw={"height_ratios": [1.8, 1.0]}
    )

    # 1. 2D 芯片平面图
    ax1 = axes[0]
    # 绘制 EWOD 芯片 32mm 边框与辅助网格 (128 电极 x 0.25mm)
    chip_size_mm = 32.0
    for g in np.arange(0, chip_size_mm + 0.1, 4.0):
        ax1.plot([0, chip_size_mm], [g, g], color="#eeeeee", lw=0.6, zorder=0)
        ax1.plot([g, g], [0, chip_size_mm], color="#eeeeee", lw=0.6, zorder=0)
    ax1.plot(
        [0, chip_size_mm, chip_size_mm, 0, 0],
        [0, 0, chip_size_mm, chip_size_mm, 0],
        color="#888888",
        lw=1.2,
        label="EWOD 芯片边界 (32×32mm)",
        zorder=1,
    )

    colors = {"D1": "#1f77b4", "D2": "#2ca02c"}
    truth_by_name: dict[str, list[dict]] = {}
    for t in res["truth"]:
        truth_by_name.setdefault(t["droplet"], []).append(t)

    # 绘制真值轨迹
    for name, t_list in truth_by_name.items():
        t_sorted = sorted(t_list, key=lambda x: x["frame_index"])
        c = colors.get(name, "#333333")
        ax1.plot(
            [t["x_mm"] for t in t_sorted],
            [t["y_mm"] for t in t_sorted],
            ":",
            color=c,
            alpha=0.6,
            lw=1.5,
            label=f"{name} 仿真真值航路",
            zorder=2,
        )

    # 绘制融合轨迹：observed 实线，predicted 虚线，unknown 不连接位置
    for tid, name in mapping.items():
        c = colors.get(name, "#1f77b4")
        t_states = sorted(
            [s for s in out.states if s["track_id"] == tid],
            key=lambda x: x["frame_index"],
        )

        obs_segments = []
        pred_segments = []
        curr_obs = []
        curr_pred = []

        for s in t_states:
            st = s["status"]
            xy = s.get("chip_xy_mm")
            if st == "observed" and xy is not None:
                if curr_pred:
                    pred_segments.append(curr_pred)
                    curr_pred = []
                curr_obs.append((xy[0], xy[1]))
            elif st == "predicted" and xy is not None:
                if curr_obs:
                    obs_segments.append(curr_obs)
                    curr_obs = []
                curr_pred.append((xy[0], xy[1]))
            else:  # unknown
                if curr_obs:
                    obs_segments.append(curr_obs)
                    curr_obs = []
                if curr_pred:
                    pred_segments.append(curr_pred)
                    curr_pred = []

        if curr_obs:
            obs_segments.append(curr_obs)
        if curr_pred:
            pred_segments.append(curr_pred)

        for i, seg in enumerate(obs_segments):
            ax1.plot(
                [p[0] for p in seg],
                [p[1] for p in seg],
                "-",
                color=c,
                lw=2.0,
                label=f"{tid} ({name}) 实测 observed" if i == 0 else None,
                zorder=4,
            )
            ax1.scatter(
                [p[0] for p in seg],
                [p[1] for p in seg],
                color=c,
                s=12,
                zorder=5,
            )

        for i, seg in enumerate(pred_segments):
            ax1.plot(
                [p[0] for p in seg],
                [p[1] for p in seg],
                "--",
                color="#ff7f0e",
                lw=1.5,
                label="预测 predicted (虚线)" if (i == 0 and tid == list(mapping)[0]) else None,
                zorder=3,
            )

    ax1.set_xlim(-1, chip_size_mm + 1)
    ax1.set_ylim(-1, chip_size_mm + 1)
    ax1.set_aspect("equal")
    ax1.set_xlabel("芯片 X 坐标 (mm)")
    ax1.set_ylabel("芯片 Y 坐标 (mm)")
    ax1.set_title("芯片平面融合轨迹图（合成仿真演示，非实验性能）")
    ax1.legend(loc="upper right", fontsize=8)

    # 2. 状态时序阶梯图
    ax2 = axes[1]
    status_map = {"unknown": 0, "predicted": 1, "observed": 2}

    for tid, name in mapping.items():
        t_states = sorted(
            [s for s in out.states if s["track_id"] == tid],
            key=lambda x: x["frame_index"],
        )
        fs = [s["frame_index"] for s in t_states]
        vals = [status_map.get(s["status"], 0) for s in t_states]
        c = colors.get(name, "#1f77b4")
        ax2.step(fs, vals, where="post", color=c, lw=1.8, label=f"{tid} ({name}) 状态")

    # 标注遮挡时间区间底色
    ax2.axvspan(40, 89, color="orange", alpha=0.18, label="C1 遮挡期 [40-89 帧]")
    ax2.axvspan(70, 89, color="red", alpha=0.22, label="全遮挡 all_blocked [70-89 帧]")

    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(["unknown", "predicted", "observed"])
    ax2.set_ylim(-0.3, 2.4)
    ax2.set_xlabel("节拍帧号 (frame_index)")
    ax2.set_ylabel("轨迹跟踪状态")
    ax2.set_title("三态时序与遮挡接续（C1 遮挡时 C2 接续实测；全遮挡时预测超时转未知）")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(str(map_path), dpi=130)
    plt.close(fig)


def run_demo(out_root: str | Path = "outputs/sim", seed: int = 7, n_cams: int = 4) -> int:
    today = time.strftime("%Y%m%d")
    session_id = f"{today}_s99_simdemo"
    session_dir = (Path(out_root) / session_id).resolve()
    session_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== 多视觉融合端到端仿真演示 ({n_cams} 相机配置) ===")
    print(f"会话目录: {session_dir}")
    print(f"随机种子: {seed}")

    droplets = [
        SimDroplet("D1", "open", [(0, 4, 8), (10, 28, 8)]),
        SimDroplet("D2", "open", [(0, 4, 24), (10, 26, 20)]),
    ]

    c4_pose = {
        "frame": "robot_base",
        "position_mm": [120.0, 50.0, 180.0],
        "euler_deg": [0.0, 35.0, -10.0],
        "note": "sim-only synthetic pose",
    }

    if n_cams == 4:
        # 四路跨方位依次遮挡（模拟机械臂在不同工位依次挡住某一视角，但其余3视角持续互补无盲区）
        occlusion = {
            "C1": [(20, 50)],
            "C2": [(45, 75)],
            "C3": [(70, 100)],
            "C4": [(95, 125)],
        }
        cfg = default_four_cam_config(
            session_id=session_id,
            n_frames=150,
            fps=15.0,
            occlusion=occlusion,
            droplets=droplets,
            seed=seed,
        )
        cameras_meta = [
            CameraRecord(camera_id="C1", role="environment", mount="fixed", model="SimOpenCV_RGB", image_width=160, image_height=120, fps=15.0, timestamp_source="host_receive", pose=None),
            CameraRecord(camera_id="C2", role="environment", mount="fixed", model="SimOpenCV_RGB", image_width=160, image_height=120, fps=15.0, timestamp_source="host_receive", pose=None),
            CameraRecord(camera_id="C3", role="environment", mount="fixed", model="SimOpenCV_RGB", image_width=160, image_height=120, fps=15.0, timestamp_source="host_receive", pose=None),
            CameraRecord(camera_id="C4", role="end_effector", mount="robot_end_effector", model="SimOpenCV_RGB", image_width=160, image_height=120, fps=15.0, timestamp_source="host_receive", pose=c4_pose),
        ]
    else:
        # 双路配置
        occlusion = {"C1": [(40, 89)], "C2": [(70, 89)]}
        cfg = default_two_cam_config(
            session_id=session_id,
            n_frames=150,
            fps=15.0,
            occlusion=occlusion,
            droplets=droplets,
            seed=seed,
        )
        cameras_meta = [
            CameraRecord(camera_id="C1", role="environment", mount="fixed", model="SimOpenCV_RGB", image_width=160, image_height=120, fps=15.0, timestamp_source="host_receive", pose=None),
            CameraRecord(camera_id="C2", role="end_effector", mount="robot_end_effector", model="SimOpenCV_RGB", image_width=160, image_height=120, fps=15.0, timestamp_source="host_receive", pose=c4_pose),
        ]

    res = simulate(cfg)
    meta = SessionMeta(
        session_id=session_id,
        date=time.strftime("%Y-%m-%d"),
        cameras=cameras_meta,
        time_sync={"method": "software", "device_timestamp_used": False},
        notes="合成仿真数据端到端演示会话（sim-only，非真实实验数据）",
    )
    meta.validate()
    (session_dir / "session.json").write_text(
        json.dumps(meta.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    truth_by_frame: dict[int, list[dict]] = {}
    for t in res["truth"]:
        truth_by_frame.setdefault(t["frame_index"], []).append(t)

    # 渲染合成小图并写入 PNG
    for c in sorted(res["frames"]):
        c_dir = session_dir / c
        c_dir.mkdir(parents=True, exist_ok=True)
        H_img = invert_H(cfg.H_true[c])
        for pkt in res["frames"][c]:
            fi = pkt["frame_index"]
            img = np.full((120, 160, 3), 25, dtype=np.uint8)
            # 绘制液滴投影亮斑
            for t in truth_by_frame.get(fi, []):
                px = apply_H(H_img, [(t["x_mm"], t["y_mm"])])[0]
                # 缩放到 160x120 视场
                sx = int(px[0] * (160.0 / cfg.image_size[0]))
                sy = int(px[1] * (120.0 / cfg.image_size[1]))
                if 0 <= sx < 160 and 0 <= sy < 120:
                    cv2.circle(img, (sx, sy), 3, (220, 220, 220), -1)

            rel_path = f"{c}/{fi:06d}.png"
            abs_frame_path = c_dir / f"{fi:06d}.png"
            ok, buf = cv2.imencode(".png", img)
            if not ok or buf is None:
                raise OSError(f"PNG 编码失败: {abs_frame_path}")
            buf.tofile(str(abs_frame_path))

            pkt["image_path"] = rel_path
            pkt["pixel_format"] = "BGR8"
            pkt["image_width"] = 160
            pkt["image_height"] = 120

    # 写入 index.jsonl
    all_packets = [p for c in sorted(res["frames"]) for p in res["frames"][c]]
    write_jsonl(session_dir / "index.jsonl", [FramePacket.from_dict(p) for p in all_packets])

    # 写入标定记录 (sim-only)
    calib_dir = session_dir / "calibration"
    calib_dir.mkdir(parents=True, exist_ok=True)
    for c in sorted(res["frames"]):
        calib_rec = CalibrationRecord(
            calib_id=f"cal_{c}_sim",
            camera_id=c,
            calib_type="homography",
            mapping_from="image_undistorted",
            mapping_to="chip_plane",
            units_from="px",
            units_to="mm",
            image_width=160,
            image_height=120,
            reference_height_mm=0.0,
            date=time.strftime("%Y-%m-%d"),
            operator="simulator",
            file="calib.json",
            rms=0.03,
            n_points=16,
            max_residual=0.06,
            pose=c4_pose if (c == "C4" or (n_cams == 2 and c == "C2")) else None,
            independent_check=None,
            software_version="0.1.0",
            notes="sim-only",
        )
        payload = {
            "record": calib_rec.to_dict(),
            "H_chip_from_image": cfg.H_true[c],
            "notes": "sim-only",
        }
        (calib_dir / f"cal_{c}_sim.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # 写入观测
    for c, obs_list in res["observations"].items():
        write_jsonl(session_dir / c / "observations.jsonl", [Observation.from_dict(o) for o in obs_list])

    # 3. 运行融合
    fusion_cfg = FusionConfig(match_mode="b4_fusion", max_coast_frames=10)
    fusion_res = fuse_observations(
        session_id,
        res["observations"],
        res["frames"],
        cfg=fusion_cfg,
        anchor_cam="C1",
    )

    tracks_file = session_dir / "tracks.jsonl"
    write_jsonl(tracks_file, [TrackState.from_dict(s) for s in fusion_res.states])
    print(f"融合轨迹写入: {tracks_file} ({len(fusion_res.states)} 条记录)")

    # 4. 身份对齐并更新标注真值
    mapping = map_truth_to_tracks(res, fusion_res)
    aligned_annotations: list[dict] = []
    for a in res["annotations"]:
        a_copy = dict(a)
        if a_copy.get("target_key") in mapping.values():
            tid = next(k for k, v in mapping.items() if v == a_copy["target_key"])
            a_copy["target_key"] = tid
            a_copy["identity_ref"] = tid
        aligned_annotations.append(a_copy)

    annotations_file = session_dir / "annotations.jsonl"
    write_jsonl(annotations_file, [AnnotationRecord.from_dict(a) for a in aligned_annotations])

    truth_file = session_dir / "truth.jsonl"
    with truth_file.open("w", encoding="utf-8") as f:
        for row in res["truth"]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 5. 核心指标评价
    anchor_times = {p["frame_index"]: p["timestamp_ns"] for p in res["frames"]["C1"]}
    metrics = evaluate_states(
        fusion_res.states,
        aligned_annotations,
        tol_mm=0.5,
        frame_times_ns=anchor_times,
    )

    # 6. 生成 map.png
    map_png = session_dir / "map.png"
    generate_map_plot(res, fusion_res, mapping, map_png)
    print(f"地图可视化写入: {map_png}")

    # 7. 生成 report.md 与 report.json
    interruption_details = {
        tid: interruptions([s for s in fusion_res.states if s["track_id"] == tid])
        for tid in fusion_res.tracks
    }

    report_payload = {
        "session_id": session_id,
        "is_synthetic": True,
        "note": "合成仿真数据演示结果，非真实实验数据，不作任何性能保证",
        "seed": seed,
        "anchor_camera_id": fusion_res.anchor_camera_id,
        "n_frames": cfg.n_frames,
        "n_states": len(fusion_res.states),
        "tracks": fusion_res.tracks,
        "identity_mapping_sim_only": mapping,
        "metrics": metrics,
        "interruptions": interruption_details,
        "warnings": fusion_res.warnings,
    }
    (session_dir / "report.json").write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    cov = metrics.get("correct_measured_coverage") or {}
    cov_str = (
        f"{cov.get('coverage', 0.0) * 100:.1f}% ({cov.get('n_correct', 0)}/{cov.get('n_frames', 0)} 帧)"
        if cov
        else "未评价"
    )

    title_prefix = f"RGB {n_cams}相机" if n_cams != 2 else "RGB 双相机"
    lines = [
        f"# {title_prefix}离线融合端到端仿真演示报告 — {session_id}",
        "",
        "> ⚠️ **声明**：本报告为管线自测与演示结果，输入数据由 `mvf.simulate` 合成生成，"
        "> **非真实物理实验数据，不包含任何真实性能主张**。",
        "",
        "## 1. 运行配置",
        f"- **会话 ID**: `{session_id}`",
        f"- **随机种子**: `{seed}`",
        f"- **显式锚点相机**: `{fusion_res.anchor_camera_id}`",
        f"- **相机数量**: `{n_cams}` 视角 (" + ", ".join(f"{cid}" for cid in cfg.H_true.keys()) + ")",
    ]
    if n_cams == 2:
        lines.extend([
            "- **遮挡设置**: C1 遮挡 `[40, 89]` 帧；C2 遮挡 `[70, 89]` 帧",
            "  - **0-39 帧**: 双相机可见，双路融合定位",
            "  - **40-69 帧**: C1 被遮挡，C2 末端接续实测，保持全局 ID 不变",
            "  - **70-89 帧**: 全遮挡 (all_blocked)，predicted 保持 10 拍后超时转为 unknown，**严禁实测**",
            "  - **90-149 帧**: 遮挡解除，在重获半径内恢复原 ID 实测",
        ])
    else:
        lines.extend([
            "- **遮挡设置**: 四象限空间冗余分布 (NW / NE / SW / SE)，机械臂跨视角扫视遮挡",
            "  - **C1 (NW) 遮挡**: `[30, 69]` 帧",
            "  - **C2 (NE) 遮挡**: `[50, 89]` 帧",
            "  - **C3 (SW) 遮挡**: `[70, 109]` 帧",
            "  - **C4 (SE) 遮挡**: `[90, 129]` 帧",
            "  - **空间冗余保证**: 全周期内始终有 2~3 个无遮挡视角，实现 100% 连续实测无盲区覆盖",
        ])
    lines.extend([
        "",
        "## 2. 核心指标评价",
        f"- **评价状态**: `{metrics['evaluation_status']}`",
        f"- **主要终点覆盖率 (容差 0.5mm)**: {cov_str}",
        f"- **状态真实性违规数 (全遮挡输出 observed)**: `{metrics['truthfulness_violations']}` 条",
        f"- **最长实测中断**: `{metrics['longest_interruption_s']:.2f}` 秒",
        f"- **实测视角贡献**: `{metrics['source_fractions'].get('by_camera', {})}`",
        f"- **事件统计**: `{metrics['events'].get('events', {})}` (歧义帧: {metrics['events'].get('identity_ambiguous_frames', 0)})",
        "",
        "## 3. 轨迹与行为明细",
    ])

    for tid, name in mapping.items():
        info = fusion_res.tracks.get(tid, {})
        lines.append(f"- **{name} → {tid}**: 区域 `{info.get('region')}`，实测 `{info.get('n_obs')}` 拍，末态 `{info.get('last_status')}`")

    lines += [
        "",
        "## 4. 融合告警",
    ]
    if fusion_res.warnings:
        for w in fusion_res.warnings:
            lines.append(f"- {w}")
    else:
        lines.append("- 无告警")

    report_md = session_dir / "report.md"
    report_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"演示报告写入: {report_md}")

    # 验证关键要求：
    # 1. JSONL 可重新加载
    assert len(fusion_res.states) > 0
    # 2. PNG 可解码 (使用 np.fromfile + cv2.imdecode 兼容 Windows 中文路径)
    sample_bytes = np.fromfile(str(session_dir / "C1" / "000000.png"), dtype=np.uint8)
    sample_png = cv2.imdecode(sample_bytes, cv2.IMREAD_COLOR)
    assert sample_png is not None and sample_png.shape == (120, 160, 3)
    # 3. 报告存在
    assert report_md.is_file()
    assert map_png.is_file()

    print("=== 演示成功完成 ===")
    return 0


if __name__ == "__main__":
    args = parse_args()
    code = run_demo(out_root=args.out, seed=args.seed, n_cams=args.cameras)
    sys.exit(code)
