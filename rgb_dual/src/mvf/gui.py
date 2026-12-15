# -*- coding: utf-8 -*-
"""mvf.gui — RGB 双相机五页上位机应用。

包含五页功能：
1. 采集：设备探测、角色/索引/参数配置、双路预览开关、C2 pose 输入、单所有者采集控制。
2. 回放：会话加载、逐拍对齐、双路图像缩略图、缺帧真实占位、时间差呈现。
3. 标定检测：去畸变单应拟合、留出检查、YOLO 检测基线、带标定芯片坐标映射。
4. 融合：显式锚点相机与模式选择、逐拍滑动浏览、2D 芯片坐标轨迹与三态展示。
5. 帮助：设备索引非序列号、主机时间非硬件同步、C2 必须有采集时刻 pose、仿真非实验性能。
"""

from __future__ import annotations

import json
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

import cv2
import numpy as np

try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

from .api import (
    Acquisition,
    ProjectPaths,
    fit_calibration,
    fuse_session,
    load_H,
    run_detection,
)
from .replay import Session, load_session, read_raw_frame, time_alignment_rows
from .rgb_camera import CameraConfig, RGBCamera, probe_cameras
from .schema import read_jsonl


class HostApp:
    """五页 Tkinter 上位机应用。"""

    def __init__(
        self,
        root: tk.Tk | None = None,
        paths: ProjectPaths | None = None,
    ) -> None:
        self._owns_root = root is None
        if root is None:
            self.root = tk.Tk()
            self.root.title("多视觉融合系统上位机 (Quad-RGB)")
            self.root.geometry("960x720")
            self.root.minsize(800, 600)
            try:
                icon_path = Path(__file__).resolve().parents[2] / "assets" / "app_icon.ico"
                if icon_path.exists():
                    self.root.iconbitmap(str(icon_path))
            except Exception:
                pass
        else:
            self.root = root

        self.paths = paths or ProjectPaths()
        self.acquisition: Acquisition | None = None
        self._preview_cameras: dict[str, RGBCamera] = {}
        self._preview_timer: str | None = None
        self._acq_timer: str | None = None
        self._preview_images: dict[str, Any] = {}
        self._replay_images: dict[str, Any] = {}
        self._closed = False
        self._after_ids: list[str] = []

        # 回放与融合状态
        self._current_session: Session | None = None
        self._alignment_rows: list[dict] = []
        self._current_replay_idx = 0
        self._fusion_result: dict[str, Any] | None = None
        self._fusion_states_by_frame: dict[int, list[dict]] = {}
        self._fusion_frames_sorted: list[int] = []
        self._current_fusion_idx = 0

        # 线程安全 UI 调度队列 (避免工作线程调用 after 产生 RuntimeError: main thread is not in main loop)
        self._ui_queue: queue.Queue[Callable[[], None]] = queue.Queue()
        self._queue_timer: str | None = None
        self._schedule_ui_queue_poll()

        # UI 构建
        self._init_ui()

        # 窗口关闭挂钩
        if self._owns_root:
            self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _schedule_ui_queue_poll(self) -> None:
        """周期性轮询 UI 调度队列，确保在主线程执行回调。"""
        if self._closed or self.root is None:
            return
        self._drain_ui_queue()
        try:
            self._queue_timer = self.root.after(50, self._schedule_ui_queue_poll)
            self._after_ids.append(self._queue_timer)
        except Exception:
            pass

    def _drain_ui_queue(self) -> None:
        """消耗当前队列中的所有 UI 回调。"""
        while not self._ui_queue.empty():
            try:
                fn = self._ui_queue.get_nowait()
                fn()
            except queue.Empty:
                break
            except Exception:
                pass

    def _dispatch_to_ui(self, fn: Callable[[], None]) -> None:
        """从后台工作线程安全派发 UI 回调至主线程。"""
        self._ui_queue.put(fn)

    def _init_ui(self) -> None:
        """构建 Notebook 五页与状态栏。"""
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # 严格按 ("采集", "回放", "标定检测", "融合", "帮助") 排列
        tab_titles = ("采集", "回放", "标定检测", "融合", "帮助")
        self.tabs: dict[str, ttk.Frame] = {}
        for title in tab_titles:
            frame = ttk.Frame(self.notebook)
            self.notebook.add(frame, text=title)
            self.tabs[title] = frame

        self.preview_labels: dict[str, ttk.Label] = {}

        # 状态栏
        self.status_var = tk.StringVar(value="就绪 | 设备未连接")
        self.status_bar = ttk.Label(
            self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W
        )
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        self._build_capture_tab()
        self._build_replay_tab()
        self._build_calib_detect_tab()
        self._build_fusion_tab()
        self._build_help_tab()

    # -----------------------------------------------------------------------
    # Tab 1: 采集
    # -----------------------------------------------------------------------
    def _build_capture_tab(self) -> None:
        tab = self.tabs["采集"]

        # 顶部工具栏：设备探测
        tool_frame = ttk.LabelFrame(tab, text="设备探测与配置", padding=6)
        tool_frame.pack(fill=tk.X, padx=6, pady=4)

        self.probe_btn = ttk.Button(tool_frame, text="探测设备 (0-3)", command=self._on_probe_devices)
        self.probe_btn.grid(row=0, column=0, padx=4, pady=2)
        self.probe_result_var = tk.StringVar(value="尚未探测相机（点击左侧按钮探测）")
        self.probe_status_lbl = ttk.Label(tool_frame, textvariable=self.probe_result_var)
        self.probe_status_lbl.grid(row=0, column=1, columnspan=5, sticky=tk.W, padx=6)

        # 相机参数行
        param_frame = ttk.Frame(tool_frame)
        param_frame.grid(row=1, column=0, columnspan=6, sticky=tk.W, pady=4)

        # C1 (固定-西北)
        ttk.Label(param_frame, text="C1(西北固定) 索引:").grid(row=0, column=0, padx=2)
        self.c1_idx_entry = ttk.Entry(param_frame, width=4)
        self.c1_idx_entry.insert(0, "0")
        self.c1_idx_entry.grid(row=0, column=1, padx=4)

        ttk.Label(param_frame, text="分辨率:").grid(row=0, column=2, padx=2)
        self.c1_res_entry = ttk.Entry(param_frame, width=9)
        self.c1_res_entry.insert(0, "640x480")
        self.c1_res_entry.grid(row=0, column=3, padx=4)

        ttk.Label(param_frame, text="FPS:").grid(row=0, column=4, padx=2)
        self.c1_fps_entry = ttk.Entry(param_frame, width=5)
        self.c1_fps_entry.insert(0, "15.0")
        self.c1_fps_entry.grid(row=0, column=5, padx=4)

        # C2 (固定-东北)
        ttk.Label(param_frame, text="C2(东北固定) 索引:").grid(row=1, column=0, padx=2, pady=2)
        self.c2_idx_entry = ttk.Entry(param_frame, width=4)
        self.c2_idx_entry.insert(0, "1")
        self.c2_idx_entry.grid(row=1, column=1, padx=4, pady=2)

        ttk.Label(param_frame, text="分辨率:").grid(row=1, column=2, padx=2, pady=2)
        self.c2_res_entry = ttk.Entry(param_frame, width=9)
        self.c2_res_entry.insert(0, "640x480")
        self.c2_res_entry.grid(row=1, column=3, padx=4, pady=2)

        ttk.Label(param_frame, text="FPS:").grid(row=1, column=4, padx=2, pady=2)
        self.c2_fps_entry = ttk.Entry(param_frame, width=5)
        self.c2_fps_entry.insert(0, "15.0")
        self.c2_fps_entry.grid(row=1, column=5, padx=4, pady=2)

        # C3 (固定-西南)
        ttk.Label(param_frame, text="C3(西南固定) 索引:").grid(row=2, column=0, padx=2, pady=2)
        self.c3_idx_entry = ttk.Entry(param_frame, width=4)
        self.c3_idx_entry.insert(0, "2")
        self.c3_idx_entry.grid(row=2, column=1, padx=4, pady=2)

        ttk.Label(param_frame, text="分辨率:").grid(row=2, column=2, padx=2, pady=2)
        self.c3_res_entry = ttk.Entry(param_frame, width=9)
        self.c3_res_entry.insert(0, "640x480")
        self.c3_res_entry.grid(row=2, column=3, padx=4, pady=2)

        ttk.Label(param_frame, text="FPS:").grid(row=2, column=4, padx=2, pady=2)
        self.c3_fps_entry = ttk.Entry(param_frame, width=5)
        self.c3_fps_entry.insert(0, "15.0")
        self.c3_fps_entry.grid(row=2, column=5, padx=4, pady=2)

        # C4 (固定/末端-东南)
        ttk.Label(param_frame, text="C4(东南/末端) 索引:").grid(row=3, column=0, padx=2, pady=2)
        self.c4_idx_entry = ttk.Entry(param_frame, width=4)
        self.c4_idx_entry.insert(0, "3")
        self.c4_idx_entry.grid(row=3, column=1, padx=4, pady=2)

        ttk.Label(param_frame, text="分辨率:").grid(row=3, column=2, padx=2, pady=2)
        self.c4_res_entry = ttk.Entry(param_frame, width=9)
        self.c4_res_entry.insert(0, "640x480")
        self.c4_res_entry.grid(row=3, column=3, padx=4, pady=2)

        ttk.Label(param_frame, text="FPS:").grid(row=3, column=4, padx=2, pady=2)
        self.c4_fps_entry = ttk.Entry(param_frame, width=5)
        self.c4_fps_entry.insert(0, "15.0")
        self.c4_fps_entry.grid(row=3, column=5, padx=4, pady=2)

        # 末端位姿 JSON 输入 (默认严格留空，不造假默认值)
        pose_frame = ttk.LabelFrame(tab, text="末端随动相机采集时刻位姿 (C4/C2 JSON，选填，留空表示未提供)", padding=6)
        pose_frame.pack(fill=tk.X, padx=6, pady=2)

        self.c2_pose_text = tk.Text(pose_frame, height=2, width=80)
        self.c2_pose_text.pack(fill=tk.X, padx=4, pady=2)

        # 预览区 (2x2 网格)
        preview_container = ttk.LabelFrame(tab, text="四目预览 (开始采集前会自动释放以保证单所有者独占)", padding=6)
        preview_container.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)

        btn_row = ttk.Frame(preview_container)
        btn_row.pack(fill=tk.X, pady=2)
        self.preview_btn = ttk.Button(btn_row, text="开启四路预览", command=self._toggle_preview)
        self.preview_btn.pack(side=tk.LEFT, padx=4)

        imgs_frame = ttk.Frame(preview_container)
        imgs_frame.pack(fill=tk.BOTH, expand=True, pady=4)
        imgs_frame.rowconfigure(0, weight=1)
        imgs_frame.rowconfigure(1, weight=1)
        imgs_frame.columnconfigure(0, weight=1)
        imgs_frame.columnconfigure(1, weight=1)

        # C1 (西北)
        c1_box = ttk.LabelFrame(imgs_frame, text="C1 (西北斜视/固定)", padding=4)
        c1_box.grid(row=0, column=0, sticky="nsew", padx=3, pady=3)
        c1_lbl = ttk.Label(c1_box, text="未连接", anchor=tk.CENTER)
        c1_lbl.pack(fill=tk.BOTH, expand=True)
        self.preview_labels["C1"] = c1_lbl

        # C2 (东北)
        c2_box = ttk.LabelFrame(imgs_frame, text="C2 (东北斜视/固定)", padding=4)
        c2_box.grid(row=0, column=1, sticky="nsew", padx=3, pady=3)
        c2_lbl = ttk.Label(c2_box, text="未连接", anchor=tk.CENTER)
        c2_lbl.pack(fill=tk.BOTH, expand=True)
        self.preview_labels["C2"] = c2_lbl

        # C3 (西南)
        c3_box = ttk.LabelFrame(imgs_frame, text="C3 (西南斜视/固定)", padding=4)
        c3_box.grid(row=1, column=0, sticky="nsew", padx=3, pady=3)
        c3_lbl = ttk.Label(c3_box, text="未连接", anchor=tk.CENTER)
        c3_lbl.pack(fill=tk.BOTH, expand=True)
        self.preview_labels["C3"] = c3_lbl

        # C4 (东南)
        c4_box = ttk.LabelFrame(imgs_frame, text="C4 (东南斜视/末端)", padding=4)
        c4_box.grid(row=1, column=1, sticky="nsew", padx=3, pady=3)
        c4_lbl = ttk.Label(c4_box, text="未连接", anchor=tk.CENTER)
        c4_lbl.pack(fill=tk.BOTH, expand=True)
        self.preview_labels["C4"] = c4_lbl

        # 采集控制区
        acq_frame = ttk.LabelFrame(tab, text="采集控制", padding=6)
        acq_frame.pack(fill=tk.X, padx=6, pady=4)

        ttk.Label(acq_frame, text="输出目录:").pack(side=tk.LEFT, padx=4)
        self.acq_out_entry = ttk.Entry(acq_frame, width=38)
        self.acq_out_entry.insert(0, str(self.paths.raw))
        self.acq_out_entry.pack(side=tk.LEFT, padx=4)
        ttk.Button(acq_frame, text="浏览...", command=self._on_browse_acq_dir).pack(
            side=tk.LEFT, padx=2
        )

        self.start_acq_btn = ttk.Button(
            acq_frame, text="开始采集", command=self._on_start_acquisition
        )
        self.start_acq_btn.pack(side=tk.LEFT, padx=10)

        self.stop_acq_btn = ttk.Button(
            acq_frame, text="停止采集", command=self._on_stop_acquisition, state=tk.DISABLED
        )
        self.stop_acq_btn.pack(side=tk.LEFT, padx=4)

        self.acq_status_var = tk.StringVar(value="未在采集")
        ttk.Label(acq_frame, textvariable=self.acq_status_var, foreground="blue").pack(
            side=tk.LEFT, padx=10
        )

    # -----------------------------------------------------------------------
    # Tab 2: 回放
    # -----------------------------------------------------------------------
    def _build_replay_tab(self) -> None:
        tab = self.tabs["回放"]

        # 会话加载行
        load_frame = ttk.LabelFrame(tab, text="会话选择与加载", padding=6)
        load_frame.pack(fill=tk.X, padx=6, pady=4)

        ttk.Label(load_frame, text="会话目录:").pack(side=tk.LEFT, padx=4)
        self.replay_session_entry = ttk.Entry(load_frame, width=45)
        self.replay_session_entry.pack(side=tk.LEFT, padx=4)
        ttk.Button(load_frame, text="浏览...", command=self._on_browse_replay_session).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(load_frame, text="加载并对齐", command=self._on_load_replay_session).pack(
            side=tk.LEFT, padx=8
        )

        # 逐拍浏览控制
        nav_frame = ttk.LabelFrame(tab, text="逐拍对齐浏览 (按时间对齐，缺帧真实留空)", padding=6)
        nav_frame.pack(fill=tk.X, padx=6, pady=4)

        self.replay_prev_btn = ttk.Button(nav_frame, text="上一拍", command=self._on_replay_prev)
        self.replay_prev_btn.pack(side=tk.LEFT, padx=4)

        self.replay_scale = ttk.Scale(
            nav_frame, from_=0, to=0, orient=tk.HORIZONTAL, command=self._on_replay_scale
        )
        self.replay_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        self.replay_next_btn = ttk.Button(nav_frame, text="下一拍", command=self._on_replay_next)
        self.replay_next_btn.pack(side=tk.LEFT, padx=4)

        self.replay_info_var = tk.StringVar(value="未加载会话")
        ttk.Label(nav_frame, textvariable=self.replay_info_var).pack(side=tk.LEFT, padx=8)

        # 四路缩略图对比 (2x2 网格)
        view_container = ttk.Frame(tab)
        view_container.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)
        view_container.rowconfigure(0, weight=1)
        view_container.rowconfigure(1, weight=1)
        view_container.columnconfigure(0, weight=1)
        view_container.columnconfigure(1, weight=1)

        self.replay_boxes: dict[str, ttk.LabelFrame] = {}
        self.replay_lbls: dict[str, ttk.Label] = {}

        grid_positions = {
            "C1": (0, 0, "C1 回放 (西北)"),
            "C2": (0, 1, "C2 回放 (东北)"),
            "C3": (1, 0, "C3 回放 (西南)"),
            "C4": (1, 1, "C4 回放 (东南)"),
        }
        for cam_id, (r, c, title) in grid_positions.items():
            box = ttk.LabelFrame(view_container, text=title, padding=4)
            box.grid(row=r, column=c, sticky="nsew", padx=3, pady=3)
            lbl = ttk.Label(box, text="暂无图像", anchor=tk.CENTER)
            lbl.pack(fill=tk.BOTH, expand=True)
            self.replay_boxes[cam_id] = box
            self.replay_lbls[cam_id] = lbl

        self.replay_c1_lbl = self.replay_lbls["C1"]
        self.replay_c2_lbl = self.replay_lbls["C2"]
        self.replay_c3_lbl = self.replay_lbls["C3"]
        self.replay_c4_lbl = self.replay_lbls["C4"]

    # -----------------------------------------------------------------------
    # Tab 3: 标定检测
    # -----------------------------------------------------------------------
    def _build_calib_detect_tab(self) -> None:
        tab = self.tabs["标定检测"]

        # 上半区：标定拟合
        calib_frame = ttk.LabelFrame(tab, text="标定拟合 (去畸变单应矩阵 H_chip_from_image)", padding=6)
        calib_frame.pack(fill=tk.X, padx=6, pady=4)

        r1 = ttk.Frame(calib_frame)
        r1.pack(fill=tk.X, pady=2)
        ttk.Label(r1, text="点集文件 (points.json):").pack(side=tk.LEFT, padx=4)
        self.calib_points_entry = ttk.Entry(r1, width=45)
        self.calib_points_entry.pack(side=tk.LEFT, padx=4)
        ttk.Button(r1, text="浏览...", command=self._on_browse_calib_points).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(r1, text="执行拟合", command=self._on_run_calibration).pack(
            side=tk.LEFT, padx=6
        )

        self.calib_result_text = tk.Text(calib_frame, height=4, width=80)
        self.calib_result_text.pack(fill=tk.X, padx=4, pady=2)
        self.calib_result_text.insert(
            tk.END, "点集要求：points_space='image_undistorted'。若为 C2 移动相机必须包含 pose。"
        )

        # 下半区：液滴检测
        det_frame = ttk.LabelFrame(tab, text="液滴检测 (基线 ONNX 模型检测)", padding=6)
        det_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)

        d1 = ttk.Frame(det_frame)
        d1.pack(fill=tk.X, pady=2)
        ttk.Label(d1, text="会话目录:").pack(side=tk.LEFT, padx=4)
        self.det_session_entry = ttk.Entry(d1, width=35)
        self.det_session_entry.pack(side=tk.LEFT, padx=4)
        ttk.Button(d1, text="浏览...", command=self._on_browse_det_session).pack(
            side=tk.LEFT, padx=2
        )

        ttk.Label(d1, text="相机:").pack(side=tk.LEFT, padx=6)
        self.det_cam_combo = ttk.Combobox(d1, values=["C1", "C2", "C3", "C4"], width=4, state="readonly")
        self.det_cam_combo.set("C1")
        self.det_cam_combo.pack(side=tk.LEFT, padx=2)

        d2 = ttk.Frame(det_frame)
        d2.pack(fill=tk.X, pady=2)
        ttk.Label(d2, text="ONNX 模型:").pack(side=tk.LEFT, padx=4)
        self.det_model_entry = ttk.Entry(d2, width=35)
        default_model = self.paths.root / "models" / "yolo11n_lm_drop.onnx"
        self.det_model_entry.insert(0, str(default_model))
        self.det_model_entry.pack(side=tk.LEFT, padx=4)
        ttk.Button(d2, text="浏览...", command=self._on_browse_det_model).pack(
            side=tk.LEFT, padx=2
        )

        ttk.Label(d2, text="置信度:").pack(side=tk.LEFT, padx=4)
        self.det_conf_entry = ttk.Entry(d2, width=5)
        self.det_conf_entry.insert(0, "0.25")
        self.det_conf_entry.pack(side=tk.LEFT, padx=2)

        d3 = ttk.Frame(det_frame)
        d3.pack(fill=tk.X, pady=2)
        ttk.Label(d3, text="标定 ID (选填):").pack(side=tk.LEFT, padx=4)
        self.det_calib_entry = ttk.Entry(d3, width=28)
        self.det_calib_entry.pack(side=tk.LEFT, padx=4)
        ttk.Button(d3, text="运行检测", command=self._on_run_detection).pack(
            side=tk.LEFT, padx=8
        )

        self.det_result_text = tk.Text(det_frame, height=7, width=80)
        self.det_result_text.pack(fill=tk.BOTH, expand=True, padx=4, pady=2)
        self.det_result_text.insert(
            tk.END, "无标定时输出 detector_debug.jsonl；带标定时映射 chip_xy_mm 并输出 observations.jsonl。\n"
        )

    # -----------------------------------------------------------------------
    # Tab 4: 融合
    # -----------------------------------------------------------------------
    def _build_fusion_tab(self) -> None:
        tab = self.tabs["融合"]

        ctrl_frame = ttk.LabelFrame(tab, text="融合配置与执行", padding=6)
        ctrl_frame.pack(fill=tk.X, padx=6, pady=4)

        f1 = ttk.Frame(ctrl_frame)
        f1.pack(fill=tk.X, pady=2)
        ttk.Label(f1, text="会话目录:").pack(side=tk.LEFT, padx=4)
        self.fuse_session_entry = ttk.Entry(f1, width=35)
        self.fuse_session_entry.pack(side=tk.LEFT, padx=4)
        ttk.Button(f1, text="浏览...", command=self._on_browse_fuse_session).pack(
            side=tk.LEFT, padx=2
        )

        ttk.Label(f1, text="锚点相机:").pack(side=tk.LEFT, padx=4)
        self.fuse_anchor_combo = ttk.Combobox(
            f1, values=["C1", "C2", "C3", "C4"], width=4, state="readonly"
        )
        self.fuse_anchor_combo.set("C1")
        self.fuse_anchor_combo.pack(side=tk.LEFT, padx=2)

        ttk.Label(f1, text="匹配模式:").pack(side=tk.LEFT, padx=4)
        self.fuse_mode_combo = ttk.Combobox(
            f1, values=["b4_fusion", "b2_union", "b2_intersect"], width=12, state="readonly"
        )
        self.fuse_mode_combo.set("b4_fusion")
        self.fuse_mode_combo.pack(side=tk.LEFT, padx=2)

        ttk.Label(f1, text="容差(mm):").pack(side=tk.LEFT, padx=4)
        self.fuse_tol_entry = ttk.Entry(f1, width=5)
        self.fuse_tol_entry.insert(0, "1.0")
        self.fuse_tol_entry.pack(side=tk.LEFT, padx=2)

        ttk.Button(f1, text="执行融合", command=self._on_run_fusion).pack(
            side=tk.LEFT, padx=8
        )

        # 逐拍浏览控制
        nav_frame = ttk.Frame(ctrl_frame)
        nav_frame.pack(fill=tk.X, pady=4)
        self.fuse_prev_btn = ttk.Button(nav_frame, text="上一拍", command=self._on_fuse_prev)
        self.fuse_prev_btn.pack(side=tk.LEFT, padx=4)

        self.fuse_scale = ttk.Scale(
            nav_frame, from_=0, to=0, orient=tk.HORIZONTAL, command=self._on_fuse_scale
        )
        self.fuse_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        self.fuse_next_btn = ttk.Button(nav_frame, text="下一拍", command=self._on_fuse_next)
        self.fuse_next_btn.pack(side=tk.LEFT, padx=4)

        self.fuse_info_var = tk.StringVar(value="尚未融合")
        ttk.Label(nav_frame, textvariable=self.fuse_info_var).pack(side=tk.LEFT, padx=6)

        # 可视化与详情分屏
        disp_frame = ttk.Frame(tab)
        disp_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)

        # 左侧 2D Canvas 绘制芯片平面坐标轨迹
        canvas_box = ttk.LabelFrame(disp_frame, text="芯片坐标 2D 轨迹/状态", padding=4)
        canvas_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)
        self.fuse_canvas = tk.Canvas(canvas_box, bg="#f8f9fa", width=420, height=360)
        self.fuse_canvas.pack(fill=tk.BOTH, expand=True)

        # 右侧状态文本框
        info_box = ttk.LabelFrame(disp_frame, text="融合状态详情与来源", padding=4)
        info_box.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=4)
        self.fuse_text = tk.Text(info_box, height=18, width=40)
        self.fuse_text.pack(fill=tk.BOTH, expand=True)

    # -----------------------------------------------------------------------
    # Tab 5: 帮助
    # -----------------------------------------------------------------------
    def _build_help_tab(self) -> None:
        tab = self.tabs["帮助"]

        text_frame = ttk.LabelFrame(tab, text="系统设计规范与现场安全边界说明", padding=8)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        help_text = tk.Text(text_frame, wrap=tk.WORD, font=("Consolas", 10))
        help_text.pack(fill=tk.BOTH, expand=True)

        content = """【RGB 四视觉融合系统 — 规范与现场安全边界】

1. 四视角环绕拓扑与抗遮挡机制：
   - 采用 C1(西北)、C2(东北)、C3(西南)、C4(东南) 四个方位侧上方斜视对视布局。
   - 空间几何冗余：机械臂与移液枪在芯片作业时投射的阴影与物理遮挡仅覆盖 1~2 个视角，其余 2~3 个视角持续保持清晰观测，彻底消除盲区。

2. USB 总线带宽与格式建议：
   - 4 台 USB 摄像头同时采集时，总线数据吞吐较大。建议统一在 request 中配置 "fourcc": "MJPG" 硬件压缩格式。
   - 尽量将 4 个摄像头插在主板不同的 USB 控制器（Root Hub）或 USB 3.0 插槽上，避免单 USB 2.0 控制器带宽饱和丢帧。

3. 设备索引非稳定硬件序列号：
   - OpenCV 的设备索引 (0, 1, 2, 3) 由操作系统枚举，USB 重新插拔或系统重启后顺序可能变更。
   - 每次采集或实验前，必须点击【探测设备】并开启预览核对画面，确认各方位视角对应无误。

4. 主机时间戳非硬件触发同步：
   - 当前系统的帧时间戳为操作系统接收时刻的主机纳秒时间戳 (host_receive_ns)。
   - 回放与融合严格使用时间对齐容差 (tol_ms) 进行单调最近邻配对；若某拍某视角缺帧，如实标记为缺帧 (None)，绝不用旧帧冒充同拍。

5. 移动相机必须包含采集时刻位姿 (Pose)：
   - 若其中一路（如 C4 或 C2）安装在机械臂末端，标定与检测观测强绑定采集时刻位姿。
   - 采集与标定时若缺失位姿，系统将拒绝拟合；严禁伪造默认位姿或跨位姿复用标定。

6. 离线仿真与真实性能边界：
   - run_demo.py 与 simulate.py 生成的会话为合成仿真自测数据，仅用于全链路逻辑校验。
   - 仿真指标绝不代表真实芯片微流控实验性能；真实性能评价必须基于独立实机标定与手工验证标注。

7. 架构与依赖隔离：
   - 本工作区 (rgb_dual) 为独立开发区域，严禁导入工业相机 SDK 与驱动。
   - 演示与测试产物隔离在 outputs/sim 与临时目录中，不得污染真实 data/raw 目录。
"""
        help_text.insert(tk.END, content)
        help_text.config(state=tk.DISABLED)

    # -----------------------------------------------------------------------
    # 采集事件处理
    # -----------------------------------------------------------------------
    def _on_probe_devices(self) -> None:
        if hasattr(self, "probe_btn"):
            self.probe_btn.config(state=tk.DISABLED)
        self.probe_result_var.set("[正在探测] 正在探测设备 (0-3)，请稍候...")

        def worker():
            try:
                results = probe_cameras([0, 1, 2, 3], backend="auto")
                ok_indices = [r["index"] for r in results if r["ok"]]
                if ok_indices:
                    msg = f"[探测完成] 发现可用设备索引: {ok_indices}"
                else:
                    msg = "[探测完成] 未发现可用 OpenCV 相机 (请检查 USB 连线)"
            except Exception as e:
                msg = f"[探测出错] {e}"
                ok_indices = []

            def update_ui():
                self.probe_result_var.set(msg)
                if hasattr(self, "probe_btn"):
                    self.probe_btn.config(state=tk.NORMAL)
                if ok_indices:
                    entries = [self.c1_idx_entry, self.c2_idx_entry, self.c3_idx_entry, self.c4_idx_entry]
                    for entry, idx in zip(entries, ok_indices):
                        entry.delete(0, tk.END)
                        entry.insert(0, str(idx))

            self._dispatch_to_ui(update_ui)

        threading.Thread(target=worker, daemon=True).start()

    def _parse_res(self, res_str: str) -> tuple[int, int]:
        try:
            parts = res_str.lower().split("x")
            return int(parts[0]), int(parts[1])
        except Exception:
            return 640, 480

    def _toggle_preview(self) -> None:
        if self._preview_cameras:
            self._stop_preview()
            self.preview_btn.config(text="开启四路预览")
        else:
            self._start_preview()

    def _start_preview(self) -> None:
        if self.acquisition is not None:
            messagebox.showwarning("提示", "正在采集中，不可开启预览。采集独占相机。")
            return

        cam_defs = [
            ("C1", self.c1_idx_entry, self.c1_res_entry, self.c1_fps_entry, "environment", "fixed"),
            ("C2", self.c2_idx_entry, self.c2_res_entry, self.c2_fps_entry, "environment", "fixed"),
            ("C3", self.c3_idx_entry, self.c3_res_entry, self.c3_fps_entry, "environment", "fixed"),
            ("C4", self.c4_idx_entry, self.c4_res_entry, self.c4_fps_entry, "end_effector", "robot_end_effector"),
        ]

        configs = []
        indices = []
        for cam_id, idx_ent, res_ent, fps_ent, role, mount in cam_defs:
            try:
                idx = int(idx_ent.get().strip())
            except ValueError:
                messagebox.showerror("错误", f"{cam_id} 相机索引必须为整数")
                return
            indices.append(idx)
            w, h = self._parse_res(res_ent.get().strip())
            fps = float(fps_ent.get().strip() or "15.0")
            configs.append(
                CameraConfig(
                    camera_id=cam_id,
                    index=idx,
                    role=role,
                    mount=mount,
                    request={"width": w, "height": h, "fps": fps, "fourcc": "MJPG"},
                )
            )

        if len(set(indices)) != len(indices):
            messagebox.showerror("错误", f"相机设备索引存在重复: {indices}")
            return

        for cfg in configs:
            try:
                cam = RGBCamera(cfg)
                if not cam.open() or not cam.start():
                    err = cam.actual_info().get("last_error") or "无法打开"
                    self.preview_labels[cfg.camera_id].config(
                        text=f"{cfg.camera_id} 未连接/打开失败\n({err})", image=""
                    )
                    cam.close()
                else:
                    self._preview_cameras[cfg.camera_id] = cam
            except Exception as e:
                self.preview_labels[cfg.camera_id].config(text=f"{cfg.camera_id} 打开失败: {e}", image="")

        if not self._preview_cameras:
            self.preview_btn.config(text="开启四路预览")
            self.status_var.set("未成功打开任何相机")
            return

        n_opened = len(self._preview_cameras)
        self.preview_btn.config(text="停止四路预览")
        self.status_var.set(f"已开启 {n_opened} 路相机预览 (100ms 刷新)")
        self._schedule_preview_poll()

    def _schedule_preview_poll(self) -> None:
        if self._closed or not self._preview_cameras:
            return
        self._update_preview_frame()
        self._preview_timer = self.root.after(100, self._schedule_preview_poll)
        self._after_ids.append(self._preview_timer)

    def _update_preview_frame(self) -> None:
        for cam_id in ("C1", "C2", "C3", "C4"):
            cam = self._preview_cameras.get(cam_id)
            lbl = self.preview_labels.get(cam_id)
            if not cam or not lbl:
                continue
            frame_data = cam.latest()
            bgr = frame_data.get("bgr") if frame_data else None
            if bgr is not None:
                img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w, _ = img_rgb.shape
                new_w = 240
                new_h = max(1, int(h * (new_w / max(1, w))))
                resized = cv2.resize(img_rgb, (new_w, new_h))
                if HAS_PIL:
                    photo = ImageTk.PhotoImage(Image.fromarray(resized))
                    self._preview_images[cam_id] = photo
                    lbl.config(image=photo, text="")
                else:
                    lbl.config(text=f"[{cam_id} 最新帧 seq={frame_data.get('frame_seq')}]", image="")
            else:
                lbl.config(text=f"[{cam_id} 等待首帧...]", image="")

    def _stop_preview(self) -> None:
        if self._preview_timer:
            try:
                self.root.after_cancel(self._preview_timer)
            except Exception:
                pass
            self._preview_timer = None

        for cam in self._preview_cameras.values():
            try:
                cam.stop()
                cam.close()
            except Exception:
                pass
        self._preview_cameras.clear()
        self._preview_images.clear()

        for cam_id, lbl in self.preview_labels.items():
            lbl.config(text="未连接", image="")

        if hasattr(self, "preview_btn"):
            self.preview_btn.config(text="开启四路预览")

    def _on_browse_acq_dir(self) -> None:
        d = filedialog.askdirectory(initialdir=str(self.paths.raw))
        if d:
            self.acq_out_entry.delete(0, tk.END)
            self.acq_out_entry.insert(0, d)

    def _on_start_acquisition(self) -> None:
        # 独占性：先停止预览
        self._stop_preview()

        cam_defs = [
            ("C1", self.c1_idx_entry, self.c1_res_entry, self.c1_fps_entry, "environment", "fixed"),
            ("C2", self.c2_idx_entry, self.c2_res_entry, self.c2_fps_entry, "environment", "fixed"),
            ("C3", self.c3_idx_entry, self.c3_res_entry, self.c3_fps_entry, "environment", "fixed"),
            ("C4", self.c4_idx_entry, self.c4_res_entry, self.c4_fps_entry, "end_effector", "robot_end_effector"),
        ]

        configs = []
        indices = []
        for cam_id, idx_ent, res_ent, fps_ent, role, mount in cam_defs:
            try:
                idx = int(idx_ent.get().strip())
            except ValueError:
                messagebox.showerror("错误", f"{cam_id} 相机索引必须为整数")
                return
            indices.append(idx)
            w, h = self._parse_res(res_ent.get().strip())
            fps = float(fps_ent.get().strip() or "15.0")
            configs.append(
                CameraConfig(
                    camera_id=cam_id,
                    index=idx,
                    role=role,
                    mount=mount,
                    request={"width": w, "height": h, "fps": fps, "fourcc": "MJPG"},
                )
            )

        if len(set(indices)) != len(indices):
            messagebox.showerror("错误", f"相机设备索引存在重复: {indices}")
            return

        pose_raw = self.c2_pose_text.get("1.0", tk.END).strip()
        c4_pose = None
        if pose_raw:
            try:
                c4_pose = json.loads(pose_raw)
                if not isinstance(c4_pose, dict):
                    raise ValueError("位姿必须是 JSON 对象")
            except Exception as e:
                messagebox.showerror("错误", f"位姿 JSON 解析失败: {e}")
                return
            configs[3].pose = c4_pose

        out_root = Path(self.acq_out_entry.get().strip() or self.paths.raw)

        acq = Acquisition(configs, out_root)
        res = acq.start()
        if not res["ok"]:
            messagebox.showerror("启动采集失败", res.get("error", "未知错误"))
            return

        self.acquisition = acq
        self.start_acq_btn.config(state=tk.DISABLED)
        self.stop_acq_btn.config(state=tk.NORMAL)
        self.acq_status_var.set(f"采集中: {res['session_id']}")
        self.status_var.set(f"采集中 | 会话: {res['session_id']}")

        self._poll_acquisition()

    def _poll_acquisition(self) -> None:
        if self._closed or self.acquisition is None:
            return
        snap = self.acquisition.snapshot()
        self.acq_status_var.set(
            f"采集中: {self.acquisition.session_id} | 帧数: {snap['counts']} | 错误: {len(snap['errors'])}"
        )
        self._acq_timer = self.root.after(500, self._poll_acquisition)
        self._after_ids.append(self._acq_timer)

    def _on_stop_acquisition(self) -> None:
        if self._acq_timer:
            try:
                self.root.after_cancel(self._acq_timer)
            except Exception:
                pass
            self._acq_timer = None

        if self.acquisition is not None:
            res = self.acquisition.stop()
            self.acquisition = None
            msg = f"采集已停止 | 总帧数: {res['counts']}"
            if res["errors"]:
                msg += f" | 错误: {res['errors']}"
            self.acq_status_var.set(msg)
            self.status_var.set(msg)
            messagebox.showinfo(
                "采集结束",
                f"会话数据已保存至:\n{res.get('session_dir')}\n\n注意：用户可按需显式重新开启预览。",
            )

        self.start_acq_btn.config(state=tk.NORMAL)
        self.stop_acq_btn.config(state=tk.DISABLED)

    # -----------------------------------------------------------------------
    # 回放事件处理
    # -----------------------------------------------------------------------
    def _on_browse_replay_session(self) -> None:
        d = filedialog.askdirectory(initialdir=str(self.paths.raw))
        if d:
            self.replay_session_entry.delete(0, tk.END)
            self.replay_session_entry.insert(0, d)

    def _on_load_replay_session(self) -> None:
        session_path = self.replay_session_entry.get().strip()
        if not session_path:
            messagebox.showerror("错误", "请先选择或输入会话目录")
            return

        try:
            session = load_session(session_path)
            rows = time_alignment_rows(session)
        except Exception as e:
            messagebox.showerror("加载会话失败", str(e))
            return

        self._current_session = session
        self._alignment_rows = rows
        self._current_replay_idx = 0

        n = len(rows)
        if n == 0:
            self.replay_info_var.set("会话无对齐帧")
            self.replay_scale.config(from_=0, to=0)
            return

        self.replay_scale.config(from_=0, to=n - 1)
        self.replay_scale.set(0)
        self._update_replay_view(0)

    def _on_replay_scale(self, val_str: str) -> None:
        try:
            idx = int(float(val_str))
            self._update_replay_view(idx)
        except Exception:
            pass

    def _on_replay_prev(self) -> None:
        if self._alignment_rows and self._current_replay_idx > 0:
            self._current_replay_idx -= 1
            self.replay_scale.set(self._current_replay_idx)
            self._update_replay_view(self._current_replay_idx)

    def _on_replay_next(self) -> None:
        if self._alignment_rows and self._current_replay_idx < len(self._alignment_rows) - 1:
            self._current_replay_idx += 1
            self.replay_scale.set(self._current_replay_idx)
            self._update_replay_view(self._current_replay_idx)

    def _update_replay_view(self, idx: int) -> None:
        if not self._alignment_rows or idx < 0 or idx >= len(self._alignment_rows):
            return
        self._current_replay_idx = idx
        row = self._alignment_rows[idx]
        session = self._current_session
        if not session:
            return

        # 更新标签
        info_str = f"第 {idx + 1}/{len(self._alignment_rows)} 拍 | 锚点: {row['anchor_camera']} (帧 {row['anchor_frame']})"
        for cam, frame_idx in row["frames"].items():
            dt = row["delta_ms"].get(cam)
            dt_s = f"{dt:+.1f}ms" if dt is not None else "缺帧"
            info_str += f" | {cam}: {frame_idx if frame_idx is not None else 'None'} ({dt_s})"
        self.replay_info_var.set(info_str)

        # 显示四路回放帧
        for cam_id in ("C1", "C2", "C3", "C4"):
            lbl = self.replay_lbls.get(cam_id)
            if not lbl:
                continue
            if cam_id not in session.camera_ids:
                lbl.config(image="", text=f"[{cam_id} 未在此会话配置]")
                continue

            frame_idx = row["frames"].get(cam_id)
            if frame_idx is None:
                lbl.config(image="", text="【缺帧】该拍无对应帧 (绝不冒充)")
                continue

            # 找到对应 frame packet
            pkts = session.packets.get(cam_id, [])
            pkt = next((p for p in pkts if p.frame_index == frame_idx), None)
            if pkt is None:
                lbl.config(image="", text=f"【找不到帧记录: {frame_idx}】")
                continue

            try:
                img_bgr = read_raw_frame(pkt, session.session_dir)
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                h, w, _ = img_rgb.shape
                new_w = 260
                new_h = max(1, int(h * (new_w / max(1, w))))
                resized = cv2.resize(img_rgb, (new_w, new_h))
                if HAS_PIL:
                    photo = ImageTk.PhotoImage(Image.fromarray(resized))
                    self._replay_images[cam_id] = photo
                    lbl.config(image=photo, text="")
                else:
                    lbl.config(image="", text=f"[{cam_id} 帧 {frame_idx} 已加载]")
            except Exception as e:
                lbl.config(image="", text=f"帧解码失败: {e}")

    # -----------------------------------------------------------------------
    # 标定与检测事件处理
    # -----------------------------------------------------------------------
    def _on_browse_calib_points(self) -> None:
        p = filedialog.askopenfilename(
            initialdir=str(self.paths.calibration),
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if p:
            self.calib_points_entry.delete(0, tk.END)
            self.calib_points_entry.insert(0, p)

    def _on_run_calibration(self) -> None:
        p = self.calib_points_entry.get().strip()
        if not p:
            messagebox.showerror("错误", "请先选择标定点集文件 (points.json)")
            return

        def worker():
            res = fit_calibration(p, paths=self.paths)
            self._dispatch_to_ui(lambda: self._show_calib_result(res))

        threading.Thread(target=worker, daemon=True).start()

    def _show_calib_result(self, res: dict[str, Any]) -> None:
        self.calib_result_text.delete("1.0", tk.END)
        if not res["ok"]:
            self.calib_result_text.insert(tk.END, f"标定拟合失败: {res.get('error')}\n")
            if "diagnostics" in res:
                self.calib_result_text.insert(
                    tk.END, f"诊断信息: {json.dumps(res['diagnostics'], ensure_ascii=False, indent=2)}\n"
                )
            return

        diag = res.get("diagnostics", {})
        fit_diag = diag.get("fit", {})
        self.calib_result_text.insert(tk.END, f"标定拟合成功！\n标定 ID: {res['calib_id']}\n")
        self.calib_result_text.insert(
            tk.END, f"RMS: {fit_diag.get('rms', 0.0):.4f} mm | 最大残差: {fit_diag.get('max', 0.0):.4f} mm\n"
        )
        if "independent_check" in diag:
            chk = diag["independent_check"]
            self.calib_result_text.insert(
                tk.END, f"独立留出验证: RMS={chk.get('rms', 0.0):.4f} mm, Max={chk.get('max', 0.0):.4f} mm\n"
            )
        self.calib_result_text.insert(tk.END, f"保存路径: {res['file']}\n")

    def _on_browse_det_session(self) -> None:
        d = filedialog.askdirectory(initialdir=str(self.paths.raw))
        if d:
            self.det_session_entry.delete(0, tk.END)
            self.det_session_entry.insert(0, d)

    def _on_browse_det_model(self) -> None:
        p = filedialog.askopenfilename(
            initialdir=str(self.paths.root / "models"),
            filetypes=[("ONNX models", "*.onnx"), ("All files", "*.*")],
        )
        if p:
            self.det_model_entry.delete(0, tk.END)
            self.det_model_entry.insert(0, p)

    def _on_run_detection(self) -> None:
        session_path = self.det_session_entry.get().strip()
        if not session_path:
            messagebox.showerror("错误", "请先选择检测会话目录")
            return

        cam_id = self.det_cam_combo.get().strip()
        model_path = self.det_model_entry.get().strip() or None
        try:
            conf = float(self.det_conf_entry.get().strip() or "0.25")
        except ValueError:
            conf = 0.25

        calib_id = self.det_calib_entry.get().strip() or None

        self.det_result_text.delete("1.0", tk.END)
        self.det_result_text.insert(tk.END, f"正在运行 {cam_id} 检测...\n")

        def worker():
            res = run_detection(
                session_dir=session_path,
                camera_id=cam_id,
                model_path=model_path,
                conf=conf,
                calib_id=calib_id,
                paths=self.paths,
            )
            self._dispatch_to_ui(lambda: self._show_det_result(res))

        threading.Thread(target=worker, daemon=True).start()

    def _show_det_result(self, res: dict[str, Any]) -> None:
        if not res["ok"]:
            self.det_result_text.insert(tk.END, f"检测执行失败: {res.get('error')}\n")
            return

        self.det_result_text.insert(
            tk.END,
            f"检测完成！\n检测器版本: {res['detector_version']}\n目标数量: {res['count']}\n"
            f"输出文件: {res['file']}\n符合 Schema 观测: {res['schema_valid']}\n",
        )

    # -----------------------------------------------------------------------
    # 融合事件处理
    # -----------------------------------------------------------------------
    def _on_browse_fuse_session(self) -> None:
        d = filedialog.askdirectory(initialdir=str(self.paths.raw))
        if d:
            self.fuse_session_entry.delete(0, tk.END)
            self.fuse_session_entry.insert(0, d)

    def _on_run_fusion(self) -> None:
        session_path = self.fuse_session_entry.get().strip()
        if not session_path:
            messagebox.showerror("错误", "请先选择融合会话目录")
            return

        anchor_cam = self.fuse_anchor_combo.get().strip() or "C1"
        match_mode = self.fuse_mode_combo.get().strip() or "b4_fusion"
        try:
            tol_mm = float(self.fuse_tol_entry.get().strip() or "1.0")
        except ValueError:
            tol_mm = 1.0

        p = Path(session_path)
        # 查找观测文件：若会话目录下存在 observations.jsonl 或子目录中有
        obs_by_cam: dict[str, Any] = {}
        for cam in ("C1", "C2"):
            obs_file = p / cam / "observations.jsonl"
            if obs_file.is_file():
                obs_by_cam[cam] = obs_file

        if not obs_by_cam:
            messagebox.showerror(
                "缺少观测",
                f"在会话目录未找到 C1/C2 的 observations.jsonl。\n"
                f"请先在【标定检测】页完成带标定的液滴检测。",
            )
            return

        def worker():
            res = fuse_session(
                session_dir=session_path,
                observations_by_cam=obs_by_cam,
                anchor_camera=anchor_cam,
                match_mode=match_mode,
                tol_mm=tol_mm,
                paths=self.paths,
            )
            self._dispatch_to_ui(lambda: self._show_fusion_result(res))

        threading.Thread(target=worker, daemon=True).start()

    def _show_fusion_result(self, res: dict[str, Any]) -> None:
        self.fuse_text.delete("1.0", tk.END)
        if not res["ok"]:
            self.fuse_text.insert(tk.END, f"融合失败: {res.get('error')}\n")
            return

        self._fusion_result = res
        tracks = res.get("tracks", [])
        states = res.get("states", [])

        # 按 frame_index 聚合状态
        by_frame: dict[int, list[dict]] = {}
        for st in states:
            f_idx = st["frame_index"]
            by_frame.setdefault(f_idx, []).append(st)
        self._fusion_states_by_frame = by_frame
        self._fusion_frames_sorted = sorted(by_frame.keys())
        self._current_fusion_idx = 0

        self.fuse_text.insert(
            tk.END,
            f"融合完成！\n锚点相机: {res.get('anchor_camera_id')}\n"
            f"全局轨迹数: {len(tracks)}\n融合状态记录数: {len(states)}\n"
            f"有效帧拍数: {len(self._fusion_frames_sorted)}\n\n",
        )

        n = len(self._fusion_frames_sorted)
        if n > 0:
            self.fuse_scale.config(from_=0, to=n - 1)
            self.fuse_scale.set(0)
            self._update_fusion_view(0)
        else:
            self.fuse_scale.config(from_=0, to=0)
            self.fuse_info_var.set("无有效融合拍")

    def _on_fuse_scale(self, val_str: str) -> None:
        try:
            idx = int(float(val_str))
            self._update_fusion_view(idx)
        except Exception:
            pass

    def _on_fuse_prev(self) -> None:
        if self._fusion_frames_sorted and self._current_fusion_idx > 0:
            self._current_fusion_idx -= 1
            self.fuse_scale.set(self._current_fusion_idx)
            self._update_fusion_view(self._current_fusion_idx)

    def _on_fuse_next(self) -> None:
        if self._fusion_frames_sorted and self._current_fusion_idx < len(self._fusion_frames_sorted) - 1:
            self._current_fusion_idx += 1
            self.fuse_scale.set(self._current_fusion_idx)
            self._update_fusion_view(self._current_fusion_idx)

    def _update_fusion_view(self, idx: int) -> None:
        if not self._fusion_frames_sorted or idx < 0 or idx >= len(self._fusion_frames_sorted):
            return
        self._current_fusion_idx = idx
        frame_idx = self._fusion_frames_sorted[idx]
        states = self._fusion_states_by_frame.get(frame_idx, [])

        self.fuse_info_var.set(
            f"拍 {idx + 1}/{len(self._fusion_frames_sorted)} (Frame {frame_idx}) | 目标数: {len(states)}"
        )

        # 刷新详情文本框
        self.fuse_text.delete("1.0", tk.END)
        self.fuse_text.insert(
            tk.END, f"=== 帧 {frame_idx} (第 {idx + 1} 拍) 目标详情 ===\n"
        )
        for s in states:
            self.fuse_text.insert(
                tk.END,
                f"ID: {s['track_id']} | 状态: {s['status']} | 坐标: {s.get('chip_xy_mm')}\n"
                f"  来源: {s.get('source_obs_ids', [])}\n"
                f"  区域: {s.get('region')} | 类别: {s.get('position_kind')}\n",
            )

        # 刷新 Canvas
        self._draw_canvas(frame_idx, states)

    def _draw_canvas(self, frame_idx: int, current_states: list[dict]) -> None:
        self.fuse_canvas.delete("all")
        w = self.fuse_canvas.winfo_width() or 420
        h = self.fuse_canvas.winfo_height() or 360

        # 绘制网格与芯片区域 (假设芯片 0-100mm 映射至画布中心)
        pad = 30
        self.fuse_canvas.create_rectangle(pad, pad, w - pad, h - pad, outline="#adb5bd", width=2)
        self.fuse_canvas.create_text(
            pad + 60, pad + 15, text="EWOD 芯片工作区 (2D)", fill="#6c757d", font=("Segoe UI", 9)
        )

        # 坐标转换辅助：假定芯片宽 80mm，高 60mm
        def chip_to_canvas(x_mm: float, y_mm: float) -> tuple[float, float]:
            cw = w - 2 * pad
            ch = h - 2 * pad
            cx = pad + (x_mm / 80.0) * cw
            cy = pad + (y_mm / 60.0) * ch
            return cx, cy

        # 绘制当前帧的各个状态
        for s in current_states:
            pos = s.get("chip_xy_mm")
            status = s.get("status")
            tid = s.get("track_id", "")
            if pos is None or status == "unknown":
                continue

            cx, cy = chip_to_canvas(pos[0], pos[1])
            r = 6
            if status == "observed":
                # 实心蓝色
                self.fuse_canvas.create_oval(
                    cx - r, cy - r, cx + r, cy + r, fill="#0d6efd", outline="#0a58ca"
                )
                self.fuse_canvas.create_text(
                    cx, cy - 12, text=f"{tid} (obs)", fill="#0d6efd", font=("Segoe UI", 8, "bold")
                )
            elif status == "predicted":
                # 空心橙色
                self.fuse_canvas.create_oval(
                    cx - r, cy - r, cx + r, cy + r, fill="", outline="#fd7e14", width=2
                )
                self.fuse_canvas.create_text(
                    cx, cy - 12, text=f"{tid} (pred)", fill="#fd7e14", font=("Segoe UI", 8)
                )

    # -----------------------------------------------------------------------
    # 应用关闭
    # -----------------------------------------------------------------------
    def close(self) -> None:
        """安全幂等关闭上位机应用。"""
        if self._closed:
            return
        self._closed = True

        # 取消所有定时回调
        for aid in self._after_ids:
            try:
                self.root.after_cancel(aid)
            except Exception:
                pass
        self._after_ids.clear()

        # 停止预览
        self._stop_preview()

        # 停止采集
        if self.acquisition is not None:
            try:
                self.acquisition.stop()
            except Exception:
                pass
            self.acquisition = None

        # 销毁根窗口
        if self._owns_root and self.root is not None:
            try:
                self.root.destroy()
            except Exception:
                pass
            self.root = None

    def mainloop(self) -> None:
        """启动事件循环。"""
        if self.root is not None:
            self.root.mainloop()
