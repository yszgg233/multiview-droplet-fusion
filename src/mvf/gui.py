# -*- coding: utf-8 -*-
"""mvf.gui — 多视觉融合系统上位机（Tkinter，采集机零额外安装）。

定位（用户要求）：小白可用的可视化操作界面；只是 mvf.api 的一层薄皮，
全部能力都走 `mvf.api`——其他系统集成时直接调 api，不需要本文件。

页签：设备采集 / 会话回放 / 检测 / 标定 / 融合与地图 / 帮助。
启动：`python scripts/host_app.py`（或 `python -m mvf.gui`，需 src 在路径）。

线程约定：长操作放后台线程，结果经队列回 UI 线程；相机预览用
Acquisition.preview()（采集运行中），不做独立预览以避开独占访问冲突。
"""

from __future__ import annotations

import json
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # 项目根（src/mvf/ 的上两级）

try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

import numpy as np

STATUS_COLORS = {"observed": "#2e7d32", "predicted": "#ef6c00", "unknown": "#9e9e9e"}
DROP_COLORS = ["#1565c0", "#6a1b9a", "#2e7d32"]


def bgr_to_photo(bgr, max_w=320):
    """BGR ndarray → Tk PhotoImage（PIL 优先，缺失时退回 PPM）。"""
    import cv2
    h, w = bgr.shape[:2]
    scale = min(1.0, max_w / w)
    small = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))))
    rgb = small[:, :, ::-1].copy()
    if HAS_PIL:
        return ImageTk.PhotoImage(Image.fromarray(rgb))
    ok, buf = cv2.imencode(".png", small)
    if not ok:
        raise RuntimeError("帧编码失败")
    import base64
    return tk.PhotoImage(data=base64.b64encode(buf.tobytes()), format="png")


class _Tab(ttk.Frame):
    """页签基类：持有主窗口引用，提供日志与后台执行。"""

    def __init__(self, master, app):
        super().__init__(master, padding=8)
        self.app = app


    def log(self, msg):
        self.app.log(msg)

    def bg(self, fn, on_done=None, label="任务"):
        """后台执行 fn()，完成后在 UI 线程回调 on_done(result)。"""
        self.app.run_bg(fn, on_done, label)

    def info(self, msg):
        messagebox.showinfo("提示", msg, parent=self)

    def error(self, msg):
        messagebox.showerror("出错", msg, parent=self)


# ---------------------------------------------------------------------------
# 页签 1：设备与采集
# ---------------------------------------------------------------------------
class AcquisitionTab(_Tab):
    def __init__(self, master, app):
        super().__init__(master, app)
        self.acq = None
        self._photo_refs = []
        self._build()

    def _build(self):
        ttk.Label(self, text="提示：第一次使用先点『环境探测』和『枚举海康相机』；序列号从枚举结果复制到下面绑定框。采集前必须关闭海康 MVS 客户端。", foreground="#0b5394",
                  wraplength=1050, justify="left").pack(fill="x", pady=(0, 4))
        top = ttk.LabelFrame(self, text="① 探测", padding=6)
        top.pack(fill="x")
        ttk.Button(top, text="枚举海康相机", command=self.enum_devices).pack(side="left")
        ttk.Button(top, text="环境探测（GPU/磁盘/设备 → configs）",
                   command=self.probe_env).pack(side="left", padx=6)
        self.dev_text = tk.Text(top, height=6, width=100, font=("Consolas", 9))
        self.dev_text.pack(fill="x", pady=4)

        bind = ttk.LabelFrame(self, text="② 相机角色绑定（序列号是唯一绑定键）", padding=6)
        bind.pack(fill="x", pady=4)
        self.role_rows = []
        for cam_id in ("C3", "C5", "C6"):
            row = ttk.Frame(bind)
            row.pack(fill="x", pady=1)
            ttk.Label(row, text=f"{cam_id}  →", width=6).pack(side="left")
            var = tk.StringVar()
            ent = ttk.Entry(row, textvariable=var, width=22)
            ent.pack(side="left", padx=4)
            self.role_rows.append((cam_id, var))
            self.app.serial_vars[cam_id] = var
        row2 = ttk.Frame(bind)
        row2.pack(fill="x", pady=2)
        ttk.Label(row2, text="帧率").pack(side="left")
        self.fps_var = tk.StringVar(value="15")
        ttk.Spinbox(row2, from_=1, to=60, textvariable=self.fps_var, width=5).pack(side="left", padx=4)
        ttk.Label(row2, text="存储").pack(side="left", padx=(10, 0))
        self.fmt_var = tk.StringVar(value="raw")
        ttk.Radiobutton(row2, text="原始字节(.bin,推荐)", variable=self.fmt_var,
                        value="raw").pack(side="left")
        ttk.Radiobutton(row2, text="PNG", variable=self.fmt_var,
                        value="png").pack(side="left", padx=4)

        act = ttk.LabelFrame(self, text="③ 采集（先录后算；开始后可看实时预览）", padding=6)
        act.pack(fill="x", pady=4)
        ttk.Button(act, text="▶ 开始采集", command=self.start_acq).pack(side="left")
        ttk.Button(act, text="■ 停止并保存", command=self.stop_acq).pack(side="left", padx=6)
        self.status_var = tk.StringVar(value="未在采集")
        ttk.Label(act, textvariable=self.status_var, foreground="#555").pack(side="left", padx=10)

        self.preview_frame = ttk.LabelFrame(self, text="实时预览（采集运行中）", padding=6)
        self.preview_frame.pack(fill="both", expand=True)
        self.preview_canvases = {}
        self._photo_refs = {}

    # -- 动作 --
    def enum_devices(self):
        import mvf.api as api
        self.dev_text.delete("1.0", "end")
        self.dev_text.insert("end", "枚举中…\n")

        def done(result):
            self.dev_text.delete("1.0", "end")
            if not result["ok"]:
                self.dev_text.insert("end", f"✗ {result['error']}\n")
                return
            if not result["devices"]:
                self.dev_text.insert("end", "未发现海康设备（检查连接/驱动/MVS 客户端是否已关闭）\n")
                return
            for d in result["devices"]:
                self.dev_text.insert("end",
                    f"idx={d['index']} {d['transport']:5s} 型号={d['model']!r} "
                    f"序列号={d['serial']!r} 用户名={d['user_name']!r} ip={d['ip']}\n")
            self.log(f"枚举到 {len(result['devices'])} 台海康设备")

        self.bg(api.list_devices, done, "枚举设备")

    def probe_env(self):
        def done(result):
            rep = result["report"]
            lines = [f"Python {rep['python']}",
                     f"GPU: {rep['gpu'] or '未检测到（nvidia-smi）'}",
                     f"磁盘剩余(GB): {rep['disk_free_gb']}",
                     f"MVS: {'可用' if rep['mvs_available'] else '不可用'}",
                     f"海康设备: {len(rep['hik_devices'])} 台"]
            self.dev_text.delete("1.0", "end")
            self.dev_text.insert("end", "\n".join(lines) + "\n")
            if result["file"]:
                self.log(f"环境探测已保存 → {result['file']}")
                self.info(f"环境探测完成，已保存 {result['file']}")
        import mvf.api as api
        self.bg(lambda: api.probe_environment(f"device_probe_{__import__('time').strftime('%Y%m%d')}.json"),
                done, "环境探测")

    def start_acq(self):
        import mvf.api as api
        # 参数在主线程取（评审 P0-4 同类教训）
        serial_map = {c: v.get().strip() for c, v in self.role_rows if v.get().strip()}
        if not serial_map:
            self.error("请先填入至少一路相机的序列号（先点『枚举海康相机』查看）")
            return
        fps = float(self.fps_var.get() or 15)
        fmt = self.fmt_var.get()
        self.status_var.set("正在打开相机…")

        def done(payload):
            acq, result = payload
            if not result["ok"]:
                self.status_var.set("未在采集")
                self.error(result["error"])
                return
            self.acq = acq
            self.status_var.configure(foreground="#555")
            self.log(f"采集开始 → {result['session_dir']}")
            self._build_previews()
            self._poll_status()

        # 相机打开/关闭较慢，放后台线程，避免界面冻结（评审 P2-8）
        self.bg(lambda: (lambda a: (a, a.start()))(api.Acquisition(
            serial_map, fps=fps, save_format=fmt)), done, "开始采集")

    def stop_acq(self):
        if self.acq is None:
            return
        self.status_var.set("正在停止并保存…")

        def done(snap):
            self.log(f"采集结束: 帧数 {snap['frames']}, 疑似丢帧 {snap['dropped']}, "
                     f"会话 {snap['session_id']}")
            self.status_var.set(f"已保存 {snap['session_id']}")
            self.acq = None
            for w in self.preview_canvases.values():
                w.delete("all")
            self.app.refresh_data_tabs()

        self.bg(self.acq.stop, done, "停止采集")

    # -- 预览与状态轮询 --
    def _build_previews(self):
        for w in self.preview_frame.winfo_children():
            w.destroy()
        self.preview_canvases = {}
        self._photo_refs = []
        for cam_id in self.acq.serial_map:
            box = ttk.Frame(self.preview_frame)
            box.pack(side="left", padx=6)
            canvas = tk.Canvas(box, width=320, height=240, bg="#222")
            canvas.pack()
            ttk.Label(box, text=cam_id).pack()
            self.preview_canvases[cam_id] = canvas

    def _poll_status(self):
        if self.acq is None:
            return
        snap = self.acq.snapshot()
        if not snap["running"]:
            # 写盘线程死了（磁盘满/异常）——自动收尾：关相机、落盘、刷新；
            # 期间保留 acq 引用，收尾完成才清（评审 P1-3）
            self.status_var.configure(foreground="#c62828")
            self.status_var.set("⚠ 采集异常终止，正在收尾…")
            self.log("⚠ 采集写盘线程异常退出：帧数 " + str(snap['frames'])
                     + "，错误：" + (snap['errors'][-1] if snap['errors'] else "未知"))
            acq = self.acq
            self.acq = None

            def finished(snap2):
                self.status_var.set("⚠ 采集已异常终止并保存（请检查磁盘）")
                self.log(f"异常终止收尾完成: 帧 {snap2['frames']}, 会话 {snap2['session_id']}")
                self.app.refresh_data_tabs()

            self.bg(acq.stop, finished, "异常收尾")
            return
        self.status_var.set(
            f"运行中 {snap['elapsed_s']}s · 帧 {snap['frames']} · 丢帧 {snap['dropped']}"
            + (f" · 错误 {len(snap['errors'])}" if snap['errors'] else ""))
        for cam_id, canvas in self.preview_canvases.items():
            frame = self.acq.preview(cam_id)
            if frame is not None:
                try:
                    ph = bgr_to_photo(frame)
                    canvas.delete("all")
                    canvas.create_image(0, 0, anchor="nw", image=ph)
                    # 按相机持引用（评审 P1-1：整体替换会让先画布被 GC 清空）
                    self._photo_refs[cam_id] = ph
                except Exception:
                    pass
        if self.acq is not None:
            self.after(150, self._poll_status)


# ---------------------------------------------------------------------------
# 页签 2：会话与回放
# ---------------------------------------------------------------------------
class SessionsTab(_Tab):
    def __init__(self, master, app):
        super().__init__(master, app)
        self._build()
        self.refresh()

    def _build(self):
        ttk.Label(self, text="提示：先点『刷新』加载 data/raw 下的会话；采集完成后回到这里检查回放与时间同步。", foreground="#0b5394",
                  wraplength=1050, justify="left").pack(fill="x", pady=(0, 4))
        top = ttk.LabelFrame(self, text="① 选择会话（data/raw 下）", padding=6)
        top.pack(fill="x")
        self.session_box = ttk.Combobox(top, width=60, state="readonly")
        self.session_box.pack(side="left")
        ttk.Button(top, text="刷新", command=self.refresh).pack(side="left", padx=4)
        ttk.Button(top, text="打开目录", command=self.open_dir).pack(side="left", padx=4)
        ttk.Button(top, text="时间分析", command=self.run_offsets).pack(side="left", padx=4)

        self.info_text = tk.Text(self, height=5, width=110, font=("Consolas", 9))
        self.info_text.pack(fill="x", pady=4)

        rep = ttk.LabelFrame(self, text="② 双路同步回放（滑块/播放；配不上的拍显示缺帧）",
                             padding=6)
        rep.pack(fill="both", expand=True)
        bar = ttk.Frame(rep)
        bar.pack(fill="x")
        ttk.Button(bar, text="▶ 播放", command=self.play).pack(side="left")
        ttk.Button(bar, text="■ 停止", command=self.stop_play).pack(side="left", padx=4)
        self.play_slider = ttk.Scale(rep, from_=0, to=100, orient="horizontal")
        self.play_slider.pack(fill="x", pady=2)
        self.play_slider.bind("<ButtonRelease-1>", lambda e: self.show_frame())
        self.replay_canvas = tk.Canvas(rep, height=260, bg="#1e1e1e")
        self.replay_canvas.pack(fill="x")
        self._photo_ref = None
        self._playing = False
        self._loaded = None

    def current_session(self):
        sid = self.session_box.get()
        return str(Path(self.app.session_root) / sid) if sid else None

    def refresh(self):
        import mvf.api as api
        result = api.list_sessions(self.app.session_root)
        ids = [Path(s["session_dir"]).name for s in result["sessions"]
               if s.get("ok")]
        self.session_box["values"] = ids
        if ids and not self.session_box.get():
            self.session_box.set(ids[-1])
        self.on_session_change()

    def on_session_change(self):
        import mvf.api as api
        d = self.current_session()
        self.info_text.delete("1.0", "end")
        if not d:
            return
        info = api.session_info(d)
        if not info.get("ok"):
            self.info_text.insert("end", f"✗ {info.get('error')}")
            return
        self.info_text.insert("end",
            f"会话 {info['session_id']}\n相机帧数: {info['cameras']}\n备注: {info['notes']}")
        from mvf.replay import load_session
        try:
            s = load_session(d)
            self._loaded = s
            # 帧号→FramePacket 索引预构建（评审 P2-11：避免回放每拍 O(N)）
            self._pkt_index = {c: {p.frame_index: p for p in s.frames_of(c)}
                               for c in s.camera_ids}
            self.play_slider.configure(to=max(1, len(s.frames_of(s.camera_ids[0])) - 1))
        except Exception:
            self._loaded = None
        self.show_frame()

    def open_dir(self):
        d = self.current_session()
        if d and Path(d).is_dir():
            import os
            os.startfile(d)

    def run_offsets(self):
        import mvf.api as api
        d = self.current_session()
        if not d:
            self.error("先选择会话")
            return

        def done(result):
            rep = result["report"]
            lines = [f"会话 {rep.get('session_id', '')}"]
            for cam, st in rep["per_camera"].items():
                lines.append(f"{cam}: {st['n_frames']} 帧, 中位间隔 {st['median_ms']}ms, "
                             f"疑似丢帧 {st['n_gaps']}")
            for key, off in rep["pairwise_offset"].items():
                if off is None:
                    lines.append(f"{key}: 容差内无可配对帧")
                else:
                    lines.append(f"{key}: 偏移 {off['offset_median_ms']}ms, "
                                 f"抖动 {off['jitter_std_ms']}ms → {result['verdicts'][key]}")
            self.info_text.delete("1.0", "end")
            self.info_text.insert("end", "\n".join(lines))
            self.log("时间分析完成")

        self.bg(lambda: api.analyze_offsets(d), done, "时间分析")

    # -- 回放 --
    def play(self):
        if self._loaded is None:
            self.error("先选择会话")
            return
        self._playing = True
        self._step()

    def stop_play(self):
        self._playing = False

    def _step(self):
        if not self._playing:
            return
        v = self.play_slider.get() + 1
        to = float(self.play_slider.cget("to"))
        if v > to:
            v = 0
        self.play_slider.set(v)
        self.show_frame()
        self.after(66, self._step)

    def show_frame(self):
        if self._loaded is None:
            return
        f = int(self.play_slider.get())
        import cv2
        from mvf.replay import read_raw_frame
        # 帧号→帧（索引已在 on_session_change 预构建）
        tiles = []
        for cam in self._loaded.camera_ids:
            pkt = self._pkt_index.get(cam, {}).get(f)
            if pkt is None:
                tile = np.full((240, 320, 3), 50, np.uint8)
                cv2.putText(tile, f"{cam}: no frame", (60, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            else:
                try:
                    img = read_raw_frame(pkt, self._loaded.session_dir)
                    h, w = img.shape[:2]
                    sc = min(320 / w, 240 / h)
                    tile = cv2.resize(img, (int(w * sc), int(h * sc)))
                    canvas = np.full((240, 320, 3), 25, np.uint8)
                    canvas[:tile.shape[0], :tile.shape[1]] = tile
                    cv2.putText(canvas, f"{cam} f{f}", (8, 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    tile = canvas
                except Exception as e:
                    tile = np.full((240, 320, 3), 50, np.uint8)
                    cv2.putText(tile, f"decode fail", (60, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            tiles.append(tile)
        while len(tiles) < 2:
            tiles.append(np.zeros((240, 320, 3), np.uint8))
        combined = np.hstack(tiles[:2])
        try:
            ph = bgr_to_photo(combined, max_w=640)
            self.replay_canvas.delete("all")
            self.replay_canvas.create_image(0, 0, anchor="nw", image=ph)
            self._photo_ref = ph
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 页签 3：检测
# ---------------------------------------------------------------------------
class DetectionTab(_Tab):
    def __init__(self, master, app):
        super().__init__(master, app)
        self._build()

    def _build(self):
        ttk.Label(self, text="提示：融合的前提。先在『标定』页完成标定，再到这里选会话+相机+标定运行；无标定只出像素框（存 detector_debug.jsonl，不能用于融合）。", foreground="#0b5394",
                  wraplength=1050, justify="left").pack(fill="x", pady=(0, 4))
        box = ttk.LabelFrame(self, text="液滴检测基线（yolo11n_lm_drop；有标定→observations.jsonl，无标定→detector_debug.jsonl）",
                             padding=8)
        box.pack(fill="x")
        row1 = ttk.Frame(box)
        row1.pack(fill="x", pady=2)
        ttk.Label(row1, text="会话").pack(side="left")
        self.session_box = ttk.Combobox(row1, width=46, state="readonly")
        self.session_box.pack(side="left", padx=4)
        ttk.Label(row1, text="相机").pack(side="left", padx=(10, 0))
        self.cam_box = ttk.Combobox(row1, width=6, state="readonly",
                                    values=("C3", "C5", "C6"))
        self.cam_box.set("C3")
        self.cam_box.pack(side="left", padx=4)
        row2 = ttk.Frame(box)
        row2.pack(fill="x", pady=2)
        ttk.Label(row2, text="标定（可选，提供后才输出芯片坐标）").pack(side="left")
        self.calib_box = ttk.Combobox(row2, width=34, state="readonly")
        self.calib_box.pack(side="left", padx=4)
        ttk.Button(row2, text="刷新", command=self.refresh).pack(side="left", padx=4)
        ttk.Label(row2, text="conf").pack(side="left", padx=(10, 0))
        self.conf_var = tk.StringVar(value="0.25")
        ttk.Entry(row2, textvariable=self.conf_var, width=6).pack(side="left", padx=4)
        ttk.Label(row2, text="最多帧").pack(side="left", padx=(10, 0))
        self.maxf_var = tk.StringVar(value="0")
        ttk.Entry(row2, textvariable=self.maxf_var, width=7).pack(side="left", padx=4)
        ttk.Button(box, text="运行检测", command=self.run).pack(anchor="w", pady=4)
        self.out_text = tk.Text(box, height=8, width=110, font=("Consolas", 9))
        self.out_text.pack(fill="both", expand=True)
        self.refresh()

    def refresh(self):
        import mvf.api as api
        sessions = [Path(s["session_dir"]).name
                    for s in api.list_sessions(self.app.session_root)["sessions"]
                    if s.get("ok")]
        self.session_box["values"] = sessions
        if sessions and not self.session_box.get():
            self.session_box.set(sessions[-1])
        cals = api.list_calibrations()["calibrations"]
        self.calib_box["values"] = ["（不输出位置）"] + [c["calib_id"] for c in cals]
        if self.calib_box.get() not in self.calib_box["values"]:
            self.calib_box.set("（不输出位置）")

    def run(self):
        import mvf.api as api
        sid = self.session_box.get()
        if not sid:
            self.error("先在『会话回放』页刷新并选择会话")
            return
        d = str(Path(self.app.session_root) / sid)
        calib = self.calib_box.get()
        calib_id = None if calib.startswith("（") else calib
        self.out_text.delete("1.0", "end")
        self.out_text.insert("end", "检测运行中（CPU 上 2048² 输入约需数秒/帧）…\n")

        def done(result):
            self.out_text.delete("1.0", "end")
            self.out_text.insert("end",
                f"完成：{result['n_frames']} 帧 → {result['n_obs']} 个检测\n"
                f"输出: {result['file']}\n样例:\n" +
                "\n".join(json.dumps(r, ensure_ascii=False)[:160]
                          for r in result["sample"]))
            self.log(f"检测完成: {result['n_obs']} 检出")
            self.app.refresh_data_tabs()

        # Tk 变量只能在主线程读取（评审 P0-4）：先取值再进后台线程
        cam = self.cam_box.get()
        conf = float(self.conf_var.get() or 0.25)
        maxf = int(self.maxf_var.get() or 0)
        self.bg(lambda: api.run_detection(d, cam, conf=conf, max_frames=maxf,
                                          calib_id=calib_id),
                done, "检测")


# ---------------------------------------------------------------------------
# 页签 4：标定
# ---------------------------------------------------------------------------
class CalibrationTab(_Tab):
    def __init__(self, master, app):
        super().__init__(master, app)
        self._build()

    def _build(self):
        ttk.Label(self, text="提示：每路相机一份 points.json（图像像素点 ↔ 芯片毫米点，≥9 点建议 15+）。方向自检不过会拒绝输出。", foreground="#0b5394",
                  wraplength=1050, justify="left").pack(fill="x", pady=(0, 4))
        box = ttk.LabelFrame(self, text="单应标定拟合（points.json：image_points + chip_points_mm）",
                             padding=8)
        box.pack(fill="x")
        row = ttk.Frame(box)
        row.pack(fill="x")
        self.path_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.path_var, width=70).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="浏览…", command=self.browse).pack(side="left", padx=4)
        ttk.Button(box, text="拟合标定", command=self.fit).pack(anchor="w", pady=4)
        self.out_text = tk.Text(box, height=9, width=110, font=("Consolas", 9))
        self.out_text.pack(fill="both", expand=True)

        lst = ttk.LabelFrame(self, text="已有标定（data/calibration）", padding=8)
        lst.pack(fill="both", expand=True, pady=4)
        self.calib_list = tk.Text(lst, height=6, width=110, font=("Consolas", 9))
        self.calib_list.pack(fill="both", expand=True)
        self.refresh_list()

    def browse(self):
        f = filedialog.askopenfilename(initialdir=str(PROJECT_ROOT),
                                       filetypes=[("JSON", "*.json")])
        if f:
            self.path_var.set(f)

    def fit(self):
        import mvf.api as api
        p = self.path_var.get().strip()
        if not p:
            self.error("先选择 points.json")
            return

        def done(result):
            self.out_text.delete("1.0", "end")
            if not result["ok"]:
                self.out_text.insert("end", f"✗ {result['error']}\n")
                return
            d = result["diagnostics"]
            lines = [f"✓ 标定 {result['calib_id']} 已保存",
                     f"拟合误差: {d['fit']}",
                     f"方向自检: ok={d['direction']['ok']} "
                     f"(fwd={d['direction']['fwd']['median']:.4g}, "
                     f"rev={d['direction']['rev']['median']:.4g})"]
            if "independent_check" in d:
                lines.append(f"独立检查点: {d['independent_check']}")
            self.out_text.insert("end", "\n".join(lines))
            self.log(f"标定完成 {result['calib_id']}")
            self.app.refresh_data_tabs()

        self.bg(lambda: api.fit_calibration(p), done, "标定拟合")

    def refresh_list(self):
        import mvf.api as api
        self.calib_list.delete("1.0", "end")
        for c in api.list_calibrations()["calibrations"]:
            self.calib_list.insert("end",
                f"{c['calib_id']}  相机={c['camera_id']}  日期={c['date']}  "
                f"点数={c['n_points']}  RMS={c['rms']}\n")


# ---------------------------------------------------------------------------
# 页签 5：融合与芯片地图
# ---------------------------------------------------------------------------
class ChipMapCanvas(ttk.Frame):
    """Tk 版芯片地图回放：电极网格 + 液滴状态 + 来源。"""

    def __init__(self, master, chip_mm=32.0):
        super().__init__(master)
        self.chip = chip_mm
        self.canvas = tk.Canvas(self, width=560, height=560, bg="white")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.tracks = []       # [{"name","tid","states":[[f,code,x,y,src]]}]
        self.frame_idx = 0
        self.playing = False

    def load_tracks(self, states, name_by_tid):
        by_tid = {}
        for st in states:
            by_tid.setdefault(st["track_id"], []).append(st)
        self.tracks = []
        for tid, sts in by_tid.items():
            comp = [[s["frame_index"],
                     {"observed": 2, "predicted": 1, "unknown": 0}[s["status"]],
                     (s["chip_xy_mm"][0] if s.get("chip_xy_mm") else None),
                     (s["chip_xy_mm"][1] if s.get("chip_xy_mm") else None),
                     "+".join(sorted({o.split(":")[0] for o in s["source_obs_ids"]}))
                     if s["source_obs_ids"] else ""]
                    for s in sorted(sts, key=lambda x: x["frame_index"])]
            self.tracks.append({"tid": tid, "name": name_by_tid.get(tid, tid),
                                "states": comp})
        self.frame_idx = 0
        self.redraw()

    def set_frame(self, f):
        self.frame_idx = int(f)
        self.redraw()

    def play(self, n_frames):
        if self.playing:
            self.playing = False
            return
        self.playing = True
        self._advance(n_frames)

    def _advance(self, n_frames):
        if not self.playing:
            return
        self.frame_idx = (self.frame_idx + 1) % n_frames
        self.redraw()
        self.after(80, lambda: self._advance(n_frames))

    def redraw(self):
        cv = self.canvas
        cv.delete("all")
        w = cv.winfo_width() or 560
        h = cv.winfo_height() or 560
        size = min(w, h) - 60
        ox, oy = 45, 15
        px_per_mm = size / self.chip

        def X(v):
            return ox + v * px_per_mm

        def Y(v):
            return oy + size - v * px_per_mm

        # 电极网格（每 1mm = 4 电极）
        for v in range(0, int(self.chip) + 1):
            cv.create_line(X(v), Y(0), X(v), Y(self.chip), fill="#e0e0e0")
            cv.create_line(X(0), Y(v), X(self.chip), Y(v), fill="#e0e0e0")
        cv.create_rectangle(X(0), Y(self.chip), X(self.chip), Y(0),
                            outline="#888", width=1.5)
        cv.create_text(X(self.chip / 2), Y(self.chip) + 16,
                       text=f"芯片 X (mm)  电极 128×128 @0.25mm", font=("TkDefaultFont", 8))
        for v in range(0, int(self.chip) + 1, 8):
            cv.create_text(X(v) - 8, Y(self.chip) + 2, text=str(v), font=("TkDefaultFont", 7))
            cv.create_text(X(0) - 10, Y(v), text=str(v), font=("TkDefaultFont", 7))
        for ti, tr in enumerate(self.tracks):
            color = DROP_COLORS[ti % len(DROP_COLORS)]
            seen = [s for s in tr["states"]
                    if s[0] <= self.frame_idx and s[1] == 2 and s[2] is not None]
            if len(seen) > 1:
                pts = [p for s in seen for p in (X(s[2]), Y(s[3]))]
                cv.create_line(pts, fill=color, width=1.5)
        # 全部状态点
        for tr in self.tracks:
            for s in tr["states"]:
                if s[0] != self.frame_idx:
                    continue
                code, x, y, src = s[1], s[2], s[3], s[4]
                truthless_xy = (x, y)
                if x is None:
                    continue
                color = {2: "#2e7d32", 1: "#ef6c00", 0: "#9e9e9e"}[code]
                cv.create_oval(X(x) - 7, Y(y) - 7, X(x) + 7, Y(y) + 7,
                               fill=color if code == 2 else "",
                               outline=color, width=2)
                label = f"{tr['name']}·{src or '—'}"
                cv.create_text(X(x) + 10, Y(y) - 10, anchor="w", text=label,
                               font=("TkDefaultFont", 8))


class FusionTab(_Tab):
    def __init__(self, master, app):
        super().__init__(master, app)
        self._build()

    def _build(self):
        ttk.Label(self, text="提示：没有硬件先点『运行仿真演示』看系统行为；融合真实会话需要该会话已完成『带标定的检测』。", foreground="#0b5394",
                  wraplength=1050, justify="left").pack(fill="x", pady=(0, 4))
        demo = ttk.LabelFrame(self, text="① 仿真演示（无硬件可跑，看系统行为）", padding=6)
        demo.pack(fill="x")
        ttk.Button(demo, text="运行仿真演示（生成→融合→指标）",
                   command=self.run_sim).pack(side="left")
        self.demo_var = tk.StringVar(value="")
        ttk.Label(demo, textvariable=self.demo_var).pack(side="left", padx=8)

        fuse = ttk.LabelFrame(self, text="② 融合会话（各相机 observations.jsonl → 全局轨迹）",
                              padding=6)
        fuse.pack(fill="x", pady=4)
        row = ttk.Frame(fuse)
        row.pack(fill="x")
        ttk.Label(row, text="会话").pack(side="left")
        self.session_box = ttk.Combobox(row, width=44, state="readonly")
        self.session_box.pack(side="left", padx=4)
        ttk.Button(row, text="刷新", command=self.refresh).pack(side="left")
        ttk.Button(fuse, text="运行融合", command=self.run_fusion).pack(anchor="w", pady=4)
        self.metrics_text = tk.Text(fuse, height=6, width=110, font=("Consolas", 9))
        self.metrics_text.pack(fill="x")

        mp = ttk.LabelFrame(self, text="③ 芯片地图回放（拖滑块或播放）", padding=6)
        mp.pack(fill="both", expand=True)
        bar = ttk.Frame(mp)
        bar.pack(fill="x")
        ttk.Button(bar, text="▶ 播放/暂停", command=self.play).pack(side="left")
        self.slider = ttk.Scale(mp, from_=0, to=149, orient="horizontal")
        self.slider.pack(fill="x", pady=2)
        self.slider.bind("<ButtonRelease-1>", lambda e: self.chipmap.set_frame(int(self.slider.get())))
        self.chipmap = ChipMapCanvas(mp)
        self.chipmap.pack(fill="both", expand=True)
        self.refresh()

    def refresh(self):
        import mvf.api as api
        sessions = [Path(s["session_dir"]).name
                    for s in api.list_sessions(self.app.session_root)["sessions"]
                    if s.get("ok")]
        self.session_box["values"] = sessions
        if sessions and not self.session_box.get():
            self.session_box.set(sessions[-1])

    def run_sim(self):
        import mvf.api as api

        def done(result):
            self.demo_var.set(f"完成：{result['session_id']} 中位误差 {result['err_median_mm']}mm, "
                              f"最长中断 {result['longest_interruption_s']}s")
            self.log(f"仿真演示完成 → {result['out_dir']}")
            states = [json.loads(l) for l in
                      (Path(result["out_dir"]) / "tracks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            name_by_tid = {tid: f"液滴{i+1}" for i, tid in enumerate(sorted(
                {s['track_id'] for s in states}))}
            self.chipmap.load_tracks(states, name_by_tid)
            n = max((s["frame_index"] for s in states), default=149) + 1
            self.slider.configure(to=n - 1)
            self.chipmap.play(n)

        self.bg(api.sim_demo, done, "仿真演示")

    def run_fusion(self):
        import mvf.api as api
        sid = self.session_box.get()
        if not sid:
            self.error("先刷新并选择会话")
            return
        proc_root = PROJECT_ROOT / "data" / "processed" / sid
        obs_by_cam = {}
        for cam in ("C3", "C5", "C6"):
            f = proc_root / cam / "observations.jsonl"
            if f.is_file():
                obs_by_cam[cam] = f
        if not obs_by_cam:
            self.error(f"该会话还没有检测输出（data/processed/{sid}/<相机>/observations.jsonl）——"
                       f"先在『检测』页运行检测（需先完成标定）")
            return

        def done(result):
            self.metrics_text.delete("1.0", "end")
            if not result["ok"]:
                self.metrics_text.insert("end", f"✗ {result['error']}")
                return
            m = result["metrics"]
            self.metrics_text.insert("end",
                f"轨迹: {result['tracks']}\n"
                f"最长中断: {m['longest_interruption_s']}s\n"
                f"事件: {m['events']}\n来源占比: {m['source_fractions']}\n"
                f"状态真实性违规: {m['truthfulness_violations']}\n"
                f"输出: {result['file']}\n告警: {result['warnings'][:3]}")
            self.log("融合完成")
            states = [json.loads(l) for l in
                      Path(result["file"]).read_text(encoding="utf-8").splitlines() if l.strip()]
            name_by_tid = {tid: tid for tid in sorted({s['track_id'] for s in states})}
            self.chipmap.load_tracks(states, name_by_tid)
            n = max((s["frame_index"] for s in states), default=149) + 1
            self.slider.configure(to=n - 1)

        self.bg(lambda: api.fuse_session(str(Path(self.app.session_root) / sid),
                                         obs_by_cam), done, "融合")

    def play(self):
        n = int(float(self.slider.cget("to"))) + 1
        self.chipmap.play(n)



# ---------------------------------------------------------------------------
# 页签 0：操作指引（实时状态 + 跳转）
# ---------------------------------------------------------------------------
class GuideTab(_Tab):
    """整个工作流的首页指引：每步的状态从工作区实际产物推断，不靠记忆。"""

    STEPS = [
        ("① 环境与设备", "设备与采集",
         "采集机上确认 GPU/磁盘/海康 SDK，枚举相机并记录序列号"),
        ("② 采集会话", "设备与采集",
         "绑定序列号 → 开始采集 → 停止保存（data/raw/<会话>/）"),
        ("③ 时间同步检查", "会话与回放",
         "对会话跑时间分析：两路偏移 < 半帧（15fps 即 33ms）才 OK"),
        ("④ 标定", "标定",
         "每路相机一份 points.json → 拟合（方向自检 + 独立检查点）"),
        ("⑤ 检测（带标定）", "检测",
         "选会话+相机+标定运行 → 产出 observations.jsonl（含芯片坐标）"),
        ("⑥ 融合与地图", "融合与地图",
         "各路观测 → 全局轨迹 + 指标 + 芯片地图回放（或先看仿真演示）"),
    ]

    def __init__(self, master, app):
        super().__init__(master, app)
        self._build()

    def _build(self):
        head = ttk.LabelFrame(self, text="六步工作流（状态自动检查自工作区实际产物）",
                              padding=8)
        head.pack(fill="x")
        ttk.Label(head, text="没有相机/标定/数据？→ 到『融合与地图』页点"
                             "『运行仿真演示』，先看系统完整行为。",
                  foreground="#0b5394", wraplength=1050,
                  justify="left").pack(fill="x", pady=(0, 4))
        self.rows = []
        for i, (title, tab_name, desc) in enumerate(self.STEPS):
            box = ttk.Frame(head)
            box.pack(fill="x", pady=3)
            state = ttk.Label(box, text="…", width=4, font=("TkDefaultFont", 11, "bold"))
            state.pack(side="left")
            info = ttk.Label(box, text=f"{title} —— {desc}", wraplength=880,
                             justify="left")
            info.pack(side="left", padx=6)
            btn = ttk.Button(box, text="去操作 →", width=10,
                             command=lambda tn=tab_name: self.app.goto_tab(tn))
            btn.pack(side="right")
            self.rows.append((state, info))

        self.detail = tk.Text(self, height=7, font=("Consolas", 9))
        self.detail.pack(fill="both", expand=True, pady=(6, 0))

    def refresh_status(self):
        import mvf.api as api
        from pathlib import Path
        calib_root = PROJECT_ROOT / "data" / "calibration"
        proc_root = PROJECT_ROOT / "data" / "processed"

        # ① 环境
        probes = sorted((PROJECT_ROOT / "configs").glob("device_probe_*.json"))
        s1 = ("✓" if probes else "□", f"探测文件 {probes[-1].name}" if probes
              else "尚无探测记录")
        # ② 会话
        sessions = [s for s in api.list_sessions(self.app.session_root)["sessions"]
                    if s.get("ok")]
        s2 = ("✓" if sessions else "□",
              f"最新会话 {Path(sessions[-1]['session_dir']).name} "
              f"({sessions[-1]['cameras']})" if sessions else "尚无采集会话")
        # ③ 时间检查：跟随最新会话，能否已有结论不做持久化——标"待人工执行"
        s3 = ("◇", f"对最新会话执行（{'已有会话' if sessions else '需先采集'}）")
        # ④ 标定
        cals = api.list_calibrations()["calibrations"]
        s4 = ("✓" if cals else "□",
              f"{len(cals)} 份标定（最新 {cals[-1]['calib_id']}）" if cals
              else "尚无标定")
        # ⑤ 检测（带标定）
        obs_files = sorted(proc_root.glob("*/C*/observations.jsonl"))
        s5 = ("✓" if obs_files else "□",
              f"{len(obs_files)} 份（最新 {obs_files[-1].parent.name if obs_files else '—'}）")
        # ⑥ 融合
        tracks = sorted(proc_root.glob("*/tracks.jsonl"))
        s6 = ("✓" if tracks else "□",
              f"{len(tracks)} 份（最新 {tracks[-1].parent.name if tracks else '—'}）")
        states = [s1, s2, s3, s4, s5, s6]
        for (state_label, _info), (mark, _detail) in zip(self.rows, states):
            state_label.configure(text=mark,
                foreground={"✓": "#2e7d32", "□": "#b26a00", "◇": "#555"}[mark])
        for i, (mark, detail) in enumerate(states):
            title, tab_name, desc = self.STEPS[i]
            self.rows[i][1].configure(text=f"{title} —— {desc}（{detail}）")
        self.detail.delete("1.0", "end")
        self.detail.insert("end", "\n".join([
            "要点提醒：",
            "- 序列号是相机唯一绑定键，插拔顺序变化不影响角色；",
            "- 采集前关闭海康 MVS 客户端（独占访问）；",
            "- 全部视角都看不到液滴时系统只输出预测/未知——这是设计，不是故障；",
            "- 检测必须选标定才会产出可融合的芯片坐标观测。",
        ]))


# ---------------------------------------------------------------------------
# 页签 6：帮助
# ---------------------------------------------------------------------------
HELP_TEXT = """【三步上手】
① 设备采集页：点『枚举海康相机』→ 把序列号填进 C3/C5/C6 绑定框 → 点『开始采集』
   （先录后算；采集时关掉海康 MVS 客户端）。停止后自动保存 data/raw/<会话>/。
② 会话回放页：刷新选择会话 → 看回放、跑时间分析（偏移<半帧为 OK）。
③ 检测/标定/融合：检测输出观测 → 标定提供坐标映射 → 融合产出全局轨迹与芯片地图。
   没有硬件时点『融合与地图』页的『运行仿真演示』看系统行为。

【与其他系统集成】
- 所有能力都在 mvf.api（不依赖界面）：list_devices / Acquisition / run_detection /
  fit_calibration / fuse_session / analyze_offsets / sim_demo …
- 数据产物为开放格式：session.json、index.jsonl、observations.jsonl、
  tracks.jsonl、calib.json（schema 见 docs/数据接口与标注草案）。
- 外部系统可以完全绕过本界面，直接读写这些文件或 import mvf.api。

【诚实边界】
- 相机/标定/检测相关页在无 MVS SDK 的机器上会明确报错——不是界面坏了；
- 仿真演示的数字是管线自测，不是实验结论；
- 全部视角都看不到液滴时，系统只输出预测/未知，绝不伪造实测。
"""


class HelpTab(_Tab):
    def __init__(self, master, app):
        super().__init__(master, app)
        text = tk.Text(self, font=("TkDefaultFont", 10), wrap="word")
        text.pack(fill="both", expand=True)
        text.insert("1.0", HELP_TEXT)
        text.configure(state="disabled")


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------
class HostApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("多视觉融合系统上位机 — EWOD 液滴观测（C3 正视 + 斜视冗余）")
        self.geometry("1180x880")
        self.session_root = PROJECT_ROOT / "data" / "raw"
        self.serial_vars = {}
        self._q = queue.Queue()

        notebook = ttk.Notebook(self)
        self._nb = notebook
        notebook.pack(fill="both", expand=True)
        self.guide_tab = GuideTab(notebook, self)
        self.acq_tab = AcquisitionTab(notebook, self)
        self.sessions_tab = SessionsTab(notebook, self)
        self.detect_tab = DetectionTab(notebook, self)
        self.calib_tab = CalibrationTab(notebook, self)
        self.fusion_tab = FusionTab(notebook, self)
        help_tab = HelpTab(notebook, self)
        for tab, title in ((self.guide_tab, "① 操作指引"),
                           (self.acq_tab, "设备与采集"),
                           (self.sessions_tab, "会话与回放"),
                           (self.detect_tab, "检测"),
                           (self.calib_tab, "标定"),
                           (self.fusion_tab, "融合与地图"),
                           (help_tab, "帮助")):
            notebook.add(tab, text=title)

        logbox = ttk.LabelFrame(self, text="运行日志", padding=4)
        logbox.pack(fill="x")
        self.log_text = tk.Text(logbox, height=6, font=("Consolas", 9))
        self.log_text.pack(fill="x")
        notebook.bind("<<NotebookTabChanged>>",
                      lambda e: self.guide_tab.refresh_status()
                      if e.widget.select() == str(self.guide_tab) else None)
        self.log("上位机已启动（mvf.api 集成入口：src/mvf/api.py）")
        self.after(100, self._drain_queue)

    def goto_tab(self, text):
        """跳转到指定标题的页签（操作指引的『去操作』按钮）。"""
        for i in range(len(self._nb.tabs())):
            if self._nb.tab(i, "text") == text:
                self._nb.select(i)
                return

    def refresh_data_tabs(self):
        """数据变化后（采集停止/检测/标定/融合完成）刷新所有相关页签。"""
        try:
            self.sessions_tab.refresh()
        except Exception:
            pass
        try:
            self.detect_tab.refresh()
        except Exception:
            pass
        try:
            self.fusion_tab.refresh()
        except Exception:
            pass
        try:
            self.calib_tab.refresh_list()
        except Exception:
            pass
        try:
            self.guide_tab.refresh_status()
        except Exception:
            pass

    def log(self, msg):
        stamp = time.strftime("%H:%M:%S")
        self.log_text.insert("end", f"[{stamp}] {msg}\n")
        self.log_text.see("end")

    def run_bg(self, fn, on_done=None, label="任务"):
        def worker():
            try:
                result = fn()
                self._q.put((label, on_done, result, None))
            except Exception as e:
                self._q.put((label, on_done, None, e))
        threading.Thread(target=worker, daemon=True).start()

    _ERR_HINTS = [
        ("main thread is not in main loop", "界面线程冲突（软件问题，请把此日志反馈给开发）"),
        ("未知记录", "数据文件格式不对：可能是旧版本产物或文件损坏"),
        ("MVS SDK", "采集机未装海康 MVS SDK——本机无相机时采集/枚举不可用"),
        ("模型文件不存在", "models/ 下缺少检测模型文件"),
        ("No such file", "找不到文件/目录——检查路径与 data/ 结构"),
    ]

    def _friendly_error(self, err):
        text = str(err)
        for key, hint in self._ERR_HINTS:
            if key in text:
                return hint + "\n（详细原因见运行日志）"
        return text

    def _drain_queue(self):
        while True:
            try:
                label, on_done, result, err = self._q.get_nowait()
            except queue.Empty:
                break
            if err is not None:
                self.log(f"✗ {label} 失败: {err}")
                messagebox.showerror(f"{label}失败", self._friendly_error(err))
            elif on_done:
                on_done(result)
        self.after(100, self._drain_queue)


def main():
    app = HostApp()
    app.mainloop()


if __name__ == "__main__":
    main()
