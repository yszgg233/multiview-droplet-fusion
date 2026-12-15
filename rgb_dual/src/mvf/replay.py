# -*- coding: utf-8 -*-
"""mvf.replay — 会话加载、原始帧解码与双路同步回放（P2.1 离线部分）。

目录与字段遵循 docs/数据接口与标注草案_20261030.md §4：
    <session_dir>/session.json   SessionMeta + CameraRecord
    <session_dir>/index.jsonl    FramePacket 流
    <session_dir>/<cam>/         原始帧（.bin 原始字节 或 .png）

解码按 FramePacket.pixel_format 进行：BayerRG/GR/GB/BG8 → BGR，
Mono8 → BGR。未知格式报错，不猜测。

同步回放：按时间戳最近邻配对（容差 tol_ms），配不上的相机该拍置 None——
如实呈现"这一拍另一路没有帧"，不用旧帧冒充同拍。
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterator

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from .schema import FramePacket, SessionMeta


class ReplayError(ValueError):
    """会话文件不完整或帧不可解码。"""


_BAYER_CVT = None


def _bayer_map():
    global _BAYER_CVT
    if _BAYER_CVT is None and cv2 is not None:
        _BAYER_CVT = {
            "BayerRG8": cv2.COLOR_BayerRG2BGR,
            "BayerGR8": cv2.COLOR_BayerGR2BGR,
            "BayerGB8": cv2.COLOR_BayerGB2BGR,
            "BayerBG8": cv2.COLOR_BayerBG2BGR,
        }
    return _BAYER_CVT or {}


@dataclass
class Session:
    """已加载的采集会话。packets 按相机分组、各按 frame_index 排序。"""

    session_dir: Path
    meta: SessionMeta | None
    packets: dict  # camera_id -> [FramePacket]

    @property
    def camera_ids(self) -> list[str]:
        return sorted(self.packets)

    def frames_of(self, camera_id: str) -> list[FramePacket]:
        return self.packets[camera_id]


def load_session(session_dir: Path | str) -> Session:
    """加载并校验一个会话目录。原始影像文件不在此读取，只索引元数据。"""
    d = Path(session_dir)
    meta_path = d / "session.json"
    index_path = d / "index.jsonl"
    if not meta_path.is_file():
        raise ReplayError(f"缺少 session.json: {meta_path}")
    if not index_path.is_file():
        raise ReplayError(f"缺少 index.jsonl: {index_path}")
    with meta_path.open("r", encoding="utf-8") as f:
        meta = SessionMeta.from_dict(json.load(f))
    packets: dict[str, list[FramePacket]] = {}
    with index_path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                pkt = FramePacket.from_dict(json.loads(line))
            except Exception as e:
                raise ReplayError(f"{index_path}:{lineno} {e}") from e
            packets.setdefault(pkt.camera_id, []).append(pkt)
    if not packets:
        raise ReplayError(f"index.jsonl 没有有效帧记录: {index_path}")
    for cam in packets:
        packets[cam].sort(key=lambda p: p.frame_index)
    return Session(session_dir=d, meta=meta, packets=packets)


def read_raw_frame(pkt: FramePacket, session_dir: Path | str) -> np.ndarray:
    """按 FramePacket 读取并解码一帧，返回 BGR ndarray。

    .bin = 原始字节（按 pixel_format 解码）；.png = 直接读图。
    仅按顺序解析：绝对路径、<session_dir>/<image_path>；不搜索父项目。
    """
    if cv2 is None:
        raise ReplayError("opencv 不可用，无法解码帧")
    rel = (pkt.image_path or "").replace("\\", "/")
    if not rel:
        raise ReplayError(f"帧 {pkt.camera_id}:{pkt.frame_index} 无 image_path")

    p = Path(rel)
    candidates: list[Path] = []
    if p.is_absolute():
        candidates.append(p)
    candidates.append(Path(session_dir) / rel)

    path = next((c for c in candidates if c.is_file()), None)
    if path is None:
        raise ReplayError(f"帧文件不存在: {[str(c) for c in candidates]}")

    if path.suffix.lower() == ".png":
        data = np.fromfile(str(path), dtype=np.uint8)  # 中文路径安全读法
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ReplayError(f"PNG 解码失败: {path}")
        return img

    raw = path.read_bytes()
    w, h = pkt.image_width, pkt.image_height
    fmt = (pkt.pixel_format or "unknown").strip()
    if fmt == "Mono8":
        arr = np.frombuffer(raw, dtype=np.uint8, count=w * h).reshape(h, w)
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    cvt = _bayer_map().get(fmt)
    if cvt is None:
        raise ReplayError(f"pixel_format={fmt!r} 不可解码（帧 {pkt.frame_index}）")
    if len(raw) < w * h:
        raise ReplayError(f"原始字节数不足: {len(raw)} < {w * h} ({path})")
    arr = np.frombuffer(raw[:w * h], dtype=np.uint8).reshape(h, w)
    return cv2.cvtColor(arr, cvt)


def sync_pairs(
    session: Session, tol_ms: float = 50.0, anchor_camera: str | None = None
) -> Iterator[tuple[str, FramePacket, dict[str, FramePacket | None]]]:
    """按时间戳最近邻配对多路帧。

    对每路维护单调指针。
    - 若指定 anchor_camera（或会话包含 C1 时默认以 C1 为锚点）：按该相机序列输出节拍；
      其他路先跳过 < anchor_time - tol_ns 的早帧，再比较当前帧与下一帧（若存在），
      选择与 anchor 时间差最小且不超过容差者，配对则推进该路指针；未匹配该路置 None。
    - 否则以各路队首时间最小者为锚点。
    消费锚点，不能重复使用同一其他路帧。
    """
    cams = session.camera_ids
    if not cams:
        return
    if len(cams) < 2:
        for p in session.frames_of(cams[0]):
            yield cams[0], p, {cams[0]: p}
        return

    streams = {c: session.frames_of(c) for c in cams}
    tol_ns = int(tol_ms * 1e6)

    anchor_cam = anchor_camera
    if anchor_cam is None and "C1" in streams:
        anchor_cam = "C1"

    if anchor_cam is not None:
        if anchor_cam not in streams:
            raise ReplayError(f"anchor_camera={anchor_cam!r} 不在会话相机中: {cams}")
        ptr = {c: 0 for c in cams if c != anchor_cam}
        for anchor_pkt in streams[anchor_cam]:
            t_anchor = anchor_pkt.timestamp_ns
            group: dict[str, FramePacket | None] = {anchor_cam: anchor_pkt}
            for c in ptr:
                lst = streams[c]
                j = ptr[c]
                while j < len(lst) and lst[j].timestamp_ns < t_anchor - tol_ns:
                    j += 1
                best_idx = None
                best_dt = None
                for cand_idx in (j, j + 1):
                    if cand_idx < len(lst):
                        dt = abs(lst[cand_idx].timestamp_ns - t_anchor)
                        if dt <= tol_ns and (best_dt is None or dt < best_dt):
                            best_dt = dt
                            best_idx = cand_idx
                if best_idx is not None:
                    group[c] = lst[best_idx]
                    ptr[c] = best_idx + 1
                else:
                    group[c] = None
                    ptr[c] = j
            yield anchor_cam, anchor_pkt, group
        return

    pos = {c: 0 for c in cams}
    while True:
        cand = [(streams[c][pos[c]], c) for c in cams if pos[c] < len(streams[c])]
        if not cand:
            return
        anchor_pkt, anchor = min(cand, key=lambda x: x[0].timestamp_ns)
        pos[anchor] += 1
        group = {anchor: anchor_pkt}
        t_anchor = anchor_pkt.timestamp_ns
        for c in cams:
            if c == anchor:
                continue
            lst = streams[c]
            j = pos[c]
            while j < len(lst) and lst[j].timestamp_ns < t_anchor - tol_ns:
                j += 1
            best_idx = None
            best_dt = None
            for cand_idx in (j, j + 1):
                if cand_idx < len(lst):
                    dt = abs(lst[cand_idx].timestamp_ns - t_anchor)
                    if dt <= tol_ns and (best_dt is None or dt < best_dt):
                        best_dt = dt
                        best_idx = cand_idx
            if best_idx is not None:
                group[c] = lst[best_idx]
                pos[c] = best_idx + 1
            else:
                group[c] = None
                pos[c] = j
        yield anchor, anchor_pkt, group


def time_alignment_rows(
    session: Session, tol_ms: float = 50.0, anchor_camera: str | None = None
) -> list[dict]:
    """生成供 GUI 和时间分析使用的多路对齐行列表。"""
    rows = []
    for anchor, anchor_pkt, group in sync_pairs(
        session, tol_ms=tol_ms, anchor_camera=anchor_camera
    ):
        row = {
            "anchor_camera": anchor,
            "anchor_frame": anchor_pkt.frame_index,
            "frames": {cam: (pkt.frame_index if pkt else None) for cam, pkt in group.items()},
            "delta_ms": {
                cam: ((pkt.timestamp_ns - anchor_pkt.timestamp_ns) / 1e6 if pkt else None)
                for cam, pkt in group.items()
            },
        }
        rows.append(row)
    return rows
