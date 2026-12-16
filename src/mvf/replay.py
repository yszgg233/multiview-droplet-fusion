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

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mvf.schema import FramePacket, SessionMeta  # noqa: E402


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
    meta: SessionMeta
    packets: dict            # camera_id -> [FramePacket]

    @property
    def camera_ids(self):
        return sorted(self.packets)

    def frames_of(self, camera_id):
        return self.packets[camera_id]


def load_session(session_dir) -> Session:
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
    packets = {}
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


def read_raw_frame(pkt: FramePacket, session_dir) -> np.ndarray:
    """按 FramePacket 读取并解码一帧，返回 BGR ndarray。

    .bin = 原始字节（按 pixel_format 解码）；.png = 直接读图。
    image_path 是相对项目根的 POSIX 路径，也兼容相对会话目录。
    """
    if cv2 is None:
        raise ReplayError("opencv 不可用，无法解码帧")
    rel = (pkt.image_path or "").replace("\\", "/")
    if not rel:
        raise ReplayError(f"帧 {pkt.camera_id}:{pkt.frame_index} 无 image_path")
    candidates = [Path(rel)]
    if rel.startswith("data/"):
        # 兼容项目根相对路径：从会话目录向上找项目根
        for parent in [session_dir] + list(Path(session_dir).parents):
            if (Path(parent) / "data").is_dir():
                candidates.append(Path(parent) / rel)
                break
    candidates.append(Path(session_dir) / Path(rel).name)
    parts = rel.split("/")
    if len(parts) >= 2:
        # 兼容 "…/<相机>/<文件名>" 结构：用相机目录名再试一次
        candidates.append(Path(session_dir) / parts[-2] / Path(rel).name)
    path = next((c for c in candidates if c.is_file()), None)
    if path is None:
        raise ReplayError(f"帧文件不存在: 尝试过 {[str(c) for c in candidates]}")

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


def sync_pairs(session: Session, tol_ms=50.0):
    """按时间戳最近邻配对多路帧。

    产出 (anchor_cam, anchor_pkt, {cam: pkt|None})：anchor 是时间轴上
    下一帧所在的相机；容差外的相机置 None（该拍缺帧，不拿旧帧顶替）。
    """
    cams = session.camera_ids
    if len(cams) < 2:
        for p in session.frames_of(cams[0]):
            yield cams[0], p, {cams[0]: p}
        return
    streams = {c: session.frames_of(c) for c in cams}
    pos = {c: 0 for c in cams}
    tol_ns = int(tol_ms * 1e6)
    while True:
        # anchor = 各路队首里时间最早的
        cand = [(streams[c][pos[c]], c) for c in cams if pos[c] < len(streams[c])]
        if not cand:
            return
        anchor_pkt, anchor = min(cand, key=lambda x: x[0].timestamp_ns)
        pos[anchor] += 1
        group = {anchor: anchor_pkt}
        for c in cams:
            if c == anchor:
                continue
            lst = streams[c]
            if pos[c] >= len(lst):
                group[c] = None
                continue
            t_anchor = anchor_pkt.timestamp_ns
            t_cur = lst[pos[c]].timestamp_ns
            if abs(t_cur - t_anchor) <= tol_ns:
                group[c] = lst[pos[c]]
                pos[c] += 1
            else:
                group[c] = None
        yield anchor, anchor_pkt, group
