# -*- coding: utf-8 -*-
"""mvf.perception — 液滴检测管线（Step 6：letterbox → ONNX → 反变换 → Observation）。

模型：models/yolo11n_lm_drop.onnx（检测权重不随本仓库分发，需用户自备并放入 models/；
 Ultralytics YOLO11 导出受 AGPL-3.0 约束，见仓库 THIRD_PARTY.md）：
- 输入 1×3×2048×2048；训练分布为 2048² 低倍镜暗场、液滴约 19 px；
- 输出为 ultralytics 原始导出：布局可能是 (1, 5, N) 或 (1, N, 5)，
  这里做**形状嗅探**（通道数=4+类别数 在轴 1 或轴 2），不硬编码朝向；
- 1 类 droplet，推荐 conf 0.25。

诚实边界：letterbox/后处理用合成数据单测验证几何正确性；真实检测效果
要等 CA050 实拍影像（P4.2），训练分布≠CA050 视场，不能假定直接泛化。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None


class PerceptionError(ValueError):
    """检测管线输入/模型不合法。"""


def compute_model_hash(model_path: str | Path) -> str:
    """计算模型文件的 SHA256 哈希值。"""
    path = Path(model_path)
    if not path.is_file():
        raise PerceptionError(f"模型文件不存在: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def detector_version_from_path(model_path: str | Path, hash_len: int = 12) -> str:
    """生成检测器版本标识，格式为 {stem}@{hash[:hash_len]}。"""
    path = Path(model_path)
    full_hash = compute_model_hash(path)
    return f"{path.stem}@{full_hash[:hash_len]}"


# ---------------------------------------------------------------------------
# letterbox 与坐标反变换（纯几何，独立于模型，可确定性单测）
# ---------------------------------------------------------------------------
def letterbox(bgr, size=2048, pad_value=114):
    """等比缩放 + 居中填充到 size×size。返回 (canvas, scale, pad_x, pad_y)。

    原图点 (x, y) → 网络输入 (x*scale + pad_x, y*scale + pad_y)。
    """
    if cv2 is None:
        raise PerceptionError("opencv 不可用")
    h, w = bgr.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1
                         else cv2.INTER_LINEAR)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def map_boxes_back(boxes_xyxy, scale, pad_x, pad_y, orig_w, orig_h):
    """网络输入坐标的框 → 原图坐标，并裁剪到图内。"""
    out = []
    for x0, y0, x1, y1 in boxes_xyxy:
        bx0 = (x0 - pad_x) / scale
        by0 = (y0 - pad_y) / scale
        bx1 = (x1 - pad_x) / scale
        by1 = (y1 - pad_y) / scale
        bx0, bx1 = sorted((min(max(bx0, 0.0), orig_w), min(max(bx1, 0.0), orig_w)))
        by0, by1 = sorted((min(max(by0, 0.0), orig_h), min(max(by1, 0.0), orig_h)))
        out.append((bx0, by0, bx1, by1))
    return out


# ---------------------------------------------------------------------------
# ONNX 检测器
# ---------------------------------------------------------------------------
class DropletDetector:
    """yolo11n 液滴检测器（单类 droplet）。"""

    def __init__(self, model_path, conf=0.25, iou=0.45, input_size=2048):
        if ort is None or cv2 is None:
            raise PerceptionError("onnxruntime/opencv 不可用")
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise PerceptionError(f"模型文件不存在: {self.model_path}")
        self.conf = float(conf)
        self.iou = float(iou)
        self.input_size = int(input_size)
        self.session = ort.InferenceSession(str(self.model_path),
                                            providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        # 模型输入分辨率以 ONNX 声明为准，不凭文件名推断
        dims = [d if isinstance(d, int) else self.input_size for d in inp.shape[2:]]
        self.input_size = dims[0]
        self.model_input_hw = (dims[0], dims[1])
        out = self.session.get_outputs()[0]
        self.output_name = out.name

    @staticmethod
    def _split_output(raw):
        """ultralytics raw 输出 → (boxes_cxcywh (N,4), scores (N,))。

        形状嗅探：5 = 4 坐标 + 1 类别分数。兼容 (1,5,N) 与 (1,N,5)。
        """
        arr = np.asarray(raw)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            raise PerceptionError(f"ONNX 输出维度异常: {arr.shape}")
        if arr.shape[0] == 5 and arr.shape[0] <= arr.shape[1]:
            arr = arr.T          # (5, N) → (N, 5)
        elif arr.shape[1] != 5:
            raise PerceptionError(f"输出不含 5 通道（4+1 类）: {arr.shape}")
        return arr[:, :4], arr[:, 4]

    def _nms(self, boxes_xyxy, scores):
        if len(boxes_xyxy) == 0:
            return []
        rects = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes_xyxy]
        idx = cv2.dnn.NMSBoxes(rects, [float(s) for s in scores],
                               self.conf, self.iou)
        if idx is None:
            return []
        idx = np.asarray(idx).reshape(-1)
        return idx.tolist()

    def detect(self, bgr):
        """BGR 图 → [(x0, y0, x1, y1, score)]（原图坐标，已 NMS）。"""
        h, w = bgr.shape[:2]
        canvas, scale, pad_x, pad_y = letterbox(bgr, self.input_size)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[None]            # HWC → 1CHW
        raw = self.session.run([self.output_name], {self.input_name: blob})[0]
        cxcywh, scores = self._split_output(raw)
        keep = scores >= self.conf
        cxcywh, scores = cxcywh[keep], scores[keep]
        if len(cxcywh) == 0:
            return []
        half = cxcywh[:, 2:4] / 2.0
        boxes = np.concatenate([cxcywh[:, :2] - half, cxcywh[:, :2] + half], axis=1)
        idx = self._nms(boxes.tolist(), scores.tolist())
        detections = []
        for i in idx:
            x0, y0, x1, y1 = map_boxes_back([boxes[i]], scale, pad_x, pad_y, w, h)[0]
            detections.append((x0, y0, x1, y1, float(scores[i])))
        return detections


# ---------------------------------------------------------------------------
# 检测 → Observation 字段（chip 映射在 fusion 之外、构造时完成）
# ---------------------------------------------------------------------------
def bbox_center_and_side(box):
    x0, y0, x1, y1, _s = box
    return ((x0 + x1) / 2.0, (y0 + y1) / 2.0), (x1 - x0, y1 - y0)


def validity_of(box, image_w, image_h, border_px=2.0):
    """截断启发式 v0：框贴到图像边界（±border_px）记 truncated，否则 full。

    这只是几何启发式；机械臂遮挡导致的半遮挡要靠标注复核，不在检测层断言。
    """
    x0, y0, x1, y1 = box[:4]
    touch = (x0 <= border_px or y0 <= border_px
             or x1 >= image_w - border_px or y1 >= image_h - border_px)
    return "truncated" if touch else "full"


def detections_to_observations(dets, *, session_id, camera_id, frame_index,
                               region, detector_version, H_chip_from_image,
                               calibration_id, image_w, image_h,
                               default_cov_mm2=None, qualities=None):
    """检测结果（原图 px）→ Observation dict 列表（chip mm）。

    位置用**框中心**经 H 映射到芯片平面。注意：斜视液滴的框中心≠足迹中心，
    该系统偏差按 Step 5 的约定另行校正，这里不做、不隐藏（调用方决定是否传入
    已校正的 H）。default_cov_mm2 为该路标定误差预算（2×2，mm²）。
    """
    from mvf.geometry import apply_H   # 局部导入避免无谓的强依赖
    obs_list = []
    centers = []
    for i, d in enumerate(dets):
        (cx, cy), (_bw, _bh) = bbox_center_and_side(d)
        centers.append([cx, cy])
    mapped = apply_H(np.asarray(H_chip_from_image, dtype=np.float64),
                     centers) if centers else []
    for i, d in enumerate(dets):
        x0, y0, x1, y1, score = d
        cx, cy = mapped[i]
        validity = validity_of(d, image_w, image_h)
        quality = float(score) if qualities is None else float(qualities[i])
        obs_list.append({
            "obs_id": f"{camera_id}:{frame_index:06d}:obs{i + 1:03d}",
            "session_id": session_id,
            "camera_id": camera_id,
            "frame_index": frame_index,
            "region": region,
            "validity": validity,
            "detector_version": detector_version,
            "bbox_px": [float(x0), float(y0), float(x1), float(y1)],
            "area_px": float((x1 - x0) * (y1 - y0)),
            "chip_xy_mm": [float(cx), float(cy)],
            "cov_mm2": default_cov_mm2,
            "quality": quality,
            "quality_basis": {"detector_score": float(score),
                              "validity_rule": "border_touch_v0"},
            "calibration_id": calibration_id,
        })
    return obs_list
