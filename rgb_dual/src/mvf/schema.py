# -*- coding: utf-8 -*-
"""mvf.schema —— 多视觉融合系统的数据接口草案（v0.1.0）。

对应 [开发计划](../../docs/开发计划.md) §4 的 FramePacket / Observation / TrackState，
并补充会话元数据、标定记录与人工标注记录。设计目标是**可追溯**：

- 每条记录都标明来源相机、帧号、时间戳来源和有效性；
- “实测”“预测”“未知”是三个不同状态，机器可校验，不能互相冒充；
- 坐标、单位、映射方向写入标定记录，不在代码里默认；
- 原始影像只读，派生结果另存（路径字段只记录，不在此移动文件）。

这是**草案**，字段在首批影像评估后可能调整；变更需提升 SCHEMA_VERSION 并在
`docs/数据接口与标注草案_20261030.md` 记录原因。当前版本不做向后兼容。

本模块只依赖标准库，可在没有相机、没有 OpenCV 的机器上运行单测。
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, ClassVar, Dict, Iterable, List, Optional, Sequence, Type, TypeVar

SCHEMA_VERSION = "0.1.0"

#: 相机编号；C5/C6 为候选辅助视角，未安装时不应出现在运行记录里。
CAMERA_IDS = ("C1", "C2", "C3", "C4", "C5", "C6")
#: 芯片区域。unknown 仅用于无法判断区域的记录，不得用于掩盖分区信息缺失。
REGIONS = ("open", "closed", "unknown")
#: 时间戳来源。device_exposure = 设备曝光时间戳；host_receive = 主机收到帧的时间。
TIMESTAMP_SOURCES = ("device_exposure", "host_receive", "unknown")
#: 单视角液滴观测的可定位程度。
#: full=完整轮廓，可定位；truncated=被截断/部分遮挡，可定位但误差按截断处理；
#: unlocalizable=可见但无法可靠给出位置（如只剩高光点）。
OBS_VALIDITY = ("full", "truncated", "unlocalizable")
#: 全局轨迹状态。observed 才能进入“实测覆盖”指标。
TRACK_STATUS = ("observed", "predicted", "unknown")
#: 轨迹位置的种类，必须与 status 一致，防止把预测写成实测。
POSITION_KIND = ("measured", "predicted", "none")
#: 轨迹事件；None 表示无事件。
EVENT_TYPES = ("split", "merge", "enter", "leave", "reassign")
#: 首轮采集的五类遮挡条件（见 docs/首轮采集清单.md）。
OCCLUSION_STATES = ("none", "top_partial", "top_full_aux_ok", "side_blocked", "all_blocked")
#: 运动状态。
MOTION_STATES = ("static", "moving")
#: 标定类型。
CALIB_TYPES = (
    "intrinsics",
    "homography",
    "similarity_2d",
    "rigid_2d",
    "zone_correction",
    "handeye_2d",
)
#: 标注可信度。
LABEL_STATES = ("confirmed", "uncertain", "no_ground_truth")
#: 位置参考来源。
REF_SOURCES = ("independent_camera", "static_mark", "manual_known", "none")

_SESSION_RE = re.compile(r"^\d{8}_s\d{2}_[A-Za-z0-9_.-]+$")
_SLOT_RE = re.compile(r"^[A-Z]+__[A-Z_]+__[A-Z]+$")


class SchemaError(ValueError):
    """记录字段不合法。消息必须能定位到字段名。"""


# ---------------------------------------------------------------------------
# 基础校验
# ---------------------------------------------------------------------------
def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise SchemaError(msg)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _check_str(v: Any, name: str, *, allow_none: bool = False, non_empty: bool = True) -> None:
    if v is None:
        _require(allow_none, f"{name} 不能为 None")
        return
    _require(isinstance(v, str), f"{name} 必须是字符串，实际 {type(v).__name__}")
    if non_empty:
        _require(v.strip() != "", f"{name} 不能为空字符串")


def _check_int(v: Any, name: str, *, minimum: Optional[int] = None,
               allow_none: bool = False) -> None:
    if v is None:
        _require(allow_none, f"{name} 不能为 None")
        return
    _require(isinstance(v, int) and not isinstance(v, bool), f"{name} 必须是整数")
    if minimum is not None:
        _require(v >= minimum, f"{name} 必须 >= {minimum}，实际 {v}")


def _check_enum(v: Any, allowed: Sequence[str], name: str, *, allow_none: bool = False) -> None:
    if v is None:
        _require(allow_none, f"{name} 不能为 None")
        return
    _require(v in allowed, f"{name} 必须是 {tuple(allowed)} 之一，实际 {v!r}")


def _check_vec(v: Any, n: int, name: str) -> None:
    _require(isinstance(v, (list, tuple)) and len(v) == n,
             f"{name} 必须是长度 {n} 的数组")
    for i, x in enumerate(v):
        _require(_is_num(x), f"{name}[{i}] 必须是有限数值")


def _check_xy(v: Any, name: str) -> None:
    if v is not None:
        _check_vec(v, 2, name)


def _check_cov(v: Any, name: str) -> None:
    """2×2 位置协方差（mm²）：对称、半正定。"""
    if v is None:
        return
    _require(isinstance(v, (list, tuple)) and len(v) == 2,
             f"{name} 必须是 2×2 数组")
    a = list(v[0])
    b = list(v[1])
    _check_vec(a, 2, f"{name}[0]")
    _check_vec(b, 2, f"{name}[1]")
    _require(abs(a[1] - b[0]) <= 1e-9 * max(1.0, abs(a[1]), abs(b[0])),
             f"{name} 必须对称：a[0][1]={a[1]} != a[1][0]={b[0]}")
    det = a[0] * b[1] - a[1] * b[0]
    tol = 1e-12 * max(1.0, abs(a[0]), abs(b[1]))
    _require(a[0] >= -tol and b[1] >= -tol and det >= -tol,
             f"{name} 必须是半正定矩阵（主对角非负且行列式非负）")


def _check_session_id(v: str) -> None:
    _check_str(v, "session_id")
    _require(bool(_SESSION_RE.match(v)),
             "session_id 必须形如 20261030_s01_open_occl（日期_会话号_短名）")


def condition_slot(region: str, occlusion: str, motion: str) -> str:
    """生成 20 个条件槽位编号，例如 OPEN__TOP_FULL_AUX_OK__MOVING。"""
    # 正式槽位只接受 open/closed；unknown 仅用于无法判断区的记录，不组成槽位。
    _check_enum(region, ("open", "closed"), "region")
    _check_enum(occlusion, OCCLUSION_STATES, "occlusion")
    _check_enum(motion, MOTION_STATES, "motion")
    return f"{region.upper()}__{occlusion.upper()}__{motion.upper()}"


def parse_slot(slot: str) -> Dict[str, str]:
    """解析槽位编号；同时校验枚举值，防止手写错拼。"""
    _check_str(slot, "slot")
    _require(bool(_SLOT_RE.match(slot)), f"槽位格式不合法: {slot!r}")
    region, occlusion, motion = (s.lower() for s in slot.split("__"))
    _check_enum(region, ("open", "closed"), "region")
    _check_enum(occlusion, OCCLUSION_STATES, "occlusion")
    _check_enum(motion, MOTION_STATES, "motion")
    return {"region": region, "occlusion": occlusion, "motion": motion}


# ---------------------------------------------------------------------------
# 记录基类
# ---------------------------------------------------------------------------
class _Record:
    KIND: ClassVar[str] = ""

    def to_dict(self) -> Dict[str, Any]:
        """转成可直接 json.dump 的字典；kind/schema_version 由基类补。"""
        out: Dict[str, Any] = {f.name: getattr(self, f.name) for f in fields(self)}
        out["kind"] = self.KIND
        out["schema_version"] = SCHEMA_VERSION
        return out

    def validate(self) -> None:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "_Record":
        _require(isinstance(data, dict), f"{cls.__name__}.from_dict 需要 dict")
        _require(data.get("kind") == cls.KIND,
                 f"记录 kind 应为 {cls.KIND!r}，实际 {data.get('kind')!r}")
        ver = data.get("schema_version", SCHEMA_VERSION)
        _require(ver == SCHEMA_VERSION,
                 f"schema_version 不匹配：文件 {ver!r}，当前 {SCHEMA_VERSION!r}")
        names = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in names}
        try:
            obj = cls(**kwargs)  # type: ignore[arg-type]
        except TypeError as e:
            raise SchemaError(f"{cls.__name__} 字段缺失或类型不符: {e}") from e
        obj.validate()
        return obj


R = TypeVar("R", bound=_Record)


# ---------------------------------------------------------------------------
# FramePacket
# ---------------------------------------------------------------------------
@dataclass
class FramePacket(_Record):
    """一帧原始图像的元数据。

    图像本身保存在磁盘（image_path）或由采集器持有时，本记录只描述来源与有效性。
    frame_index 是**该相机在该会话内的单调序号**，从 0 开始，不跨会话复用。
    """

    KIND: ClassVar[str] = "frame"

    session_id: str
    camera_id: str
    frame_index: int
    image_width: int
    image_height: int
    timestamp_ns: Optional[int] = None
    timestamp_source: str = "unknown"
    host_receive_ns: Optional[int] = None
    device_serial: Optional[str] = None
    exposure_us: Optional[float] = None
    gain_db: Optional[float] = None
    pixel_format: str = "unknown"
    config_version: str = "unknown"
    image_path: Optional[str] = None
    valid: bool = True
    invalid_reason: Optional[str] = None

    def validate(self) -> None:
        _check_session_id(self.session_id)
        _check_enum(self.camera_id, CAMERA_IDS, "camera_id")
        _check_int(self.frame_index, "frame_index", minimum=0)
        _check_int(self.image_width, "image_width", minimum=1)
        _check_int(self.image_height, "image_height", minimum=1)
        _check_enum(self.timestamp_source, TIMESTAMP_SOURCES, "timestamp_source")
        _check_int(self.timestamp_ns, "timestamp_ns", minimum=1, allow_none=True)
        _check_int(self.host_receive_ns, "host_receive_ns", minimum=1, allow_none=True)
        for name in ("device_serial", "pixel_format", "config_version", "image_path",
                     "invalid_reason"):
            _check_str(getattr(self, name), name, allow_none=True)
        _require(isinstance(self.valid, bool), "valid 必须是 bool")
        _require(isinstance(self.exposure_us, (int, float)) and not isinstance(self.exposure_us, bool)
                 if self.exposure_us is not None else True, "exposure_us 必须是数值")
        _require(isinstance(self.gain_db, (int, float)) and not isinstance(self.gain_db, bool)
                 if self.gain_db is not None else True, "gain_db 必须是数值")

        if self.timestamp_source != "unknown":
            _require(self.timestamp_ns is not None,
                     "标注了 timestamp_source 就必须给出 timestamp_ns")
        if self.valid:
            _require(self.invalid_reason is None,
                     "valid=True 时不应填写 invalid_reason")
        else:
            _check_str(self.invalid_reason, "invalid_reason", non_empty=True)
        if self.timestamp_ns is not None and self.host_receive_ns is not None:
            # 主机接收时间不应早于曝光时间；允许 0 延迟，明显倒挂说明字段填反了。
            _require(self.host_receive_ns >= self.timestamp_ns,
                     "host_receive_ns 早于 timestamp_ns，时间戳来源可能填反")


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------
@dataclass
class Observation(_Record):
    """单相机单帧内一个液滴观测。

    chip_xy_mm 是映射到芯片平面后的位置；映射必须来自 calibration_id 指向的标定记录。
    validity=unlocalizable 时不得填位置，只能用于可见性/状态统计。
    """

    KIND: ClassVar[str] = "observation"

    obs_id: str
    session_id: str
    camera_id: str
    frame_index: int
    region: str
    validity: str
    detector_version: str
    local_track_id: Optional[str] = None
    bbox_px: Optional[List[float]] = None
    mask_path: Optional[str] = None
    area_px: Optional[float] = None
    chip_xy_mm: Optional[List[float]] = None
    electrode_rc: Optional[List[int]] = None
    cov_mm2: Optional[List[List[float]]] = None
    quality: Optional[float] = None
    quality_basis: Dict[str, Any] = field(default_factory=dict)
    calibration_id: Optional[str] = None

    def validate(self) -> None:
        _check_str(self.obs_id, "obs_id")
        _check_session_id(self.session_id)
        _check_enum(self.camera_id, CAMERA_IDS, "camera_id")
        _check_int(self.frame_index, "frame_index", minimum=0)
        _check_enum(self.region, REGIONS, "region")
        _check_enum(self.validity, OBS_VALIDITY, "validity")
        _check_str(self.detector_version, "detector_version")
        _check_str(self.local_track_id, "local_track_id", allow_none=True)
        _check_str(self.mask_path, "mask_path", allow_none=True)
        _check_str(self.calibration_id, "calibration_id", allow_none=True)

        if self.bbox_px is not None:
            _check_vec(self.bbox_px, 4, "bbox_px")
            _require(self.bbox_px[2] >= self.bbox_px[0] and self.bbox_px[3] >= self.bbox_px[1],
                     "bbox_px 应为 [x0, y0, x1, y1] 且 x1>=x0, y1>=y0")
        if self.area_px is not None:
            _require(_is_num(self.area_px) and self.area_px >= 0,
                     "area_px 必须是非负数值")
        if self.quality is not None:
            _require(_is_num(self.quality) and 0.0 <= float(self.quality) <= 1.0,
                     "quality 必须在 [0, 1] 内")
        _require(isinstance(self.quality_basis, dict), "quality_basis 必须是 dict")
        _check_xy(self.chip_xy_mm, "chip_xy_mm")
        _check_cov(self.cov_mm2, "cov_mm2")

        if self.electrode_rc is not None:
            _check_vec(self.electrode_rc, 2, "electrode_rc")
            for i, x in enumerate(self.electrode_rc):
                _require(isinstance(x, int) and not isinstance(x, bool) and x >= 0,
                         f"electrode_rc[{i}] 必须是非负整数")

        if self.validity == "unlocalizable":
            _require(self.chip_xy_mm is None, "unlocalizable 观测不得填写 chip_xy_mm")
            _require(self.cov_mm2 is None, "unlocalizable 观测不得填写 cov_mm2")
            _require(self.electrode_rc is None, "unlocalizable 观测不得填写 electrode_rc")
        else:
            _require(self.chip_xy_mm is not None,
                     f"{self.validity} 观测必须给出 chip_xy_mm")
            _require(self.calibration_id is not None,
                     f"{self.validity} 观测必须注明 calibration_id")


# ---------------------------------------------------------------------------
# TrackState
# ---------------------------------------------------------------------------
@dataclass
class TrackState(_Record):
    """某一帧的全局轨迹状态。

    三态约束（机器校验）：
    - observed  ：position_kind=measured，必须有 source_obs_ids 和位置；
    - predicted ：position_kind=predicted，不得有 source_obs_ids（不能是实测）；
    - unknown   ：position_kind=none，不得有位置。
    这样“全部视角不可见时不生成伪实测”不靠自觉。
    """

    KIND: ClassVar[str] = "track"

    track_id: str
    session_id: str
    frame_index: int
    timestamp_ns: int
    status: str
    position_kind: str
    region: str
    chip_xy_mm: Optional[List[float]] = None
    electrode_rc: Optional[List[int]] = None
    cov_mm2: Optional[List[List[float]]] = None
    source_obs_ids: List[str] = field(default_factory=list)
    last_measured_ns: Optional[int] = None
    data_age_ms: Optional[float] = None
    identity_ambiguous: bool = False
    event: Optional[str] = None
    related_track_ids: List[str] = field(default_factory=list)

    def validate(self) -> None:
        _check_str(self.track_id, "track_id")
        _check_session_id(self.session_id)
        _check_int(self.frame_index, "frame_index", minimum=0)
        _check_int(self.timestamp_ns, "timestamp_ns", minimum=1)
        _check_enum(self.status, TRACK_STATUS, "status")
        _check_enum(self.position_kind, POSITION_KIND, "position_kind")
        _check_enum(self.region, REGIONS, "region")
        _check_enum(self.event, EVENT_TYPES, "event", allow_none=True)
        _check_xy(self.chip_xy_mm, "chip_xy_mm")
        _check_cov(self.cov_mm2, "cov_mm2")
        _check_int(self.last_measured_ns, "last_measured_ns", minimum=1, allow_none=True)
        _require(isinstance(self.identity_ambiguous, bool), "identity_ambiguous 必须是 bool")
        _require(isinstance(self.source_obs_ids, list), "source_obs_ids 必须是 list")
        for i, s in enumerate(self.source_obs_ids):
            _check_str(s, f"source_obs_ids[{i}]")
        _require(isinstance(self.related_track_ids, list), "related_track_ids 必须是 list")
        for i, s in enumerate(self.related_track_ids):
            _check_str(s, f"related_track_ids[{i}]")
        if self.electrode_rc is not None:
            _check_vec(self.electrode_rc, 2, "electrode_rc")
        if self.data_age_ms is not None:
            _require(_is_num(self.data_age_ms) and self.data_age_ms >= 0,
                     "data_age_ms 必须是非负数值")
        if self.last_measured_ns is not None:
            _require(self.last_measured_ns <= self.timestamp_ns,
                     "last_measured_ns 不能晚于当前帧 timestamp_ns")

        if self.status == "observed":
            _require(self.position_kind == "measured",
                     "status=observed 时 position_kind 必须是 measured")
            _require(len(self.source_obs_ids) > 0,
                     "status=observed 必须给出 source_obs_ids")
            _require(self.chip_xy_mm is not None,
                     "status=observed 必须有位置")
            _require(self.last_measured_ns == self.timestamp_ns,
                     "status=observed 时 last_measured_ns 应等于当前 timestamp_ns")
        elif self.status == "predicted":
            _require(self.position_kind == "predicted",
                     "status=predicted 时 position_kind 必须是 predicted")
            _require(len(self.source_obs_ids) == 0,
                     "status=predicted 不得携带 source_obs_ids（预测不是实测）")
        else:  # unknown
            _require(self.position_kind == "none",
                     "status=unknown 时 position_kind 必须是 none")
            _require(self.chip_xy_mm is None, "status=unknown 不得填写位置")
            _require(self.cov_mm2 is None, "status=unknown 不得填写协方差")
            _require(len(self.source_obs_ids) == 0,
                     "status=unknown 不得携带 source_obs_ids")

        if self.event in ("split", "merge", "reassign"):
            _require(len(self.related_track_ids) > 0,
                     f"event={self.event} 必须给出 related_track_ids")


# ---------------------------------------------------------------------------
# AnnotationRecord
# ---------------------------------------------------------------------------
@dataclass
class AnnotationRecord(_Record):
    """人工/半自动标注的一条真值或可见性判断。

    ref_source=none 表示该条没有可靠位置真值；此时 label_state 只能是
    uncertain 或 no_ground_truth，不得标记 confirmed 位置。
    """

    KIND: ClassVar[str] = "annotation"

    session_id: str
    camera_id: str
    frame_index: int
    label_state: str
    annotator: str
    annotated_at: str
    region: str = "unknown"
    occlusion: Optional[str] = None
    motion: Optional[str] = None
    target_key: Optional[str] = None
    ref_xy_mm: Optional[List[float]] = None
    ref_source: str = "none"
    ref_uncertainty_mm: Optional[float] = None
    identity_ref: Optional[str] = None
    event: Optional[str] = None
    visible_cameras: List[str] = field(default_factory=list)
    occluded_cameras: List[str] = field(default_factory=list)
    notes: Optional[str] = None

    def validate(self) -> None:
        _check_session_id(self.session_id)
        _check_enum(self.camera_id, CAMERA_IDS + ("*",), "camera_id")
        _check_int(self.frame_index, "frame_index", minimum=0)
        _check_enum(self.label_state, LABEL_STATES, "label_state")
        _check_str(self.annotator, "annotator")
        _check_str(self.annotated_at, "annotated_at")
        _check_enum(self.region, REGIONS, "region")
        _check_enum(self.occlusion, OCCLUSION_STATES, "occlusion", allow_none=True)
        _check_enum(self.motion, MOTION_STATES, "motion", allow_none=True)
        _check_enum(self.ref_source, REF_SOURCES, "ref_source")
        _check_enum(self.event, EVENT_TYPES, "event", allow_none=True)
        for name in ("target_key", "identity_ref", "notes"):
            _check_str(getattr(self, name), name, allow_none=True)
        _check_xy(self.ref_xy_mm, "ref_xy_mm")
        if self.ref_uncertainty_mm is not None:
            _require(_is_num(self.ref_uncertainty_mm) and self.ref_uncertainty_mm >= 0,
                     "ref_uncertainty_mm 必须是非负数值")
        for lst_name in ("visible_cameras", "occluded_cameras"):
            lst = getattr(self, lst_name)
            _require(isinstance(lst, list), f"{lst_name} 必须是 list")
            for i, c in enumerate(lst):
                _check_enum(c, CAMERA_IDS, f"{lst_name}[{i}]")

        if self.ref_source == "none":
            _require(self.ref_xy_mm is None,
                     "ref_source=none 时不得填写 ref_xy_mm（没有可靠参考）")
        else:
            _require(self.ref_xy_mm is not None,
                     f"ref_source={self.ref_source} 必须给出 ref_xy_mm")
            _require(self.ref_uncertainty_mm is not None,
                     f"ref_source={self.ref_source} 必须给出 ref_uncertainty_mm")
        if self.label_state == "no_ground_truth":
            _require(self.ref_source == "none",
                     "label_state=no_ground_truth 时 ref_source 必须为 none")


# ---------------------------------------------------------------------------
# CalibrationRecord
# ---------------------------------------------------------------------------
@dataclass
class CalibrationRecord(_Record):
    """一次标定的结果与适用条件。

    homography 类型强制 mapping_from=image_undistorted、mapping_to=chip_plane，
    对应项目命名 H_chip_from_image（开发计划 P3.1/P3.2）。
    移动相机必须给出 pose；静态相机不允许把某一姿态外推到其他姿态。
    """

    KIND: ClassVar[str] = "calibration"

    calib_id: str
    camera_id: str
    calib_type: str
    mapping_from: str
    mapping_to: str
    units_from: str
    units_to: str
    image_width: int
    image_height: int
    reference_height_mm: float
    date: str
    operator: str
    file: Optional[str] = None
    rms: Optional[float] = None
    n_points: Optional[int] = None
    max_residual: Optional[float] = None
    pose: Optional[Dict[str, Any]] = None
    independent_check: Optional[Dict[str, Any]] = None
    software_version: str = "unknown"
    notes: Optional[str] = None

    def validate(self) -> None:
        _check_str(self.calib_id, "calib_id")
        _check_enum(self.camera_id, CAMERA_IDS, "camera_id")
        _check_enum(self.calib_type, CALIB_TYPES, "calib_type")
        for name in ("mapping_from", "mapping_to", "units_from", "units_to", "date",
                     "operator", "software_version"):
            _check_str(getattr(self, name), name)
        _check_int(self.image_width, "image_width", minimum=1)
        _check_int(self.image_height, "image_height", minimum=1)
        _require(_is_num(self.reference_height_mm), "reference_height_mm 必须是数值")
        _check_str(self.file, "file", allow_none=True)
        _check_int(self.n_points, "n_points", minimum=1, allow_none=True)
        for name in ("rms", "max_residual"):
            v = getattr(self, name)
            if v is not None:
                _require(_is_num(v) and v >= 0, f"{name} 必须是非负数值")
        if self.independent_check is not None:
            _require(isinstance(self.independent_check, dict),
                     "independent_check 必须是 dict")
            ic = self.independent_check
            _require("n" in ic and "median" in ic and "units" in ic,
                     "independent_check 至少包含 n、median、units（独立检查点误差）")
            _require(_is_num(ic["median"]) and ic["median"] >= 0,
                     "independent_check.median 必须是非负数值")
        if self.calib_type == "homography":
            _require(self.mapping_from == "image_undistorted",
                     "homography 的 mapping_from 必须写 image_undistorted（先去畸变）")
            _require(self.mapping_to == "chip_plane",
                     "homography 的 mapping_to 必须写 chip_plane")
        if self.camera_id in ("C2", "C4") and self.calib_type != "intrinsics":
            _require(self.pose is not None,
                     "移动相机 C2/C4 的非内参标定必须记录采集时刻位姿 pose")


# ---------------------------------------------------------------------------
# SessionMeta
# ---------------------------------------------------------------------------
@dataclass
class CameraRecord(_Record):
    """会话内一台相机的配置快照。"""

    KIND: ClassVar[str] = "camera"

    camera_id: str
    role: str
    mount: str
    model: str = "unknown"
    device_serial: Optional[str] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    fps: Optional[float] = None
    exposure_us: Optional[float] = None
    gain_db: Optional[float] = None
    lens: Optional[str] = None
    timestamp_source: str = "unknown"
    calibration_id: Optional[str] = None
    pose: Optional[Dict[str, Any]] = None

    def validate(self) -> None:
        _check_enum(self.camera_id, CAMERA_IDS, "camera_id")
        _check_str(self.role, "role")
        _check_enum(self.mount, ("fixed", "robot_end_effector", "unknown"), "mount")
        _check_str(self.model, "model")
        _check_str(self.lens, "lens", allow_none=True)
        _check_str(self.device_serial, "device_serial", allow_none=True)
        _check_str(self.calibration_id, "calibration_id", allow_none=True)
        _check_enum(self.timestamp_source, TIMESTAMP_SOURCES, "timestamp_source")
        _check_int(self.image_width, "image_width", minimum=1, allow_none=True)
        _check_int(self.image_height, "image_height", minimum=1, allow_none=True)
        if self.fps is not None:
            _require(_is_num(self.fps) and self.fps > 0, "fps 必须是正数")
        if self.mount == "robot_end_effector" and self.pose is None:
            # 允许缺失（尚未采集时），但会记录在会话备注中；此处只校验类型
            pass


@dataclass
class SessionMeta(_Record):
    """一次采集会话的配置与条件。session_id 必须与目录名一致。"""

    KIND: ClassVar[str] = "session"

    session_id: str
    date: str
    cameras: List[CameraRecord] = field(default_factory=list)
    operator: str = "unknown"
    chip_id: str = "unknown"
    assembly: str = "unknown"
    lighting: str = "unknown"
    regions_covered: List[str] = field(default_factory=list)
    condition_slots: List[str] = field(default_factory=list)
    time_sync: Dict[str, Any] = field(default_factory=dict)
    random_seed: Optional[int] = None
    calibrations: List[str] = field(default_factory=list)
    notes: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        out = super().to_dict()
        out["cameras"] = [cam.to_dict() for cam in self.cameras]
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SessionMeta":
        # 嵌套的 CameraRecord 在 JSON 里是普通 dict，先还原再走统一校验。
        data = dict(data)
        cams = data.get("cameras")
        if isinstance(cams, list):
            data["cameras"] = [
                CameraRecord.from_dict(c) if isinstance(c, dict) else c for c in cams
            ]
        return super().from_dict(data)  # type: ignore[return-value]

    def validate(self) -> None:
        _check_session_id(self.session_id)
        _check_str(self.date, "date")
        for name in ("operator", "chip_id", "assembly", "lighting"):
            _check_str(getattr(self, name), name)
        _require(isinstance(self.cameras, list) and len(self.cameras) > 0,
                 "cameras 至少包含一台相机")
        seen = set()
        for i, cam in enumerate(self.cameras):
            _require(isinstance(cam, CameraRecord), f"cameras[{i}] 必须是 CameraRecord")
            cam.validate()
            _require(cam.camera_id not in seen,
                     f"cameras 中相机 {cam.camera_id} 重复")
            seen.add(cam.camera_id)
        for name in ("regions_covered",):
            lst = getattr(self, name)
            _require(isinstance(lst, list), f"{name} 必须是 list")
            for i, r in enumerate(lst):
                _check_enum(r, REGIONS, f"{name}[{i}]")
        _require(isinstance(self.condition_slots, list), "condition_slots 必须是 list")
        for i, slot in enumerate(self.condition_slots):
            try:
                parse_slot(slot)
            except SchemaError as e:
                raise SchemaError(f"condition_slots[{i}]: {e}") from e
        _require(isinstance(self.time_sync, dict), "time_sync 必须是 dict")
        _check_int(self.random_seed, "random_seed", minimum=0, allow_none=True)
        _require(isinstance(self.calibrations, list), "calibrations 必须是 list")
        _check_str(self.notes, "notes", allow_none=True)


# ---------------------------------------------------------------------------
# JSONL 读写
# ---------------------------------------------------------------------------
_REGISTRY: Dict[str, Type[_Record]] = {
    cls.KIND: cls
    for cls in (FramePacket, Observation, TrackState, AnnotationRecord,
                CalibrationRecord, CameraRecord, SessionMeta)
}


def record_from_dict(data: Dict[str, Any]) -> _Record:
    """按 kind 分派并校验。未知 kind 直接报错，避免静默丢数据。"""
    _require(isinstance(data, dict), "记录必须是 dict")
    kind = data.get("kind")
    _require(kind in _REGISTRY, f"未知记录 kind={kind!r}；已注册 {tuple(_REGISTRY)}")
    return _REGISTRY[kind].from_dict(data)


def write_jsonl(path: str | Path, records: Iterable[_Record]) -> int:
    """逐条校验后写入 UTF-8 JSONL（每行一个记录）。返回条数。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            rec.validate()
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> List[_Record]:
    """读取 JSONL 并逐条校验。返回记录列表，顺序保持文件顺序。"""
    out: List[_Record] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                raise SchemaError(f"{path}:{lineno} JSON 解析失败: {e}") from e
            try:
                out.append(record_from_dict(data))
            except SchemaError as e:
                raise SchemaError(f"{path}:{lineno} {e}") from e
    return out
