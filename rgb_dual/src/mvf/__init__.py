# -*- coding: utf-8 -*-
"""mvf —— 双 RGB 相机离线融合独立分支。

本包为 rgb_dual 独立工作区，提供相机无关的核心几何、模式、融合与回放功能，
配合 OpenCV RGB 采集后端工作，不依赖任何工业专有 SDK。
"""

from .schema import (  # noqa: F401
    SCHEMA_VERSION,
    SchemaError,
    FramePacket,
    Observation,
    TrackState,
    AnnotationRecord,
    CalibrationRecord,
    CameraRecord,
    SessionMeta,
    condition_slot,
    parse_slot,
    read_jsonl,
    write_jsonl,
)
