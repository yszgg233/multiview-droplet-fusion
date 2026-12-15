# -*- coding: utf-8 -*-
"""mvf —— 多视觉融合系统的共享数据接口（草案实现）。

目前只有 schema：FramePacket / Observation / TrackState / AnnotationRecord /
CalibrationRecord / SessionMeta 的字段定义与校验。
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
