# -*- coding: utf-8 -*-
"""mvf.hik_camera — 海康工业相机采集封装（序列号绑定 + 双路采集版）。

来源与适配记录（复用上游模块须记录来源、依赖与改动）：

  复制自:   项目内部早期单相机采集封装 hik_camera.py（2026-10-30 版本）
  适配日期: 2026-10-31
  依赖:     海康 MVS SDK Python 绑定 MvImport（MVCAM_COMMON_RUNENV 或默认安装
            路径）；numpy / opencv。无 SDK 机器上 HAS_HIK=False，纯逻辑可单测。

  适配改动（相对原版）:
    1. enum_devices(): 返回型号/序列号/用户自定义名/传输层/IP；
       enum() 保留原 (idx, transport, model, ip) 元组格式不变；
    2. 新增 open_by_serial(): 按序列号打开。序列号是唯一稳定的角色绑定键，
       枚举序号会随插拔顺序变化——接第二台相机后按序号 open 会静默互换角色
       （见 configs/camera_inventory.yaml binding.hik_policy）；
    3. open(idx) 行为保持原样（含越界回退 idx=0），仅供单相机旧流程使用；
    4. 取帧线程额外保留原始字节（Bayer/Mono，未转 BGR）和主机接收时间戳
       （time.time_ns / time.perf_counter_ns，在转换之前取），供 FramePacket
       落盘与时间偏移分析；latest_raw_frame() / latest_frame_info() 取用；
    5. 新增 pixel_format_name() / get_float_value() 辅助；SDK 调用边界收敛到
       _raw_enum()，无 SDK 环境用 mock 即可覆盖枚举与打开逻辑的单测。

防卡设计（沿用原版）:
  1. 主动取帧 MV_CC_GetOneFrameTimeout，不堆积帧缓冲；
  2. 打开时把帧率上限压到 max_fps（默认 15）；
  3. get_frame() 永远返回"最新一帧"。

注意: 相机独占访问（MV_ACCESS_Exclusive）。采集前必须关闭海康 MVS 客户端。
"""

import json
import os
import sys
import tempfile
import threading
import time
from ctypes import *

try:
    import numpy as np
    import cv2
except ImportError:
    np = cv2 = None


def _find_mvimport():
    """定位 MVS 的 Python 绑定目录 MvImport（不在系统 site-packages 里）。"""
    candidates = []
    runenv = os.environ.get("MVCAM_COMMON_RUNENV")
    if runenv:
        candidates.append(os.path.join(runenv, "Samples", "Python", "MvImport"))
    for base in (r"C:\Program Files (x86)\MVS", r"C:\Program Files\MVS"):
        candidates.append(os.path.join(base, "Development", "Samples", "Python", "MvImport"))
    for c in candidates:
        if os.path.isdir(c):
            return c
    return None


_MVIMPORT = _find_mvimport()
if _MVIMPORT and _MVIMPORT not in sys.path:
    sys.path.insert(0, _MVIMPORT)

try:
    from MvCameraControl_class import *          # noqa: F401,F403
    from PixelType_header import *               # noqa: F401,F403
    HAS_HIK = True
    _IMPORT_ERR = None
except Exception as _e:                          # noqa: F821
    HAS_HIK = False
    _IMPORT_ERR = _e

if np is None or cv2 is None:
    HAS_HIK = False
    if _IMPORT_ERR is None:
        _IMPORT_ERR = ImportError("numpy/cv2 不可用")


# Bayer 像素格式 → opencv 颜色转换码（只处理 8bit 彩色/单色, 5MP 相机默认 Bayer）
_BAYER_CVT = {}
_PIXEL_FORMAT_NAMES = {}

if HAS_HIK:
    _BAYER_CVT = {
        PixelType_Gvsp_BayerRG8: cv2.COLOR_BayerRG2BGR,      # noqa: F405
        PixelType_Gvsp_BayerGR8: cv2.COLOR_BayerGR2BGR,      # noqa: F405
        PixelType_Gvsp_BayerGB8: cv2.COLOR_BayerGB2BGR,      # noqa: F405
        PixelType_Gvsp_BayerBG8: cv2.COLOR_BayerBG2BGR,      # noqa: F405
    }
    _PIXEL_FORMAT_NAMES = {
        PixelType_Gvsp_BayerRG8: "BayerRG8",                 # noqa: F405
        PixelType_Gvsp_BayerGR8: "BayerGR8",                 # noqa: F405
        PixelType_Gvsp_BayerGB8: "BayerGB8",                 # noqa: F405
        PixelType_Gvsp_BayerBG8: "BayerBG8",                 # noqa: F405
        PixelType_Gvsp_Mono8: "Mono8",                       # noqa: F405
        PixelType_Gvsp_RGB8_Packed: "RGB8",                  # noqa: F405
        PixelType_Gvsp_BGR8_Packed: "BGR8",                  # noqa: F405
    }


def pixel_format_name(pixel_type):
    """SDK 像素格式常量 → 人类可读名称；未知格式记十六进制，不猜。"""
    name = _PIXEL_FORMAT_NAMES.get(int(pixel_type))
    return name if name is not None else f"0x{int(pixel_type):08X}"


def _decode_chars(v):
    """MvImport 的 chXxx 字段（ctypes char 数组 / bytes / str）→ 去尾部 NUL 的字符串。"""
    if v is None:
        return ""
    if isinstance(v, str):
        return v.split("\x00")[0]
    try:
        raw = bytes(v)
    except TypeError:
        return ""
    return raw.split(b"\x00")[0].decode("ascii", errors="replace")


def _transport_of(info):
    """设备传输层名；SDK 未加载或类型未知时如实标注，不猜。"""
    t = getattr(info, "nTLayerType", None)
    if t is None:
        return "unknown"
    gige = globals().get("MV_GIGE_DEVICE")
    usb = globals().get("MV_USB_DEVICE")
    if gige is not None and t == gige:
        return "GigE"
    if usb is not None and t == usb:
        return "USB3V"
    return f"0x{int(t):x}"


def _sub_info_of(info, transport):
    """按传输层取 SpecialInfo 子结构；取不到返回 None。"""
    spec = getattr(info, "SpecialInfo", None)
    if spec is None:
        return None
    if transport == "GigE":
        return getattr(spec, "stGigEInfo", None)
    if transport == "USB3V":
        return getattr(spec, "stUsb3VInfo", None)
    return getattr(spec, "stGigEInfo", None) or getattr(spec, "stUsb3VInfo", None)


def _device_summary(info, index):
    """一台设备的可读摘要。序列号为空时保留空串——上层据此报错，不得编造。"""
    transport = _transport_of(info)
    sub = _sub_info_of(info, transport)
    ip = ""
    if sub is not None:
        ipn = getattr(sub, "nCurrentIp", 0)
        ipn = int(ipn) if ipn else 0
        if ipn:
            ip = f"{ipn >> 24 & 255}.{ipn >> 16 & 255}.{ipn >> 8 & 255}.{ipn & 255}"
    return {
        "index": index,
        "transport": transport,
        "model": _decode_chars(getattr(sub, "chModelName", None)) if sub is not None else "",
        "serial": _decode_chars(getattr(sub, "chSerialNumber", None)) if sub is not None else "",
        "user_name": _decode_chars(getattr(sub, "chUserDefinedName", None)) if sub is not None else "",
        "ip": ip,
    }


# ---------------------------------------------------------------------------
# 相机参数持久化（曝光/增益）——沿用原版实现
# ---------------------------------------------------------------------------
CAMERA_PARAMS_FILE = "scara_vision_cameras.json"

DEFAULT_CAMERA_PARAMS = {
    "exposure": None,
    "gain": None,
    "exposure_auto": True,
    "kind": "usb",          # "usb"=UVC摄像头, "gige"=网口海康
}

_KINDS = ("usb", "gige")

_EXP_AUTO_OFF = 0
_EXP_AUTO_CONTINUOUS = 2


def load_camera_params(path, key):
    """读某台相机的参数; 文件缺失/损坏/字段非法一律退回默认值, 不抛异常。

    相机打不开是硬故障, 参数读不出来只是回到默认 —— 后者绝不能把前者拖垮,
    所以这里所有异常都咽掉。
    """
    out = dict(DEFAULT_CAMERA_PARAMS)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        entry = data.get(key)
        if not isinstance(entry, dict):
            return out
        for k, default in DEFAULT_CAMERA_PARAMS.items():
            if k not in entry:
                continue
            v = entry[k]
            if k == "exposure_auto":
                if isinstance(v, bool):
                    out[k] = v
            elif k == "kind":
                if v in _KINDS:
                    out[k] = v
            elif v is None:
                out[k] = None
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = float(v)
        return out
    except Exception:
        return out


def save_camera_params(path, key, exposure=None, gain=None,
                       exposure_auto=True, kind=None):
    """原子写某台相机参数, 保留文件里其他相机的条目。"""
    data = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            old = json.load(f)
        if isinstance(old, dict):
            data = old
    except Exception:
        data = {}                              # 首次写入 / 文件损坏 → 重新开始
    entry = {
        "exposure": exposure,
        "gain": gain,
        "exposure_auto": bool(exposure_auto),
    }
    if kind in _KINDS:
        entry["kind"] = kind
    elif isinstance(data.get(key), dict) and data[key].get("kind") in _KINDS:
        entry["kind"] = data[key]["kind"]       # 未指定则保留盘上原值
    data[key] = entry
    d = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class HikCamera:
    """单台海康相机: 枚举→打开→取流→原始帧+预览帧→提供最新帧。

    多相机使用规则:
      - 角色绑定一律 open_by_serial(serial)，不要按枚举序号；
      - 打开后核对 open_info() 返回的序列号与预期一致，不一致必须报错。
    """

    def __init__(self, display_w=480, display_h=None, max_fps=15):
        self.display_w = int(display_w)
        self.display_h = int(display_h) if display_h else int(display_w * 3 // 4)
        self.max_fps = float(max_fps)
        self.cam = None
        self._raw_infos = []         # 最近一次枚举的原始设备信息（与 enum_devices 对齐）
        self._dev_idx = -1
        self._is_gige = False
        self._opened = False
        self._grabbing = False
        self._lock = threading.Lock()
        self._latest = None          # 最新显示尺寸 BGR ndarray
        self._latest_full = None     # 最新全分辨率 BGR ndarray（检测用）
        self._latest_raw = None      # 最新原始字节（Bayer/Mono，未转换；已是拷贝）
        self._latest_info = None     # 最新帧元数据（见 _grab_loop）
        self._frame_seq = 0
        self._frame_w = 0
        self._frame_h = 0
        self._pixel_type = 0
        self._thread = None
        self._payload = 0
        self.last_error = ""
        self.kind = "usb"            # 由调用方指定: "usb"=UVC, "gige"=网口海康
        self._serial = ""            # 打开后回填；open_info() 读取
        self._model = ""

    # ---------- 枚举 ----------
    def _raw_enum(self):
        """调用 SDK 枚举，返回原始设备信息对象列表。单测 mock 此方法。"""
        dev = MV_CC_DEVICE_INFO_LIST()                               # noqa: F405
        ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, dev)  # noqa: F405
        if ret != 0:
            raise RuntimeError(f"枚举失败 ret=0x{ret:x}")
        return [cast(dev.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents  # noqa: F405
                for i in range(dev.nDeviceNum)]

    def enum_devices(self):
        """枚举全部海康设备，返回摘要 dict 列表（含序列号）。

        序列号为空说明该设备没有读到序列号——上层不得把它当绑定键。
        """
        if not HAS_HIK:
            self.last_error = f"MVS SDK 不可用: {_IMPORT_ERR}"
            return []
        try:
            infos = self._raw_enum()
        except Exception as e:
            self.last_error = str(e)
            return []
        self._raw_infos = list(infos)
        return [_device_summary(info, i) for i, info in enumerate(infos)]

    def enum(self):
        """旧接口：返回 (idx, transport, model, ip) 元组列表，与原上位机兼容。"""
        return [(d["index"], d["transport"], d["model"], d["ip"])
                for d in self.enum_devices()]

    def available_serials(self):
        """当前在线设备的序列号列表（诊断用）。"""
        return [d["serial"] for d in self.enum_devices() if d["serial"]]

    # ---------- 打开 ----------
    def _open_info(self, summary):
        """打开 _raw_infos[summary['index']] 指向的设备。返回 bool。"""
        if not HAS_HIK:
            self.last_error = f"MVS SDK 不可用: {_IMPORT_ERR}"
            return False
        # 先快照枚举结果再 close()——close 会清空 _raw_infos，
        # 而 open_by_serial 的约定是"一次枚举内完成选中和打开"。
        infos = list(self._raw_infos)
        self.close()
        idx = summary["index"]
        if not (0 <= idx < len(infos)):
            self.last_error = f"设备索引 {idx} 超出本次枚举范围"
            return False
        info = infos[idx]
        self._dev_idx = idx
        self._is_gige = summary["transport"] == "GigE"

        cam = MvCamera()                                             # noqa: F405
        ret = cam.MV_CC_CreateHandle(info)
        if ret != 0:
            cam.MV_CC_DestroyHandle()
            self.last_error = f"CreateHandle 失败 ret=0x{ret:x}"
            return False
        ret = cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)           # noqa: F405
        if ret != 0:
            cam.MV_CC_DestroyHandle()
            self.last_error = f"OpenDevice 失败 ret=0x{ret:x} (MVS 客户端是否还开着?)"
            return False
        self.cam = cam
        self._opened = True

        # GigE 才需要协商包大小
        if self._is_gige:
            pk = cam.MV_CC_GetOptimalPacketSize()
            if int(pk) > 0:
                cam.MV_CC_SetIntValue("GevSCPSPacketSize", pk)

        # 触发模式关（自由连续出帧）
        cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)   # noqa: F405

        # 帧率上限（降总线占用）
        try:
            cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
            cam.MV_CC_SetFloatValue("AcquisitionFrameRate", self.max_fps)
        except Exception:
            pass

        # 记录 PayloadSize（取帧缓冲大小）
        st_payload = MVCC_INTVALUE_EX()                              # noqa: F405
        if cam.MV_CC_GetIntValueEx("PayloadSize", st_payload) == 0:
            self._payload = int(st_payload.nCurValue)

        self._serial = summary["serial"]
        self._model = summary["model"]
        self.last_error = ""
        return True

    def open_by_serial(self, serial):
        """按序列号打开相机（多相机的唯一正确方式）。

        只做一次枚举，从同一份枚举结果里选中目标设备再打开，避免两次枚举
        之间插拔导致序号漂移。失败时 last_error 列出实际在线序列号。
        """
        if not HAS_HIK:
            self.last_error = f"MVS SDK 不可用: {_IMPORT_ERR}"
            return False
        devs = self.enum_devices()
        if not devs:
            self.last_error = (self.last_error or
                               "未枚举到海康相机 (请确认已插好且 MVS 客户端已关闭)")
            return False
        target = str(serial).strip()
        if not target:
            self.last_error = "序列号为空，不能作为绑定键（空序列号设备须人工排查）"
            return False
        matches = [d for d in devs if d["serial"] and d["serial"] == target]
        if not matches:
            online = [d["serial"] or f"<空序列号@idx{d['index']}>" for d in devs]
            self.last_error = f"未找到序列号 {target}；当前在线: {online}"
            return False
        if len(matches) > 1:
            # 理论上序列号唯一；出现重复说明枚举结果异常，停下来人工检查。
            self.last_error = f"序列号 {target} 枚举到 {len(matches)} 次，结果异常"
            return False
        return self._open_info(matches[0])

    def open(self, idx=0):
        """按枚举序号打开（原行为：越界回退 idx=0）。

        仅限单相机旧流程；两台以上相机严禁用本方法分配角色。
        """
        if not HAS_HIK:
            self.last_error = f"MVS SDK 不可用: {_IMPORT_ERR}"
            return False
        devs = self.enum_devices()
        if not devs:
            self.last_error = (self.last_error or
                               "未枚举到海康相机 (请确认已插好且 MVS 客户端已关闭)")
            return False
        if not (0 <= idx < len(devs)):
            idx = 0
        return self._open_info(devs[idx])

    # ---------- 设备信息 ----------
    def open_info(self):
        """已打开设备的 (serial, model, transport)；未打开返回 None。"""
        if not self._opened:
            return None
        return {"serial": self._serial, "model": self._model,
                "transport": "GigE" if self._is_gige else "USB3V"}

    # ---------- 曝光 / 增益 ----------
    def _float_range(self, key):
        """读 float 节点的 (min, max, cur); 节点不存在返回 None。"""
        if not self._opened or self.cam is None:
            return None
        st = MVCC_FLOATVALUE()                                       # noqa: F405
        if self.cam.MV_CC_GetFloatValue(key, st) != 0:
            return None
        return (float(st.fMin), float(st.fMax), float(st.fCurValue))

    def get_float_value(self, key):
        """读 float 节点当前值（ExposureTime/Gain 等）；读不到返回 None。"""
        if not self._opened or self.cam is None:
            return None
        st = MVCC_FLOATVALUE()                                       # noqa: F405
        if self.cam.MV_CC_GetFloatValue(key, st) != 0:
            return None
        return float(st.fCurValue)

    def get_exposure_range(self):
        """曝光量程 (min, max, cur), 单位微秒; 读不到返回 None。

        量程必须运行时读 —— 5MP 机不同型号 ExposureTime 上限差很多,
        写死必然在某些机型上被 SDK 拒绝。
        """
        return self._float_range("ExposureTime")

    def get_gain_range(self):
        """增益量程 (min, max, cur), 单位 dB; 读不到返回 None。"""
        return self._float_range("Gain")

    def _set_auto_off(self, key):
        """把自动节点 (ExposureAuto/GainAuto) 切到 Off。节点不存在则忽略。"""
        if self.cam is None:
            return
        try:
            self.cam.MV_CC_SetEnumValue(key, _EXP_AUTO_OFF)
        except Exception:
            pass

    def _set_float_clamped(self, key, value, auto_key):
        """夹到量程内再下发。返回 (ok, msg)。

        先切自动模式 Off 再写值 —— 自动模式 (Continuous) 下写 ExposureTime
        不会报错, 但会被自动算法立刻覆盖, 现场表现是"拖了滑块没反应"。
        """
        if not self._opened or self.cam is None:
            return False, "相机未打开"
        rng = self._float_range(key)
        if rng is None:
            return False, f"节点 {key} 不可读 (该机型可能不支持)"
        lo, hi, _ = rng
        v = float(value)
        clamped = max(lo, min(hi, v))
        self._set_auto_off(auto_key)
        ret = self.cam.MV_CC_SetFloatValue(key, clamped)
        if ret != 0:
            return False, f"设置 {key} 失败 ret=0x{ret & 0xffffffff:x}"
        if clamped != v:
            return True, f"{v:g} 超出量程 [{lo:g}, {hi:g}], 已取 {clamped:g}"
        return True, ""

    def set_exposure(self, value):
        """设曝光 (微秒)。返回 (ok, msg)。"""
        return self._set_float_clamped("ExposureTime", value, "ExposureAuto")

    def set_gain(self, value):
        """设增益 (dB)。返回 (ok, msg)。"""
        return self._set_float_clamped("Gain", value, "GainAuto")

    def set_exposure_auto(self, on):
        """开/关自动曝光。返回 (ok, msg)。"""
        if not self._opened or self.cam is None:
            return False, "相机未打开"
        target = _EXP_AUTO_CONTINUOUS if on else _EXP_AUTO_OFF
        try:
            ret = self.cam.MV_CC_SetEnumValue("ExposureAuto", target)
        except Exception as e:
            return False, f"设置自动曝光失败: {e}"
        if ret != 0:
            return False, f"设置自动曝光失败 ret=0x{ret & 0xffffffff:x}"
        return True, ""

    # ---------- 取流 ----------
    def start(self):
        if not self._opened or self.cam is None:
            return False
        if self._grabbing:
            return True
        ret = self.cam.MV_CC_StartGrabbing()
        if ret != 0:
            self.last_error = f"StartGrabbing 失败 ret=0x{ret:x}"
            return False
        self._grabbing = True
        self._thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._grabbing = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.cam is not None and self._opened:
            try:
                self.cam.MV_CC_StopGrabbing()
            except Exception:
                pass
        with self._lock:
            self._latest = None
            self._latest_full = None
            self._latest_raw = None
            self._latest_info = None

    def close(self):
        self.stop()
        if self.cam is not None:
            try:
                if self._opened:
                    self.cam.MV_CC_CloseDevice()
            except Exception:
                pass
            try:
                self.cam.MV_CC_DestroyHandle()
            except Exception:
                pass
        self.cam = None
        self._opened = False
        self._raw_infos = []
        self._dev_idx = -1
        self._serial = ""
        self._model = ""

    # ---------- 取帧线程 ----------
    def _grab_loop(self):
        cam = self.cam
        payload = self._payload or (2592 * 1944)
        buf = (c_ubyte * payload)()
        frame_info = MV_FRAME_OUT_INFO_EX()                          # noqa: F405
        while self._grabbing and cam is not None:
            ret = cam.MV_CC_GetOneFrameTimeout(buf, payload, frame_info)
            if ret != 0:
                time.sleep(0.005)
                continue
            w, h = frame_info.nWidth, frame_info.nHeight
            if w <= 0 or h <= 0:
                continue
            # 主机接收时间在一切转换之前取——转换耗时不能算进接收延迟。
            host_receive_ns = time.time_ns()
            perf_counter_ns = time.perf_counter_ns()
            # buf 会被下一次取帧复用，原始字节必须立刻拷贝。
            raw = np.frombuffer(buf, dtype=np.uint8, count=frame_info.nFrameLen)
            raw_bytes = raw.tobytes()
            bgr = self._to_bgr(raw, w, h, frame_info.enPixelType)
            if bgr is None:
                continue
            # 等比缩放到显示尺寸（保持原始宽高比不拉伸; Tk 只吃小图）
            scale = min(self.display_w / w, self.display_h / h)
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            bgr_small = cv2.resize(bgr, (nw, nh),
                                   interpolation=cv2.INTER_AREA)
            with self._lock:
                self._frame_seq += 1             # 与缓存同一锁自增
                self._latest = bgr_small
                self._latest_full = bgr          # 全分辨率缓存（检测用）
                self._latest_raw = raw_bytes     # 原始字节（存档用）
                # info 与 raw/bgr 同一把锁写入：取走 info 就得到同一帧的全部
                # 数据，避免"元数据是第 N 帧、字节是第 N+1 帧"的竞态。
                self._latest_info = {
                    "frame_seq": self._frame_seq,
                    "host_receive_ns": host_receive_ns,
                    "perf_counter_ns": perf_counter_ns,
                    "width": int(w),
                    "height": int(h),
                    "pixel_type": int(frame_info.enPixelType),
                    "frame_len": int(frame_info.nFrameLen),
                    "device_frame_num": getattr(frame_info, "nFrameNum", None),
                    "raw": raw_bytes,
                    "bgr": bgr,
                }
                self._frame_w, self._frame_h = w, h
                self._pixel_type = frame_info.enPixelType

    def _to_bgr(self, raw, w, h, pixel_type):
        """把 MVS 裸帧转成 BGR ndarray (只处理 8bit 彩色/单色, 5MP 默认 Bayer)。"""
        try:
            if pixel_type == PixelType_Gvsp_Mono8:               # noqa: F405
                arr = raw[:w * h].reshape(h, w)
                return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            if pixel_type == PixelType_Gvsp_RGB8_Packed:         # noqa: F405
                arr = raw[:w * h * 3].reshape(h, w, 3)
                return arr[:, :, ::-1].copy()          # RGB → BGR
            if pixel_type == PixelType_Gvsp_BGR8_Packed:         # noqa: F405
                return raw[:w * h * 3].reshape(h, w, 3).copy()
            cvt = _BAYER_CVT.get(pixel_type)
            if cvt is None:
                raise ValueError("unsupported pixel type")
            arr = raw[:w * h].reshape(h, w)
            return cv2.cvtColor(arr, cvt)
        except Exception:
            # 未知/非常见格式: 兜底按 BayerRG8 (多数海康彩色相机默认排列)
            try:
                arr = raw[:w * h].reshape(h, w)
                return cv2.cvtColor(arr, cv2.COLOR_BayerRG2BGR)
            except Exception:
                return None

    # ---------- 供主线程取用 ----------
    def latest_frame(self):
        with self._lock:
            return None if self._latest is None else self._latest.copy()

    def latest_full_frame(self):
        """最新全分辨率 BGR 帧（检测/分析用），无帧返回 None。"""
        with self._lock:
            return None if self._latest_full is None else self._latest_full.copy()

    def latest_raw_frame(self):
        """最新原始帧字节（Bayer/Mono，未经转换），无帧返回 None。

        返回的 bytes 已是独立拷贝，可安全保存到磁盘。
        """
        with self._lock:
            return None if self._latest_info is None else self._latest_info["raw"]

    def latest_frame_info(self):
        """最新帧元数据 + 同帧数据（raw 原始字节、bgr 全分辨率），无帧返回 None。

        整个 dict 在同一把锁内取出，raw/bgr 与时间戳保证是同一帧。
        """
        with self._lock:
            return None if self._latest_info is None else dict(self._latest_info)

    def frame_seq(self):
        """已产出帧的单调序号 (0 = 尚无帧); 每写入一帧全分辨率缓存 +1。

        判新帧一律用本序号: `seq = cam.frame_seq()` 变了才是真的新曝光
        （latest_* 每次 .copy() 返回新对象，id() 判新恒真）。
        """
        with self._lock:
            return self._frame_seq

    @property
    def is_open(self):
        return self._opened

    @property
    def is_grabbing(self):
        return self._grabbing
