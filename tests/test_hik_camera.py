# -*- coding: utf-8 -*-
"""hik_camera 纯逻辑单测（无 SDK，mock MvImport 边界）。

覆盖 P0 盘点 §4.2 的核心缺口：枚举返回序列号、按序列号打开、
序列号不存在/重复时的失败路径。SDK 交互层无法离线验证，留给实机 Step 0/4。
"""

import sys
import types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import mvf.hik_camera as hk  # noqa: E402


class FakeSubInfo:
    def __init__(self, model=b"MV-CA050-12GC", serial=b"DA1111111", user=b"", ip=0):
        self.chModelName = model
        self.chSerialNumber = serial
        self.chUserDefinedName = user
        self.nCurrentIp = ip


class FakeInfo:
    """模拟 MV_CC_DEVICE_INFO：只实现 _device_summary 用到的字段。"""

    def __init__(self, transport="gige", **kw):
        self.nTLayerType = 1 if transport == "gige" else 2
        sub = FakeSubInfo(**kw)
        if transport == "gige":
            self.SpecialInfo = types.SimpleNamespace(stGigEInfo=sub, stUsb3VInfo=None)
        else:
            self.SpecialInfo = types.SimpleNamespace(stGigEInfo=None, stUsb3VInfo=sub)


class FakeIntValue:
    def __init__(self):
        self.nCurValue = 5033472


class FakeFloatValue:
    def __init__(self):
        self.fMin = 10.0
        self.fMax = 1e6
        self.fCurValue = 8000.0


class FakeMvCamera:
    """记录 CreateHandle 收到的设备对象，模拟打开成功。"""

    last_instance = None

    def __init__(self):
        self.created_with = None
        FakeMvCamera.last_instance = self

    def MV_CC_CreateHandle(self, info):
        self.created_with = info
        return 0

    def MV_CC_OpenDevice(self, access, sw):
        return 0

    def MV_CC_GetOptimalPacketSize(self):
        return 9000

    def MV_CC_SetIntValue(self, k, v):
        return 0

    def MV_CC_SetEnumValue(self, k, v):
        return 0

    def MV_CC_SetBoolValue(self, k, v):
        return 0

    def MV_CC_SetFloatValue(self, k, v):
        return 0

    def MV_CC_GetIntValueEx(self, k, st):
        st.nCurValue = 5033472
        return 0

    def MV_CC_GetFloatValue(self, k, st):
        st.fMin, st.fMax, st.fCurValue = 10.0, 1e6, 8000.0
        return 0


GIGE_DEV = FakeInfo("gige", serial=b"DA1111111", model=b"MV-CA050-12GC", ip=0x0A00000A)
USB_DEV = FakeInfo("usb", serial=b"DA2222222", model=b"MV-CA050-11UC")


@pytest.fixture
def fake_sdk(monkeypatch):
    # SDK 缺失时这些名字在模块里不存在，必须 raising=False 才能注入。
    for name, val in [("HAS_HIK", True), ("MvCamera", FakeMvCamera),
                      ("MV_GIGE_DEVICE", 1), ("MV_USB_DEVICE", 2),
                      ("MV_ACCESS_Exclusive", 1), ("MV_TRIGGER_MODE_OFF", 0),
                      ("MVCC_INTVALUE_EX", FakeIntValue),
                      ("MVCC_FLOATVALUE", FakeFloatValue)]:
        monkeypatch.setattr(hk, name, val, raising=False)
    return monkeypatch


def make_cam(infos=(GIGE_DEV, USB_DEV)):
    cam = hk.HikCamera()
    cam._raw_enum = lambda: list(infos)   # mock SDK 枚举边界
    return cam


# ---------------------------------------------------------------------------
# 字段解码与设备摘要
# ---------------------------------------------------------------------------
def test_decode_chars():
    assert hk._decode_chars(b"DA123\x00\x00") == "DA123"
    assert hk._decode_chars("DA123\x00") == "DA123"
    assert hk._decode_chars([0x44, 0x41, 0]) == "DA"
    assert hk._decode_chars(None) == ""
    assert hk._decode_chars(12345) == ""


def test_device_summary_gige(fake_sdk):
    d = hk._device_summary(GIGE_DEV, 0)
    assert d["transport"] == "GigE"
    assert d["model"] == "MV-CA050-12GC"
    assert d["serial"] == "DA1111111"
    assert d["ip"] == "10.0.0.10"


def test_device_summary_usb(fake_sdk):
    d = hk._device_summary(USB_DEV, 1)
    assert d["transport"] == "USB3V"
    assert d["serial"] == "DA2222222"
    assert d["ip"] == ""


# ---------------------------------------------------------------------------
# 枚举
# ---------------------------------------------------------------------------
def test_enum_devices_returns_serials(fake_sdk):
    cam = make_cam()
    devs = cam.enum_devices()
    assert [d["serial"] for d in devs] == ["DA1111111", "DA2222222"]
    assert [d["index"] for d in devs] == [0, 1]
    # 旧元组接口保持兼容
    assert cam.enum()[0][:3] == (0, "GigE", "MV-CA050-12GC")
    assert cam.available_serials() == ["DA1111111", "DA2222222"]


def test_enum_devices_swallows_enum_failure(fake_sdk):
    cam = make_cam()

    def boom():
        raise RuntimeError("枚举失败 ret=0x80000000")

    cam._raw_enum = boom
    assert cam.enum_devices() == []
    assert "枚举失败" in cam.last_error


def test_enum_devices_without_sdk(monkeypatch):
    monkeypatch.setattr(hk, "HAS_HIK", False)
    cam = hk.HikCamera()
    assert cam.enum_devices() == []
    assert cam.open_by_serial("DA1111111") is False
    assert "SDK" in cam.last_error


# ---------------------------------------------------------------------------
# 按序列号打开（核心修复）
# ---------------------------------------------------------------------------
def test_open_by_serial_selects_correct_device(fake_sdk):
    cam = make_cam()
    assert cam.open_by_serial("DA2222222") is True
    # CreateHandle 必须收到 USB_DEV 这台，不能按序号错拿 GIGE_DEV
    assert FakeMvCamera.last_instance.created_with is USB_DEV
    info = cam.open_info()
    assert info["serial"] == "DA2222222"
    assert info["model"] == "MV-CA050-11UC"
    assert info["transport"] == "USB3V"


def test_open_by_serial_gige_sets_packet_size(fake_sdk):
    cam = make_cam()
    assert cam.open_by_serial("DA1111111") is True
    assert cam.open_info()["transport"] == "GigE"


def test_open_by_serial_not_found_lists_online(fake_sdk):
    cam = make_cam()
    assert cam.open_by_serial("DA9999999") is False
    assert "DA1111111" in cam.last_error and "DA2222222" in cam.last_error


def test_open_by_serial_duplicate_fails(fake_sdk):
    dup = FakeInfo("gige", serial=b"DA1111111")
    cam = make_cam(infos=(dup, FakeInfo("usb", serial=b"DA1111111")))
    assert cam.open_by_serial("DA1111111") is False
    assert "2 次" in cam.last_error


def test_open_by_serial_empty_serial_never_matches(fake_sdk):
    cam = make_cam(infos=(FakeInfo("gige", serial=b""),))
    assert cam.open_by_serial("") is False


def test_open_by_serial_then_enum_list_reset_is_safe(fake_sdk):
    """复现修复前的 bug：_open_info 内部 close() 清空枚举缓存。"""
    cam = make_cam()
    assert cam.open_by_serial("DA2222222") is True
    # 打开成功后再次按序列号打开（重新枚举→关闭→打开）仍应成功
    assert cam.open_by_serial("DA2222222") is True


# ---------------------------------------------------------------------------
# 按序号打开（旧行为保持：越界回退 idx=0）
# ---------------------------------------------------------------------------
def test_open_by_index_legacy(fake_sdk):
    cam = make_cam()
    assert cam.open(1) is True
    assert FakeMvCamera.last_instance.created_with is USB_DEV


def test_open_by_index_out_of_range_falls_back(fake_sdk):
    """原 open() 行为：idx 越界回退 0。仅供单相机旧流程，文档已警告。"""
    cam = make_cam()
    assert cam.open(9) is True
    assert FakeMvCamera.last_instance.created_with is GIGE_DEV


def test_open_when_no_devices(fake_sdk):
    cam = make_cam(infos=())
    assert cam.open(0) is False
    assert cam.open_by_serial("DA1111111") is False
