#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""probe_devices.py —— 采集机设备盘点（只读，不取流、不改参数）。

用途：补全 P0.1/P0.2 缺失的现场信息——各路相机的完整型号、序列号、接口、
图像尺寸与是否同时在线。脚本只做两件事：

1. 枚举海康 MVS 设备（型号 + 序列号 + 用户自定义名 + GigE IP）；
   **不打开设备**，所以不会与上位机/MVS 客户端争独占锁，可在采集前安全运行。
2. 用 OpenCV 逐个试开 UVC 摄像头索引，读取一帧后立即释放；
   记录分辨率、FPS、FourCC。找不到设备不算错误。

输出：默认打印到终端；`--out path.json` 另存 JSON，便于回填
`configs/camera_inventory.yaml`。**不会写入任何设备设置。**

用法（在装有 MVS SDK 的采集机上）：
    python scripts/probe_devices.py
    python scripts/probe_devices.py --out configs/device_probe_20261030.json
    python scripts/probe_devices.py --no-uvc --uvc-max 0

注意：
- 海康设备枚举依赖 MVS 的 Python 绑定目录（MvImport），路径发现逻辑与
  `src/mvf/hik_camera.py` 相同；找不到时打印原因，不报错退出。
- 如果 MVS 客户端正在运行，枚举仍可用，但**打开**设备会失败；本脚本不打开。
- UVC 试开会短暂占用摄像头；若上位机正在预览，对应索引可能打不开，属预期。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import socket
import sys
from pathlib import Path


def _find_mvimport() -> str | None:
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


def _cstr(arr) -> str:
    """ctypes c_ubyte 数组 → 去 NUL 的字符串。"""
    try:
        raw = bytes(arr)
    except Exception:
        return ""
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")


def enum_hik():
    """返回 (devices, error)。devices 为空且 error 为空表示 SDK 可用但无设备。"""
    mvimport = _find_mvimport()
    if not mvimport:
        return [], ("未找到 MVS 的 MvImport 目录（MVS SDK 未安装或自定义路径）。"
                    "可设置环境变量 MVCAM_COMMON_RUNENV 指向 MVS 安装目录。")
    if mvimport not in sys.path:
        sys.path.insert(0, mvimport)
    try:
        from MvCameraControl_class import (  # noqa: F401
            MvCamera, MV_CC_DEVICE_INFO, MV_CC_DEVICE_INFO_LIST,
            MV_GIGE_DEVICE, MV_USB_DEVICE,
        )
        from ctypes import POINTER, cast
    except Exception as e:  # noqa: BLE001
        return [], f"导入 MvImport 失败: {type(e).__name__}: {e}"

    dev_list = MV_CC_DEVICE_INFO_LIST()
    ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, dev_list)
    if ret != 0:
        return [], f"MV_CC_EnumDevices 失败 ret=0x{ret & 0xFFFFFFFF:x}"

    out = []
    for i in range(dev_list.nDeviceNum):
        info = cast(dev_list.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
        is_gige = info.nTLayerType == MV_GIGE_DEVICE
        ch = info.SpecialInfo.stGigEInfo if is_gige else info.SpecialInfo.stUsb3VInfo
        model = _cstr(getattr(ch, "chModelName", []))
        serial = _cstr(getattr(ch, "chSerialNumber", []))
        user = _cstr(getattr(ch, "chUserDefinedName", []))
        ip = ""
        if is_gige:
            n = int(getattr(ch, "nCurrentIp", 0) or 0)
            ip = f"{n >> 24 & 255}.{n >> 16 & 255}.{n >> 8 & 255}.{n & 255}"
        out.append({
            "enum_index": i,
            "transport": "GigE" if is_gige else "USB3V",
            "model": model,
            "serial": serial,
            "user_defined_name": user,
            "ip": ip,
        })
    return out, None


def probe_uvc(max_index: int):
    """逐个试开 UVC 索引，返回 (devices, error)。无 OpenCV 时返回错误。"""
    try:
        import cv2
    except Exception as e:  # noqa: BLE001
        return [], f"未安装 OpenCV（cv2）: {type(e).__name__}: {e}"

    out = []
    for idx in range(max_index + 1):
        cap = None
        try:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                continue
            ok, frame = cap.read()
            h, w = (frame.shape[:2] if ok and frame is not None else (None, None))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
            fourcc = "".join(chr((fourcc_int >> (8 * k)) & 0xFF) for k in range(4)).strip("\x00 ")
            out.append({
                "opencv_index": idx,
                "read_ok": bool(ok),
                "width": int(w) if w else None,
                "height": int(h) if h else None,
                "fps_reported": round(fps, 2),
                "fourcc": fourcc,
            })
        except Exception as e:  # noqa: BLE001
            out.append({"opencv_index": idx, "error": f"{type(e).__name__}: {e}"})
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    return out, None


def main(argv=None) -> int:
    # Windows 终端/重定向到文件时，统一按 UTF-8 输出，避免中文乱码。
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser(description="只读设备盘点：海康 MVS + UVC")
    ap.add_argument("--out", default="", help="把结果另存为 JSON 文件")
    ap.add_argument("--uvc-max", type=int, default=4, help="UVC 最大探测索引（默认 4）")
    ap.add_argument("--no-uvc", action="store_true", help="跳过 UVC 探测")
    args = ap.parse_args(argv)

    now = _dt.datetime.now().astimezone()
    result = {
        "probe_time": now.isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "mvs_mvimport_dir": _find_mvimport(),
        "hik_devices": [],
        "hik_error": None,
        "uvc_devices": [],
        "uvc_error": None,
        "notes": [
            "只读盘点：海康设备仅枚举未打开；UVC 仅试开一帧后释放。",
            "型号/序列号来自设备枚举信息，仍需与机身标签核对。",
            "未验证多台海康同时取流能力；该验证需在 P2.1 单独进行。",
        ],
    }

    hik, hik_err = enum_hik()
    result["hik_devices"], result["hik_error"] = hik, hik_err
    print("== 海康 MVS ==")
    if hik_err:
        print(f"  [不可用] {hik_err}")
    elif not hik:
        print("  [无设备] SDK 可用，但未枚举到海康相机")
    else:
        for d in hik:
            print(f"  #{d['enum_index']} {d['transport']} {d['model']} "
                  f"SN={d['serial'] or '(空)'} 用户={d['user_defined_name'] or '-'} "
                  f"IP={d['ip'] or '-'}")

    if not args.no_uvc:
        uvc, uvc_err = probe_uvc(max(0, args.uvc_max))
        result["uvc_devices"], result["uvc_error"] = uvc, uvc_err
        print("== UVC (OpenCV) ==")
        if uvc_err:
            print(f"  [不可用] {uvc_err}")
        elif not uvc:
            print(f"  [无设备] 索引 0..{args.uvc_max} 均无法打开")
        else:
            for d in uvc:
                if "error" in d:
                    print(f"  索引 {d['opencv_index']}: {d['error']}")
                else:
                    print(f"  索引 {d['opencv_index']}: {d['width']}x{d['height']} "
                          f"@{d['fps_reported']} fps fourcc={d['fourcc'] or '-'} "
                          f"read_ok={d['read_ok']}")

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                     encoding="utf-8")
        print(f"\n已保存: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
