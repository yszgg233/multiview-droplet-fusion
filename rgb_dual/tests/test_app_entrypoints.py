# -*- coding: utf-8 -*-
"""test_app_entrypoints.py - 上位机与入口脚本隔离、CLI帮助与GUI构造测试。"""

import subprocess
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_host_app_import_has_no_mvs():
    script_path = ROOT / "scripts" / "host_app.py"
    assert script_path.exists(), "scripts/host_app.py 不存在"
    source = script_path.read_text(encoding="utf-8")
    assert "hik_camera" not in source and "MvImport" not in source


def test_all_cli_help_exits_zero():
    for name in ("probe_rgb.py", "record_rgb.py", "run_demo.py", "host_app.py"):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / name), "--help"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert result.returncode == 0, f"{name} --help failed: {result.stderr}"


def test_gui_can_be_constructed_without_camera():
    # 只在 Tkinter 不可用/无显示环境时跳过；其他异常（真实回归）应让测试失败
    try:
        import tkinter
        from mvf.gui import HostApp
    except ImportError as e:
        pytest.skip(f"tkinter 不可用: {e}")
    try:
        app = HostApp()
    except tkinter.TclError as e:
        pytest.skip(f"无法创建 Tk 窗口（无显示环境）: {e}")
    assert tuple(app.tabs) == ("采集", "回放", "标定检测", "融合", "帮助")
    assert tuple(app.preview_labels) == ("C1", "C2", "C3", "C4")
    assert app.acquisition is None
    app.close()


def test_gui_probe_devices_thread_safe_and_updates_ui(monkeypatch):
    # 只在 Tkinter 不可用/无显示环境时跳过；其他异常（真实回归）应让测试失败
    try:
        import tkinter
        from mvf.gui import HostApp
    except ImportError as e:
        pytest.skip(f"tkinter 不可用: {e}")
    try:
        app = HostApp()
    except tkinter.TclError as e:
        pytest.skip(f"无法创建 Tk 窗口（无显示环境）: {e}")

    # 模拟快速 probe_cameras 返回 0, 1 可用
    import mvf.gui as gui_mod
    monkeypatch.setattr(
        gui_mod,
        "probe_cameras",
        lambda indices, backend="auto": [
            {"index": 0, "ok": True, "backend": "dshow", "actual": {}, "error": None},
            {"index": 1, "ok": True, "backend": "dshow", "actual": {}, "error": None},
            {"index": 2, "ok": False, "backend": "dshow", "actual": {}, "error": "err"},
            {"index": 3, "ok": False, "backend": "dshow", "actual": {}, "error": "err"},
        ],
    )

    app._on_probe_devices()
    assert "[正在探测]" in app.probe_result_var.get()

    # 等待工作线程将回调投递至队列并消耗
    import time
    for _ in range(50):
        time.sleep(0.02)
        app._drain_ui_queue()
        if "[探测完成]" in app.probe_result_var.get():
            break

    assert "[探测完成]" in app.probe_result_var.get()
    assert "0" == app.c1_idx_entry.get()
    assert "1" == app.c2_idx_entry.get()
    assert str(app.probe_btn["state"]) == "normal"
    app.close()
