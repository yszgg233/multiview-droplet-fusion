# -*- coding: utf-8 -*-
"""create_shortcut.py — 为多视觉融合系统上位机创建桌面快捷方式。

包含：
1. 自动生成多分辨率图标 (assets/app_icon.ico)
2. 在用户桌面创建「多视觉融合系统.lnk」快捷方式
3. 关联 pythonw.exe 无黑框直接启动
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

from PIL import Image, ImageDraw
import win32com.client


def generate_icon(assets_dir: Path) -> Path:
    """生成科技感 EWOD 芯片与四相机融合专属图标。"""
    assets_dir.mkdir(parents=True, exist_ok=True)
    ico_path = assets_dir / "app_icon.ico"
    png_path = assets_dir / "app_icon.png"

    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # 1. 科技深蓝圆角矩形底板
    draw.rounded_rectangle(
        [8, 8, 248, 248],
        radius=48,
        fill=(15, 23, 42, 255),
        outline=(56, 189, 248, 220),
        width=4,
    )

    # 2. EWOD 芯片电极网格
    grid_color = (30, 58, 88, 200)
    for x in range(48, 220, 24):
        draw.line([(x, 48), (x, 208)], fill=grid_color, width=1)
    for y in range(48, 220, 24):
        draw.line([(48, y), (208, y)], fill=grid_color, width=1)

    # 芯片核心工作区
    draw.rectangle([72, 72, 184, 184], outline=(14, 165, 233, 160), width=2)

    # 3. 四视角环伺瞄准标线 (C1:NW, C2:NE, C3:SW, C4:SE)
    cam_color = (251, 146, 60, 255)  # 醒目琥珀橙
    bracket_w = 4
    # C1 NW
    draw.line([(32, 52), (32, 32), (52, 32)], fill=cam_color, width=bracket_w)
    draw.line([(48, 48), (76, 76)], fill=(251, 146, 60, 160), width=2)
    # C2 NE
    draw.line([(224, 52), (224, 32), (204, 32)], fill=cam_color, width=bracket_w)
    draw.line([(208, 48), (180, 76)], fill=(251, 146, 60, 160), width=2)
    # C3 SW
    draw.line([(32, 204), (32, 224), (52, 224)], fill=cam_color, width=bracket_w)
    draw.line([(48, 208), (76, 180)], fill=(251, 146, 60, 160), width=2)
    # C4 SE
    draw.line([(224, 204), (224, 224), (204, 224)], fill=cam_color, width=bracket_w)
    draw.line([(208, 208), (180, 180)], fill=(251, 146, 60, 160), width=2)

    # 4. 中央受控微液滴 (青蓝荧光与高光)
    draw.ellipse([88, 88, 168, 168], fill=(2, 132, 199, 100))
    draw.ellipse(
        [96, 96, 160, 160],
        fill=(56, 189, 248, 255),
        outline=(255, 255, 255, 220),
        width=3,
    )
    # 顶部弧形反射高光
    draw.ellipse([108, 104, 128, 120], fill=(255, 255, 255, 220))
    draw.ellipse([140, 136, 148, 144], fill=(255, 255, 255, 160))

    img.save(png_path)
    icon_sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]
    img.save(ico_path, format="ICO", sizes=icon_sizes)
    return ico_path


def create_shortcut() -> Path:
    root = Path(__file__).resolve().parents[1]
    assets_dir = root / "assets"
    ico_path = generate_icon(assets_dir)

    shell = win32com.client.Dispatch("WScript.Shell")
    desktop_str = shell.SpecialFolders("Desktop")
    desktop = Path(desktop_str)

    shortcut_name = "多视觉融合系统.lnk"
    shortcut_path = desktop / shortcut_name

    # 优先 pythonw.exe 实现无终端黑框纯净启动
    py_dir = Path(sys.executable).parent
    pythonw = py_dir / "pythonw.exe"
    target_exe = pythonw if pythonw.exists() else Path(sys.executable)

    script_path = root / "scripts" / "host_app.py"

    shortcut = shell.CreateShortcut(str(shortcut_path))
    shortcut.TargetPath = str(target_exe)
    shortcut.Arguments = f'"{str(script_path)}"'
    shortcut.WorkingDirectory = str(root)
    shortcut.IconLocation = f"{str(ico_path)},0"
    shortcut.Description = "EWOD 芯片多相机液滴观测与多视觉融合系统上位机"
    shortcut.Save()

    print(f"桌面快捷方式创建成功: {shortcut_path}")
    print(f"启动目标: {target_exe} {script_path}")
    print(f"工作目录: {root}")
    print(f"图标路径: {ico_path}")
    return shortcut_path


if __name__ == "__main__":
    create_shortcut()
