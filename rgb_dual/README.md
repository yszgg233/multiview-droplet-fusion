# RGB 多视觉融合系统 (rgb_dual / Quad-RGB)

> **状态声明（诚实边界）**：本工作区是**离线仿真原型**，从未连接真实相机、未经硬件验证。
> `run_demo.py` 等演示产物均为仿真合成数据（标注 `sim-only`），不构成任何性能结论。
> YOLO 液滴检测权重（ONNX）**不随本仓库分发**，需用户自备并放入 `models/`；
> Ultralytics YOLO11 导出受 AGPL-3.0 约束（见仓库根 `THIRD_PARTY.md`）。

本工作区 `rgb_dual/` 是针对 EWOD 芯片微流控液滴观测的独立轻量级视觉融合系统，支持 **双目 (C1+C2)** 与 **四目 (C1+C2+C3+C4) 空间环绕抗遮挡融合**。系统涵盖设备探测、多路同步采集、逐拍回放、去畸变几何标定、YOLO 液滴检测基线、显式锚点几何融合以及五页 Tkinter 上位机。

---

## 1. 架构定位与四目抗遮挡拓扑

### 空间几何冗余拓扑 (四视角环绕)
针对机械臂/移液枪在芯片作业时易产生大面积动态盲区的问题，四目系统采用四角侧上方 45° 交叉对视：
- **C1 (西北斜视，固定)**：覆盖芯片西北侧与开放区
- **C2 (东北斜视，固定)**：覆盖芯片东北侧
- **C3 (西南斜视，固定)**：覆盖芯片西南侧
- **C4 (东南斜视，固定或随动)**：覆盖芯片东南侧（可挂载于机械臂末端随动）

设计目标：当机械臂与枪头伸入遮挡部分视角时，由其余仍可见的视角继续观测并保持液滴身份（三态：实测/预测/未知）。**该拓扑的抗遮挡效果目前仅在仿真中演示，未经实机验证，不承诺"无盲区、不掉线"。**

### 架构定位与隔离
- **独立子工作区**：与仓库主工作区（`src/mvf/`，含海康 MVS SDK 封装 `hik_camera`）完全隔离，仅依赖通用 OpenCV RGB 设备与纯 Python 核心算法，不引入 `MvImport`。
- **数据目录约定**：实机采集数据应位于 `data/raw/`（本仓库不分发，已被 `.gitignore` 排除），测试与演示脚本产物隔离于 `outputs/sim/` 或临时目录，严禁污染原始数据。

### 双 mvf 包的代码边界（`src/mvf/` vs `rgb_dual/src/mvf/`）

两个工作区各有一个 `mvf` 包，同源但已分叉。同名模块现状（以内容对比为准，2026-12）：

| 类别 | 模块 | 维护约定 |
| :--- | :--- | :--- |
| 内容一致 | `chip.py`、`geometry.py`、`schema.py`、`timecheck.py` | 与主工作区保持同步：任一侧修改后手动同步到另一侧 |
| 已分叉 | `__init__.py`、`api.py`、`fusion.py`、`gui.py`、`metrics.py`、`perception.py`、`replay.py`、`simulate.py` | 各自独立演进；修复通用缺陷时需**手动镜像**到另一侧 |
| 仅主工作区 | `hik_camera.py`（海康 MVS SDK 封装） | 本工作区不存在，也严禁引入 |
| 仅本工作区 | `rgb_camera.py`、`session_tools.py` | — |

> 注：两侧文件历史换行不一致（CRLF/LF 混合），仓库根 `.gitattributes` 已统一为 LF；
> 对比同名模块内容时请先归一化换行（如 `diff <(tr -d '\r' < a) <(tr -d '\r' < b)`）。

### 环境依赖
- Python 3.10+
- 核心依赖：`opencv-python`, `numpy`, `onnxruntime`, `matplotlib`, `pillow`, `pytest`
- GUI 组件：Python 内置 `tkinter`（配合 `ttk` 与 `Pillow.ImageTk`）

---

## 2. 快速开始 (CLI 指南)

所有脚本均从 `rgb_dual/` 根目录执行，内部自动将 `src/` 加入搜索路径。

### 1) 相机设备探测 (默认 4 路)
探测本机可用 OpenCV 视频设备索引及实际参数：
```bash
python scripts/probe_rgb.py --indices 0 1 2 3 --backend auto
```
可选参数：`--out configs/probed_devices.json`。

### 2) 多路采集录制
基于配置文件执行四目或双目采集会话：
```bash
# 四目采集
python scripts/record_rgb.py --config configs/rgb_cameras_4cam.json --seconds 5.0

# 双目采集
python scripts/record_rgb.py --config configs/rgb_cameras.example.json --seconds 5.0
```
- 输出目录：默认为 `data/raw/<session_id>/`。
- 会话产物包含：`session.json`（设备与位姿元数据）、`index.jsonl`（FramePacket 时间流）及各相机的原始图像 PNG。

### 3) 四目端到端仿真演示 (Sim Demo)
运行全链路仿真自测演示，生成四视角交叉遮挡互补、标定、观测、融合轨迹、2D 地图与报告：
```bash
# 默认 4 相机模式
python scripts/run_demo.py --out outputs/sim --seed 7 --cameras 4

# 传统 2 相机模式
python scripts/run_demo.py --out outputs/sim --seed 7 --cameras 2
```
*注：此演示产物为仿真合成数据，明确标注 `sim-only`，不包含真实性能主张。*

### 4) 上位机冒烟测试
验证 GUI 模块创建、四路预览 Label 初始化与安全退出：
```bash
python scripts/host_app.py --smoke
```

---

## 3. 上位机应用 (HostApp)

启动五页图形上位机（已升级为 2×2 四路实时预览与回放）：
```bash
python scripts/host_app.py
```

### 五页功能详解

| 页面 | 主要功能 | 关键设计与安全机制 |
| :--- | :--- | :--- |
| **1. 采集** | 设备探测、参数设置 (分辨率/FPS/编解码)、双路实时预览、C2 末端位姿录入、会话录制 | **单所有者独占**：开始采集前自动关闭预览，避免同一相机被多处占用；C2 pose 严格默认为空，禁止编造默认位姿。 |
| **2. 回放** | 会话加载、基于 `time_alignment_rows` 逐拍对齐浏览、双路缩略图对比 | **诚实时间呈现**：若某一拍对应相机无帧，界面如实显示“缺帧 (无对应帧)”，绝不用旧帧冒充同拍。 |
| **3. 标定检测** | 去畸变点集单应拟合 (`fit_calibration`)、独立留出验证、YOLOv11 ONNX 液滴检测 (`run_detection`) | 仅允许 `image_undistorted` 点集；显示模型 SHA256 哈希；带标定时转换为全局芯片坐标 `chip_xy_mm`。 |
| **4. 融合** | 显式锚点相机 (`C1`/`C2`) 与模式 (`b4_fusion`/`b2_best`) 选择、逐拍滑块、芯片 2D Canvas 轨迹与状态展示 | 区分 `observed`（实心蓝/实线）、`predicted`（空心橙/虚线）、`unknown`（灰色/无坐标）三态，真实反映遮挡与接续。 |
| **5. 帮助** | 系统设计原则与现场安全边界说明 | 包含设备索引、时间戳机制、C2 移动位姿约束、仿真边界等核心现场要求。 |

---

## 4. 现场规范与关键安全边界

1. **设备索引非硬件序列号**：
   - OpenCV 的相机索引（`0, 1`）依赖操作系统的 USB 枚举顺序，插拔顺序或系统重启可能导致索引反转。
   - 每次实验前，**必须先进行设备探测并开启预览确认画面**，核对 C1（环境）与 C2（末端）未装反。
2. **主机时间戳非硬件触发同步**：
   - 图像时间戳为操作系统接收时刻的主机纳秒时间戳（`host_receive_ns`）。
   - 两路画面存在微小时间抖动，配对回放依赖容差窗口（`tol_ms`）；缺帧必须呈现为 None。
3. **C2 移动相机位姿强约束**：
   - C2 安装在机械臂末端，标定矩阵与检测观测强绑定采集时刻位姿。
   - 移动或改变位姿后必须重新标定；若会话记录中缺少 pose，标定与融合将直接拒绝执行，严禁编造默认位姿。
4. **仿真自测非真实实验性能**：
   - `run_demo.py` 生成的数据用于算法闭环与鲁棒性自测；真实微流控实验性能需以实物标定和现场人工独立标注（AnnotationRecord）为准。
5. **依赖隔离与代码纯洁性**：
   - `rgb_dual` 严禁引入海康 MVS SDK (`hik_camera` 或 `MvImport`)。

---

## 5. 检测模型（需用户自备）

- 检测基线期望的模型路径为 `rgb_dual/models/yolo11n_lm_drop.onnx`（Ultralytics YOLO11n 单类液滴导出）。
- **该权重不随本仓库分发**：模型基于未公开的实验数据集训练，且 Ultralytics YOLO11 为 AGPL-3.0 许可，用户自行训练/导出需遵守其条款（详见仓库根 `THIRD_PARTY.md`）。
- 未放置模型时：单元测试中的模型相关用例会自动跳过（skip）；几何、融合、回放、指标等纯逻辑测试不受影响。
- 也可通过 `run_detection(..., model_path=...)` 指定任意符合输入输出约定的 ONNX 模型。

## 6. 快速自测

```bash
cd rgb_dual
pip install -r requirements.txt
python -m pytest tests -q        # 无模型时相关用例自动 skip（rgb_dual 测试须在 rgb_dual/ 内运行，仓库根 pytest 只跑主工作区测试）
python scripts/run_demo.py --out outputs/sim --seed 7 --cameras 4   # 仿真演示
```
