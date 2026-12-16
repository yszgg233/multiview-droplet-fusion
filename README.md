# multiview-droplet-fusion — 多视角液滴融合跟踪系统（数字微流控 EWOD 芯片）

将多个 RGB 相机对芯片液滴的观测统一到芯片坐标系，在机械臂/移液枪遮挡部分视角时，
利用其余仍可见的视角继续观测并保持液滴身份（三态跟踪 + 协方差融合），并内置
"绝不虚构测量"的可审计不变量。

> ## ⚠️ 状态声明（请先读这一段）
>
> - **本项目是离线仿真原型**：所有演示与测试结果均基于程序合成的仿真数据。
>   **从未连接真实相机、从未进行实机采集、未经硬件验证**。
> - **检测模型权重不随本仓库分发**：开发中使用的 YOLO11n 液滴检测 ONNX 模型
>   基于未公开的自建数据集训练，且 Ultralytics YOLO11 受 AGPL-3.0 约束
>   （见 `THIRD_PARTY.md`）。仓库内所有检测相关测试在缺少模型时自动跳过（skip）。
> - 仓库中的指标数字（如仿真报告）只说明**管线自测可跑通**，
>   **不构成任何真实性能结论**。
> - 真实实验方案（采集、标定、对照、验收）见 `docs/实验与对照方案_v2.md` 等文档，
>   均为**待执行**状态。

---

## 1. 做什么 / 为什么

数字微流控（EWOD/DMF）芯片实验中，机械臂与移液枪在执行移液操作时会大面积遮挡
芯片视野。单一相机视角下液滴会周期性"消失"，导致跟踪断裂或身份丢失。
本系统的思路：

1. **统一坐标**：把各相机（顶视低倍 + 侧上方斜视辅助视角）的像素观测经单应标定
   映射到芯片 mm 坐标系；
2. **门控关联**：在芯片坐标系中对多路观测做带门控（gate）的数据关联，
   遮挡期间只用"仍可见"的视角维持关联；
3. **协方差融合**：对同一液滴的多视角观测做 B2/B4 协方差融合，得到更优的位置估计；
4. **三态跟踪**：每条轨迹逐拍标记为 `observed`（本拍有实测）/ `predicted`
   （本拍全遮挡、按运动模型外推）/ `unknown`（丢失），**预测拍绝不写成实测**；
5. **可审计不变量**：`metrics.state_truthfulness_violations` 检查输出轨迹中
   是否存在"无观测支撑却标记为 observed"的记录，作为硬性验收指标。

## 2. 架构

```text
相机(仿真/实机) ─→ FramePacket(原始帧+主机时间戳)      schema.py
                     │
   ┌─────────────────┼──────────────────────┐
   ▼                 ▼                      ▼
timecheck/        perception.py          replay.py
analyze_offsets   letterbox→ONNX→         会话加载/
(时间质量)        Observation(像素框/     逐拍同步回放
                  芯片坐标+质量)
                     │
                     ▼
              fusion.py  门控关联 + B2/B4 协方差融合
              (芯片坐标系, 三态 observed/predicted/unknown)
                     │
                     ▼
              metrics.py  遮挡接续/身份事件/状态真实性违规
              geometry.py 单应标定拟合与误差评估   chip.py 电极映射
                     │
                     ▼
   api.py(唯一集成入口) → gui.py/scripts(Tkinter 上位机)
   simulate.py 合成会话 → run_sim_demo.py 端到端演示
```

## 3. 三态语义（核心不变量）

| 状态 | 含义 | 数据约束 |
| :--- | :--- | :--- |
| `observed` | 本拍至少一个相机有实测观测 | 必须携带真实观测来源（相机 ID、标定 ID）；违反即被 `state_truthfulness_violations` 判为违规 |
| `predicted` | 本拍所有视角被遮挡，按运动模型外推 | 只能标记为预测，**不得**写成实测；协方差随外推时间增大 |
| `unknown` | 轨迹丢失/不可信 | 不提供坐标主张 |

回放界面同样遵守该约定：某拍缺帧时显示"缺帧"，绝不用旧帧冒充同拍。

## 4. 模块地图（主工作区）

```text
src/mvf/            13 个模块
├── schema.py        六类记录的数据接口 v0.1.0（FramePacket/Observation/
│                    TrackState/Annotation/Calibration/Camera/Session）+ 强校验
├── fusion.py        融合跟踪引擎：门控关联 + B2/B4 协方差融合 + 三态接续（路线 A 核心）
├── geometry.py      平面单应拟合、方向修正与标定误差评估（含独立留出验证）
├── metrics.py       遮挡接续核心指标（实测覆盖率、身份事件、最长中断、状态真实性违规）
├── simulate.py      合成会话生成器（含遮挡脚本），端到端自测数据源
├── perception.py    检测管线 letterbox→ONNX→反变换→Observation（需自备模型）
├── replay.py        会话加载、原始帧解码、双路同步回放
├── timecheck.py     双路采集时间质量分析
├── chip.py          EWOD 芯片电极映射（mm ↔ 电极行列）
├── hik_camera.py    海康工业相机封装（序列号绑定；无 MVS SDK 时自动降级，可单测）
├── api.py           高层 API：上位机与外部系统的唯一集成入口
├── gui.py           Tkinter 上位机（采集/回放/标定/融合等页面）
└── __init__.py

scripts/             CLI 工具
├── run_sim_demo.py      仿真端到端演示（合成会话→融合→指标→图表）
├── run_acceptance.py    "任意相机被挡"验收扫描（仿真判据）
├── fit_calibration.py   点对应→单应标定→CalibrationRecord
├── probe_devices.py     相机设备探测（海康枚举 + UVC 试开）
├── record_dual.py       多相机采集 CLI
├── run_detector.py      对已采集会话跑检测基线
├── replay_session.py    会话回放/导出
├── analyze_offsets.py   会话时间质量报告
├── coverage_table.py    条件覆盖表（区域×遮挡×可用视角）
└── host_app.py          上位机启动器（--smoke 冒烟）

tests/               8 个测试文件（133 项：129 通过 + 4 跳过@无模型环境）
configs/             camera_inventory.yaml（设备盘点草稿模板，序列号字段均为空）
docs/                需求约定、开发计划、数据接口、实验方案、上位机说明等（已脱敏）
rgb_dual/            独立轻量级 RGB 双/四目工作区（见其自身 README）
```

## 5. 快速开始

```bash
# Python 3.10–3.12
pip install -r requirements.txt

# 单元测试（无检测模型时模型相关用例自动 skip，其余全部执行）
python -m pytest tests -q
# 注：根目录 pytest 只覆盖主工作区测试（pytest.ini 已排除 rgb_dual）；
# rgb_dual 子工作区的测试需进入 rgb_dual/ 目录后运行 python -m pytest tests -q

# 仿真端到端演示（无需相机、无需模型）
python scripts/run_sim_demo.py
# 产物在 outputs/sim/<session_id>/ 与 outputs/figures/（已在 .gitignore 中）
```

可选：自备检测模型后运行 `scripts/run_detector.py` / 上位机检测页。仓库不
分发权重，`models/` 目录仅含说明占位 `models/README.md`（其余文件被
`.gitignore` 忽略）；将权重放到 `models/yolo11n_lm_drop.onnx`（目录已存在，
若被清理可 `mkdir models` 重建）即可。模型约定（输入 1×3×2048×2048、
单类 droplet、ultralytics 原始导出布局嗅探）见 `src/mvf/perception.py` 头部说明。

海康相机采集（可选）：安装海康 MVS SDK 后 `python scripts/probe_devices.py`
探测设备；未安装时相关功能自动降级为错误返回/跳过，不影响其余功能。

## 6. rgb_dual 子工作区

`rgb_dual/` 是一个**独立的轻量级** RGB 双/四目融合工作区：不含海康 SDK 依赖，
仅用 OpenCV 通用设备，支持 C1+C2 双目与 C1..C4 四目环绕布局、五页 Tkinter 上位机、
仿真演示与完整测试。使用方法：

```bash
cd rgb_dual
pip install -r requirements.txt
python -m pytest tests -q                                  # 151 通过 + 3~4 跳过（无模型 / 无 Tk 环境时自动跳过）
python scripts/run_demo.py --out outputs/sim --seed 7 --cameras 4
python scripts/host_app.py                                 # GUI（--smoke 冒烟）
```

详见 `rgb_dual/README.md`（Windows 下也可双击 `rgb_dual/启动上位机.bat`）。
两个工作区的 `mvf` 包同源但已分叉——哪些模块保持一致、哪些已独立演进、修改时如何
手动镜像，见 `rgb_dual/README.md` 的"双 mvf 包的代码边界"一节。

## 7. 局限与路线

**当前局限（诚实清单）**：
- 全部验证均在仿真/合成数据上完成；未连接真实相机，未做实机标定与验收；
- 检测基线模型未分发，真实影像上的检测精度未知；
- 融合为 v0 实现：平面单应假设（不含高度/折射）、软件时间戳（非硬件同步）、
  匀速外推模型；
- 时间同步、遮挡脚本、身份切换判据均需在实机数据上重新校准。

**路线**（详见 `docs/开发计划.md` v2.0 与 `docs/实验与对照方案_v2.md`）：
实机 Step 0–2（设备探测/首轮采集）→ 标定与感知基线 → 遮挡接续验收 →
条件进入学习型对照（EarlyBird/μDropAI 等，另建环境）。

## 8. 第三方与致谢

- [DropAI](https://github.com/Eric1105/-DropAI)（MIT）：方法参考，未内嵌其代码；
- Ultralytics YOLO11（AGPL-3.0）：可选检测基线的训练/导出框架，权重不分发；
- 本仓库未 vendor 任何第三方代码。详见 `THIRD_PARTY.md`。

## 9. 来源（Provenance）

本仓库整理自作者 2026 年 10–11 月的私人研究工作区（数字微流控多相机液滴观测
课题），开源前做了脱敏处理：移除个人标识、内部机器路径/主机名/局域网信息、
会话记录与设备序列号字段，重写文档与配置模板；检测模型权重、实验数据、
第三方下载包均未包含。文档（`docs/`）保留当时的方案与进度记录原貌，
其中指向未分发内部资料的链接已改为文字说明。

## 10. 许可

[Apache License 2.0](LICENSE)，Copyright (c) 2026 yszgg233。

---

## English Overview

**multiview-droplet-fusion** is an offline simulation prototype for multi-camera
droplet tracking on digital microfluidics (EWOD) chips. A robot arm or pipette
periodically occludes the chip; the system unifies observations from multiple RGB
cameras into the chip coordinate frame, keeps droplet identity under occlusion via
gated association + B2/B4 covariance fusion, and maintains a three-state track
(`observed` / `predicted` / `unknown`) with an auditable invariant that predictions
are never reported as measurements.

**Honest status**: prototype only — validated exclusively on synthetic simulation
data, **never connected to real cameras and never hardware-validated**. The YOLO11n
detection weights are **not distributed** (unpublished training dataset; Ultralytics
AGPL-3.0 applies to any user-trained export — see `THIRD_PARTY.md`); model-dependent
tests skip cleanly without them.

**Quickstart** (Python 3.10–3.12):

```bash
pip install -r requirements.txt
python -m pytest tests -q          # 129 passed, 4 skipped (no model)
python scripts/run_sim_demo.py     # synthetic end-to-end demo
```

Layout: `src/mvf/` (13 modules: schema, fusion, geometry, metrics, simulate,
perception, replay, timecheck, chip, hik_camera, api, gui), `scripts/` (CLI tools),
`tests/` (133 tests), `docs/` (sanitized design/plan docs, Chinese), and `rgb_dual/`
— an independent lighter-weight RGB dual/quad-camera workspace (see
`rgb_dual/README.md`). Licensed under Apache-2.0.