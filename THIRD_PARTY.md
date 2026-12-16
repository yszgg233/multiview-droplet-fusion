# 第三方组件与许可说明 / Third-Party Notices

本仓库**未内嵌（vendor）任何第三方代码**。以下为调研参考与可选依赖的许可说明。

## 1. DropAI / μDropAI（方法参考，未内嵌）

- 项目：<https://github.com/Eric1105/-DropAI>
- 许可：MIT
- 用途：数字微流控（DMF）液滴操控/检测方向的开源参考项目。开发过程中曾静态核查
  其代码包（输入约定、许可证等），**未复制、未修改、未分发其任何代码**。
  本仓库的检测/融合算法为独立实现。

## 2. Ultralytics YOLO11（可选检测基线，权重未分发）

- 项目：<https://github.com/ultralytics/ultralytics>
- 许可：**AGPL-3.0**（Ultralytics 框架本身）
- 说明：开发环境曾使用 YOLO11n 在自建（未公开）液滴数据集上训练并导出
  `yolo11n_lm_drop.onnx` 作为检测基线。**该 ONNX 权重不随本仓库分发**
  （数据集未公开，且分发训练权重受 AGPL-3.0 约束）。
  若你自行使用 Ultralytics 训练/导出模型，请遵守其 AGPL-3.0 条款或购买
  Ultralytics 商业许可。本仓库代码仅通过 `onnxruntime` 加载用户自备的
  ONNX 文件，不构成对 Ultralytics 代码的分发。

## 3. 运行时依赖

`requirements.txt` 中的 numpy / opencv-python / scipy / matplotlib /
onnxruntime / pytest 均为各自上游的独立开源许可（BSD / Apache-2.0 / MIT 等），
按需通过 pip 安装，不随本仓库分发。海康 MVS SDK（`MvImport`，仅主工作区
`src/mvf/hik_camera.py` 可选使用）为海康威视 proprietary SDK，不在本仓库中，
需用户自行从海康官网安装；未安装时代码自动降级（`HAS_HIK=False`）。

## 4. 数据

本仓库不包含任何实验数据、录像或标注。`data/`、`outputs/` 被 `.gitignore`
整目录排除；`models/` 下所有文件同样被忽略（`models/*`），仅保留说明占位
文件 `models/README.md` 入库（`!models/README.md` 反选）；`rgb_dual/models/`
由其自身的 `rgb_dual/.gitignore` 覆盖。仿真演示（`scripts/run_sim_demo.py`）
使用程序合成数据，不构成实验证据。