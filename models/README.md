# models/ — 检测模型权重放置目录（占位）

本目录是**模型权重放置点**，权重文件不随仓库分发（见根目录 `THIRD_PARTY.md`）。

- 将自备的 YOLO 检测权重放在这里，约定文件名：`yolo11n_lm_drop.onnx`
  （即 `models/yolo11n_lm_drop.onnx`）。
- `.gitignore` 规则：`models/*` 全部忽略，仅保留本说明文件（`!models/README.md`），
  `manifest.md` 等生成/导出产物同样不入库；`rgb_dual/models/` 由其自身的
  `rgb_dual/.gitignore`（`models/*`）覆盖。
- 模型输入约定（1×3×2048×2048、单类 droplet、ultralytics 原始导出布局嗅探）
  见 `src/mvf/perception.py` 头部说明。
- 放置权重后可运行 `scripts/run_detector.py` 或上位机"检测"页；
  未放置时相关用例自动 skip，不影响其余功能。

rgb_dual 子工作区同理：权重放 `rgb_dual/models/yolo11n_lm_drop.onnx`
（该目录下所有文件被 `rgb_dual/.gitignore` 忽略）。