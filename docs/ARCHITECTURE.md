# System Architecture (`smart-site-safety`)

```mermaid
flowchart LR
    IN["图像 / 摄像头帧 / 批量文件夹"] --> DET["YOLO 安全帽检测 (head / helmet)"]
    IN --> POSE["YOLO Pose 17 关键点估计"]
    DET --> ENG["safety_engine.rules (纯 NumPy 几何/姿态风险判定 & 风险分级)"]
    POSE --> ENG
    ENG --> UI["Streamlit 交互监控台 (app.py · 预警管理 / CSV & Excel 导出)"]
    ENG --> CLI["Headless CLI (python -m safety_engine.cli · 数据集审计 / 基准压测)"]
```

## 工程升级亮点

- **核心规则与 UI 解耦**：将姿态倾角、倒地宽高比/垂向跨度判定、IoU 及多源风险聚合抽出为独立零 UI 依赖包 `safety_engine/`，`app.py` 直接复用，支持毫秒级无头单测与 CI 门禁。
- **数据集质量门禁**：`python -m safety_engine.cli audit-dataset` 自动校验 YOLO `train/valid/test` 坐标 `[0,1]` 边界与类别分布。
- **容器化与可复现基准**：新增 `Dockerfile`、`Makefile` 与 `docs/BENCHMARKS.md`。
