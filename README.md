# hand3d — 单目 RGB 手部 3D 姿态估计

测控背景 × 具身智能感知：从相机标定到实时 3D 手部姿态的完整视觉 pipeline，目标岗位：视觉算法 / 机器人感知（奥比中光、优必选、大疆、乐动）。

## Pipeline

```
RGB 相机 ──> 相机标定(张正友) ──> MediaPipe 21 关键点 ──> solvePnP 3D 解算(SQPNP)
                                   (2D 检测)                (相机坐标系, mm 真实尺度)
                                        │
                                        v
            One Euro / 卡尔曼时序滤波 ──> 手势交互应用 / TensorRT 部署
```

## 已验证结果（合成数据自检，2026-09-21 实测）

| 模块 | 指标 | 验收线 | 实测 | 结果 |
|---|---|---|---|---|
| 相机标定 | 重投影误差 RMS | < 0.5 px | **0.208 px** | ✅ |
| 相机标定 | fx 恢复误差 (真值1400) | < 2 px | **0.070 px** | ✅ |
| 相机标定 | fy 恢复误差 | < 2 px | **0.161 px** | ✅ |
| solvePnP | 位置误差均值 (噪声1px) | < 5 mm | **0.51 mm** | ✅ |
| solvePnP | 旋转误差均值 | < 2° | **0.32°** | ✅ |
| 时序滤波 | 静止抖动抑制 (σ=3px) | > 60% | **61% (One Euro)** | ✅ |
| 时序滤波 | 阶跃收敛延迟 | < 0.5 s | **0.27 s (8帧)** | ✅ |
| 手势分类 | 合成姿态识别 (7 类) | 7/7 | **7/7** (five/fist/point/two/three/four/ok) | ✅ |
| 手势分类 | 卷曲度双峰分离度 | > 1.5 | **伸≈2.2 vs 弯≈0.4** | ✅ |
| 捏合检测 | 滞回区间抖动 | 0 翻转 | **36/38/50mm 边界 0 抖动** | ✅ |
| 延迟基准 | 后处理整链路 P95 | < 1 ms | **0.231 ms**（占 60FPS 预算 1.4%） | ✅ |
| 延迟基准 | solvePnP (SQPNP+RANSAC) | - | **0.115 ms** | ✅ |

卡尔曼 Q 参数权衡扫描（抖动抑制 vs 响应延迟）：

| Q | 抖动 std | 抑制率 | 阶跃收敛 |
|---|---|---|---|
| 10 | 1.13 px | ↓63% | 49 帧 (1.63s) |
| 100 | 1.51 px | ↓50% | 22 帧 (0.73s) |
| 300 | 1.68 px | ↓45% | 57 帧 (1.90s) |

工程结论：单点跟踪场景 One Euro Filter 全面占优（61% 抑制 + 0.27s 收敛），卡尔曼保留用于后续 RGB-D 多传感器融合扩展。

## 目录结构

```
hand3d/
├── hand3d/
│   ├── calibration.py   # 张正友标定（真实图像 + 合成数据自检）
│   ├── hand_model.py    # 21 关键点 3D 模板 (mm)
│   ├── keypoint.py      # MediaPipe Hands 封装
│   ├── pose3d.py        # solvePnP (SQPNP/RANSAC) 位姿解算
│   ├── filtering.py     # One Euro + 恒速卡尔曼
│   ├── gestures.py      # 手势分类 + 滞回捏合 + 时序防抖
│   └── inference.py     # 推理后端抽象（MediaPipe / ONNX Runtime 双实现）
├── scripts/
│   ├── test_calibration.py   # 验证1: 标定（无需摄像头）
│   ├── test_pnp.py           # 验证2: 3D解算（无需摄像头）
│   ├── test_filter.py        # 验证3: 滤波（无需摄像头）
│   ├── test_gestures.py      # 验证4: 手势分类（无需摄像头）
│   ├── benchmark.py          # 验证5: 延迟基准（无需摄像头）
│   ├── capture_calibrate.py  # 真实标定采集（需摄像头+棋盘格）
│   ├── demo_live.py          # 实时Demo（需摄像头）
│   └── demo_mouse.py         # 虚拟鼠标应用（需摄像头）
└── requirements.txt
```

## 快速开始

```bash
pip install numpy opencv-python

# 无摄像头验证几何链路（本机已全部通过）
python scripts/test_calibration.py
python scripts/test_pnp.py
python scripts/test_filter.py

# 真实标定（需打印 9x6 棋盘格 + 摄像头，采 20 个视角）
python scripts/capture_calibrate.py

# 实时 Demo（需 Python 3.10-3.12: pip install mediapipe）
python scripts/demo_live.py --calib data/calibration.json

# 虚拟鼠标（预览模式; --control 真实控制需 pyautogui）
python scripts/demo_mouse.py --calib data/calibration.json
```

## 虚拟鼠标交互设计

- **光标映射**：食指尖相对手腕的 3D 位移（交互盒 -80~80 × -30~130 mm）线性映射屏幕 —— 手整体平移不带动光标，且位移来自滤波后的 3D 坐标。
- **捏合点击**：拇指尖-食指尖距离，滞回阈值进入 35mm / 退出 55mm，连续 3 帧投票锁定。
- **捏合冻结**：按下期间光标冻结，消除 click-hold 抖动误触（拖拽场景的关键细节）。
- **事件触发**：仅在捏合上升沿触发一次 click，不重复。

## 核心技术要点（面试向）

1. **标定**：K 矩阵 5 自由度，平面棋盘每视角 2 约束 → 至少 3 视角（工程 15-30）；亚像素角点细化决定 RMS 能否 < 0.5px；畸变模型 k1/k2/p1/p2/k3。
2. **PnP**：21 点近共面（z 范围 ~20mm）→ 迭代法有二义性，选 SQPNP；生产用 solvePnPRansac 抗误检；t 的 z 分量即真实深度（mm）。
3. **滤波**：One Euro 自适应截止（慢=平滑、快=低延迟），参数仅 2 个；卡尔曼 Q/R 权衡是抖动-延迟的帕累托前沿。
4. **3D 模板**：工程近似手型决定 PnP 精度上限，进阶可换 MANO 参数化模型。
5. **手势**：卷曲度 curl=|tip-mcp|/|pip-mcp| 在 3D 空间双峰分布（伸≈2.2 / 弯≈0.4），规则分类零训练可解释；滞回双阈值 + 时序投票是事件检测防抖的通用范式（阈值检测类问题都能复用）。
6. **部署分层**：后处理（PnP+滤波+手势）P95 仅 0.23ms，瓶颈在模型推理（CPU 8-15ms）→ 优化优先级 TensorRT/ONNX > C++ 重写；RANSAC 开销 ×6 但绝对值 0.1ms，仅在嵌入式裁剪时考虑动态关闭。

## 部署路径（阶段 6）

推理后端已抽象（`hand3d/inference.py`），换后端不动业务代码：

```
MediaPipe Python (基准) → tflite 模型 → ONNX (tf2onnx) → ONNX Runtime CPU/GPU → TensorRT engine
```

1. **模型导出**（一次性）：
   ```bash
   # 从 MediaPipe 模型卡下载 .tflite → 转 ONNX
   python -m tf2onnx.convert --tflite hand_landmark.tflite \
       --output models/hand_landmark.onnx --opset 13
   ```
2. **FP16 量化**（无损提速）：
   ```bash
   python -c "from onnxruntime.quantization import quantize_dynamic, QuantType; \
       quantize_dynamic('models/hand_landmark.onnx', 'models/hand_landmark_int8.onnx')"
   # 注意: 关键点回归对精度敏感，INT8 部署前必须对比 MPJPE
   ```
3. **TensorRT**（有 NVIDIA GPU 时）：
   ```bash
   trtexec --onnx=models/hand_landmark.onnx --fp16 --saveEngine=hand_lm.engine
   ```
4. **基准对比**（目标：端到端延迟 Python vs 优化版对比表，简历量化行）：
   ```bash
   python scripts/benchmark.py          # 后处理基准（本机已通过）
   python scripts/demo_live.py          # 端到端 FPS（需摄像头）
   ```

## Roadmap

- [x] 阶段1-4: 标定 / 2D 检测 / 3D 解算 / 时序滤波（代码+验证）
- [x] 阶段5: 手势分类（几何规则）+ 虚拟鼠标 Demo
- [x] 阶段6a: 延迟基准（后处理 P95 0.23ms）+ 推理后端抽象（inference.py）
- [ ] 阶段5+: 手势分类升级 MLP（采集 500 帧自标注数据）
- [ ] 阶段6b: ONNX 模型转换实跑 + TensorRT 延迟对比表（需 GPU 本机）
- [ ] 评估: Orbbec 深度相机 MPJPE 真值对比
