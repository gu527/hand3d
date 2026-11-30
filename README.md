# hand3d

**单目 RGB 手部 3D 姿态估计 · 毫米级真实尺度 · 全链路可复现**

相机标定 → 2D 关键点 → solvePnP 3D 解算 → 时序滤波 → 手势交互，一台普通笔记本摄像头跑通。
每个数字都标注了口径：真机实测与合成数据自检分开写，不混着报。

![CI](https://github.com/gu527/hand3d/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

![实时 Demo：21 关键点 + PnP 解算出的腕部深度，HUD 左上角实时更新](docs/demo.gif)

*单目摄像头实测，未裁剪：手掌张开 / 握拳 / 指向，HUD 里的腕部深度在 290–356 mm 之间连续变化，重投影误差 5–7 px，FPS 约 30。GIF 由 `scripts/make_demo_gif.py` 从原始录屏抽帧生成。*

---

## 一分钟看懂

相机标定 → 21 关键点 → solvePnP 3D 解算 → 时序滤波 → 手势交互，一台普通笔记本摄像头跑通，输出是**毫米级真实尺度**。

真机验证（单受试者、单相机、单次采集）：标定重投影 **RMS 0.662 px**；手腕深度对卷尺真值在 350 / 400 / 500 mm 三点相对误差 **≤1.5%**、最大绝对偏差 **5.1 mm**；后处理 P95 **0.23 ms**（60 FPS 预算的 1.4%）。

![真机验证](data/verify_distance.png)

不需要摄像头就能复现几何链路（CI 在 Linux + Windows 上每次提交都跑这四条）：

```bash
pip install -r requirements.txt
python scripts/test_calibration.py   # 标定：合成棋盘，重投影 0.208 px
python scripts/test_pnp.py           # PnP：1 px 噪声下 0.50 mm / 0.32°
python scripts/test_filter.py        # 滤波：抖动 -61%，阶跃 8 帧收敛
python scripts/test_gestures.py      # 手势：合成姿态 7/7
```

---

## Pipeline

```
RGB 相机 ──> 相机标定(张正友) ──> MediaPipe 21 关键点 ──> solvePnP 3D 解算(SQPNP)
                                   (2D 检测)                (相机坐标系, mm 真实尺度)
                                        │
                                        v
            One Euro / 卡尔曼时序滤波 ──> 手势交互应用 / TensorRT 部署
```

---

## 真机验证结果（2026-11-30，笔记本内置摄像头 1280×720）

**标定**：A4 打印板（每格 17.31mm，打印实测 96% 等比）贴硬纸板，24 帧，五项质量门全过
（board ≥38% / tilt ≥0.12 / flat ≤0.8px / sharp ≥90 / 停稳 0.4s）。
重投影 **RMS 0.662 px**，fx 942.7 / fy 934.2，`dist = [-0.053, 0.042, 0.002, 0.011]`（k3 固定 0）。

**真手深度**：MediaPipe world landmarks + PnP（SQPNP+RANSAC），每个距离 30 帧；卷尺量
「摄像头孔 → 腕横纹」（landmark 0，不是手心/指尖）：

| 卷尺真值 | 解出中位 (P5–P95) | 相对误差 | 绝对偏差 | 2D 重投影 RMSE |
|---|---|---|---|---|
| 350 mm | 355.1 (352.5–360.8) | 1.5% | +5.1 mm | 10.09 px |
| 400 mm | 401.6 (398.5–407.4) | 0.4% | +1.6 mm | 8.82 px |
| 500 mm | 499.9 (496.3–504.2) | <0.1% | −0.1 mm | 6.59 px |

图由 `python scripts/plot_verify_distance.py` 从 `data/verify_report.txt` 一键重画，记录与图不会脱节。

**口径与适用边界**（引用下列数字时必须同时说明）：
- 350–500mm 范围内相对误差 **≤1.5%**、最大绝对偏差 **5.1mm**；单受试者、单相机、单次采集。
- 3D 目标点用 world landmarks，**绝对尺度依赖 MediaPipe 的手尺寸先验**，换人需重测。
- 2D 重投影残差 6.6–10.1px 反映的是「world 模型点与 image 检测点非同源」的内在不一致，
  **不是定位精度**，不能作为精度指标引用。
- 近处偏差偏大（350mm +5.1mm）而 500mm 几乎为零，说明是近距离时关键点分布广带来的系统偏置，
  不是内参尺度错。

---

## 已验证结果（合成数据自检，2026-09-21 实测）

> **口径说明**：下面这张表除「延迟基准」外全部是合成数据自检——投影和求解用同一个 3D 模板，尺度天然自洽。它证明的是**解算实现没写错**，不是真手上的精度。真手数字见上一节（标定 0.662px + 卷尺三点验证 ≤1.5%）。

| 模块 | 指标 | 验收线 | 实测 | 结果 |
|---|---|---|---|---|
| 相机标定 | 重投影误差 RMS | < 0.5 px | **0.208 px** | ✅ |
| 相机标定 | fx 恢复误差 (真值1400) | < 2 px | **0.070 px** | ✅ |
| 相机标定 | fy 恢复误差 | < 2 px | **0.161 px** | ✅ |
| solvePnP | 位置误差均值 (噪声1px) | < 5 mm | **0.51 mm** | ✅ 合成 |
| solvePnP | 旋转误差均值 | < 2° | **0.32°** | ✅ 合成 |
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

---

## 3D 目标点：world landmarks vs 固定模板（真机实测证据）

`hand_model.py` 里的固定模板是「平均手」：腕→中指指尖只有 **117.7 mm**（成人实际 180-200 mm），拇指方位也与真实手差得多。拿它配真实手，实测（2026-11-27，静态手图）：

| 做法 | 结果 |
|---|---|
| 固定模板 + SQPNP + RANSAC(4px) | **解不出**（找不到内点，返回 None） |
| 固定模板 + SQPNP（无 RANSAC 硬解） | t.z = 108.5 mm，重投影 **113.8 px** |
| MediaPipe world landmarks + SQPNP + LM | t.z = 153.2 mm，重投影 **22.3 px**（素材是 stock 图，真手会更低） |

所以 `pose3d.HandPoseSolver.solve()` 现在支持 `world3d=` 参数：传 world landmarks 就用它当 3D 目标点，不传才退回固定模板。`demo_live.py` 默认走 world landmarks，HUD 第一行会显示当前模式。固定模板保留，用于合成自检和对照实验。

代价要说清楚：world landmarks 的尺度是 MediaPipe 用固定手尺寸先验估出来的，所以它的 **t 的绝对值不保证是真毫米**，只能做帧间相对比较；要绝对尺度，还得靠标定 + 外部真值。

---

## 真手验证：标定 → 卷尺真值 → 尺度误差的完整流程

顺序不能跳：没标定就没有可信 K，没可信 K 量出来的毫米数不能当精度。

```bash
# 0) 先问清楚摄像头真实支持的分辨率（本机实测最大 1280x720，请求 1920x1080 会被拒）
python scripts/capture_calibrate.py --probe

# 1) 标定板必须是"硬"的平面：打印纸贴到硬纸板/亚克力/书本封面，或平板全屏显示 data/checkerboard_9x6.png
#    单张 A4 拿在手里一定弯（实测单应残差中位 1.57px、最高 8px），模型吸收不了，RMS 会被顶到 1-2px
#    HUD 五条门全绿才保存：board>=38% / tilt>=0.12 / flat<=0.8px / sharp>=90 / 停稳 0.4s
python scripts/capture_calibrate.py --camera 0 --target 24 --auto

# 2) 采完自动标定、写 data/calibration.json，打印 RMS 与 fx/fy/cx/cy/畸变
#    判读：RMS < 0.5px 好 / 0.5-1.0 可用 / > 1.0 重拍

# 3) 卷尺量镜头（笔记本屏幕上方摄像头）到手腕（腕关节点 0）的距离 d，手放到那个位置、掌心朝镜头
python scripts/verify_real_hand.py --camera 0 --calib data/calibration.json --truth-mm 400
#    按 s 采 30 帧
```

判读：相对误差 < 5% → 尺度可信（引用时注明「标定 + 卷尺真值 30 帧」）；5–15% → 只够内部调试；> 15% → 先查内参与 3D 目标点。

几条踩过的坑：
- **板面不平是 RMS 的最大杀手**。`flat` 是单应残差：54 个角点能不能用一个 8 参数投影变换解释，理想 <0.3px。本机实测单张 A4 手持：中位 1.57px、最高 8.01px（手指捏住纸角那张）；用标定结果去畸变后重算是 1.68px，排除镜头畸变；只取中央 4x3 角点仍有 1.06px，说明整张纸都在弯，不只是卷边。同一批 24 帧：板宽 24/24 过、倾斜 24/24 过、平面度只 2/24 过，RMS 2.036px。
- 弯曲的影响随视角放大：板小且正面照时，1-2mm 下垂主要沿光轴，投到像面只有零点几像素；板大且倾斜 30-45 度时，同样的弯曲横向投出去就是 2-5px。所以"把板拉近、倾斜加大"会把纸弯这个隐藏缺陷放大——同一套纸，板占 32% 时 RMS 1.235px，板占 42% 时 RMS 2.036px。工业标定板卖的是平整度，不是格子。
- 标定和验证/demo 必须同一分辨率。分辨率不一致时 `Calibrator.K_for(w,h)` 按比例缩放内参（`dist` 不缩放），脚本会自动处理并打印缩放提示；不缩放的话深度会差整数倍。
- cv2 在含中文的路径下 `imread`/`imwrite` 静默失败（本机用户目录就含中文），脚本统一走 `imread_unicode`/`imwrite_unicode`。
- 拍屏幕标定板：摩尔纹会让 `findChessboardCorners` 检不出，拉远一点、平板转几度、调亮屏幕或换拍摄角度。
- 没标定文件时脚本用 0.87*W 估算内参，输出会明确标「内参=估算」，那种结果不管百分比多少都不能作为精度结论。

---

## 快速开始

```bash
pip install -r requirements.txt
```

`mediapipe` 只在 Python < 3.13 安装（3.13 暂无 wheel）；标定/PnP/滤波/手势四个自检不需要它。

```bash
# 1) 无摄像头验证几何链路（CI 里跑的也是这四条，Linux + Windows）
python scripts/test_calibration.py
python scripts/test_pnp.py
python scripts/test_filter.py
python scripts/test_gestures.py
python scripts/benchmark.py        # 延迟基准

# 2) 标定板有两种来源，任选其一
# A. 去打印店: 直接打 data/checkerboard_a4.pdf（A4、300dpi、1:1、带 100mm 校验尺）
#    告诉店里「实际大小/100%，不要适应纸张」；打出来贴在硬纸板上压平
python scripts/gen_checkerboard_a4.py              # 需要重新生成时（默认每格 18mm）
python scripts/gen_checkerboard_a4.py --paper a3 --cell-mm 26

# B. 不打印: 用平板/显示器全屏显示 data/checkerboard_9x6.png 当标定板
python scripts/gen_checkerboard.py --cell-px 300   # 需要重新生成时

# 3) 采集（20 视角，HUD 出现 corners: OK 54 才按 s）
python scripts/capture_calibrate.py --camera 0

# 4) 实时 Demo（需 Python 3.10-3.12: pip install mediapipe）
python scripts/demo_live.py --calib data/calibration.json

# 5) 虚拟鼠标（预览模式; --control 真实控制需 pyautogui）
python scripts/demo_mouse.py --calib data/calibration.json
```

---

## 虚拟鼠标交互设计

- **光标映射**：食指尖相对手腕的 3D 位移（交互盒 -80~80 × -30~130 mm）线性映射屏幕 —— 手整体平移不带动光标，且位移来自滤波后的 3D 坐标。
- **捏合点击**：拇指尖-食指尖距离，滞回阈值进入 35mm / 退出 55mm，连续 3 帧投票锁定。
- **捏合冻结**：按下期间光标冻结，消除 click-hold 抖动误触（拖拽场景的关键细节）。
- **事件触发**：仅在捏合上升沿触发一次 click，不重复。

---

## 目录结构

```
hand3d/
├── hand3d/
│   ├── calibration.py        # 张正友标定（真实图像 + 合成数据自检）
│   ├── hand_model.py         # 21 关键点 3D 模板 (mm)
│   ├── keypoint.py           # MediaPipe Hands 封装
│   ├── pose3d.py             # solvePnP (SQPNP/RANSAC) 位姿解算
│   ├── filtering.py          # One Euro + 恒速卡尔曼
│   ├── gestures.py           # 手势分类 + 滞回捏合 + 时序防抖
│   └── inference.py          # 推理后端抽象（MediaPipe / ONNX Runtime 双实现）
├── scripts/
│   ├── test_calibration.py   # 验证1: 标定（无需摄像头, CI 门禁）
│   ├── test_pnp.py           # 验证2: 3D解算（无需摄像头, CI 门禁）
│   ├── test_filter.py        # 验证3: 滤波（无需摄像头, CI 门禁）
│   ├── test_gestures.py      # 验证4: 手势分类（无需摄像头, CI 门禁）
│   ├── benchmark.py          # 验证5: 延迟基准（无需摄像头）
│   ├── capture_calibrate.py  # 真实标定采集（需摄像头+棋盘格）
│   ├── calibrate_from_frames.py  # 从已采集帧离线重标定
│   ├── gen_checkerboard.py   # 生成屏幕用 9x6 棋盘格
│   ├── gen_checkerboard_a4.py # A4/A3 打印版（300dpi、1:1、带 100mm 校验尺）
│   ├── demo_live.py          # 实时 Demo（需摄像头，默认 world landmarks）
│   ├── demo_mouse.py         # 虚拟鼠标应用（需摄像头）
│   ├── verify_real_hand.py   # 真手距离校验（卷尺真值 → 尺度误差）
│   ├── plot_verify_distance.py # 从验证记录重画 data/verify_distance.png
│   └── make_demo_gif.py      # 录屏 → README 首屏 GIF（自动去黑边）
├── cpp/                      # 零依赖 C++ PnP 实现（已与 Python 对账）
│   ├── hand3d_pnp_pure.cpp   # DLT → 极分解 → LM → 剔点重解
│   ├── build_pure.ps1        # MinGW 构建
│   ├── bench.ps1             # C++ 侧计时（报数必须带 -O2）
│   ├── data/                 # hand_model.csv / img_points.csv / golden.json
│   └── tools/                # export_model / gen_golden / compare（与 Python 对账）
├── data/                     # 标定板图案 + 真机验证记录（verify_report.txt）
├── docs/                     # README 首屏 Demo GIF（demo.gif）
├── .github/workflows/ci.yml  # 无摄像头自检门禁（ubuntu + windows）
├── requirements.txt
└── LICENSE (MIT)
```

C++ 后端的细节见 [cpp/README.md](cpp/README.md)。

---

## 核心技术要点

1. **标定**：K 矩阵 5 自由度，平面棋盘每视角 2 约束 → 至少 3 视角（工程 15-30）；亚像素角点细化决定 RMS 能否 < 0.5px；畸变模型 k1/k2/p1/p2/k3。
2. **PnP**：21 点近共面（z 范围 ~20mm）→ 迭代法有二义性，选 SQPNP；生产用 solvePnPRansac 抗误检；t 的 z 分量即真实深度（mm）。
3. **滤波**：One Euro 自适应截止（慢=平滑、快=低延迟），参数仅 2 个；卡尔曼 Q/R 权衡是抖动-延迟的帕累托前沿。
4. **3D 模板**：工程近似手型决定 PnP 精度上限，进阶可换 MANO 参数化模型。
5. **手势**：卷曲度 curl=|tip-mcp|/|pip-mcp| 在 3D 空间双峰分布（伸≈2.2 / 弯≈0.4），规则分类零训练可解释；滞回双阈值 + 时序投票是事件检测防抖的通用范式（阈值检测类问题都能复用）。
6. **部署分层**：后处理（PnP+滤波+手势）P95 仅 0.23ms，瓶颈在模型推理（CPU 8-15ms）→ 优化优先级 TensorRT/ONNX > C++ 重写；RANSAC 开销 ×6 但绝对值 0.1ms，仅在嵌入式裁剪时考虑动态关闭。
7. **C++ 双实现**：`cpp/hand3d_pnp_pure.cpp` 零依赖（自写 12×12 Jacobi 特征分解 + 极分解 + LM + 剔点重解），同一组 21 点与 Python 解一致到 5 位小数（0.220mm / 0.117° / 0.547px）；整帧解算 total P50 **0.024–0.030ms**（-O2 / MinGW 4.9.2 / 21 点纯解算，不含检测与 IO）。耗时随编译选项变化近 4 倍（-O0 约 0.089ms），报数必须带 -O2 前提。

---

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
4. **基准对比**（目标：端到端延迟 Python vs 优化版对比表）：
   ```bash
   python scripts/benchmark.py          # 后处理基准（本机已通过）
   python scripts/demo_live.py          # 端到端 FPS（需摄像头）
   ```

---

## Roadmap

- [x] 阶段1-4: 标定 / 2D 检测 / 3D 解算 / 时序滤波（代码+验证）
- [x] 阶段5: 手势分类（几何规则）+ 虚拟鼠标 Demo
- [x] 阶段6a: 延迟基准（后处理 P95 0.23ms）+ 推理后端抽象（inference.py）
- [x] 真机验证: 标定 0.662px + 卷尺三点 ≤1.5%
- [x] CI 门禁: ubuntu + windows 跑四条无摄像头自检
- [x] 数据图一键重画（`scripts/plot_verify_distance.py`，从 verify_report.txt 生成）
- [x] 实时 Demo GIF（README 首屏，`scripts/make_demo_gif.py` 从录屏生成）
- [ ] 阶段5+: 手势分类升级 MLP（采集 500 帧自标注数据）
- [ ] 阶段6b: ONNX 模型转换实跑 + TensorRT 延迟对比表（需 GPU 本机）
- [ ] 评估: RGB-D 深度相机下的 MPJPE 真值对比（需硬件）

---

## English

A from-scratch monocular RGB hand 3D pose pipeline: Zhang's camera calibration → MediaPipe 21 keypoints → `solvePnP` (SQPNP + RANSAC) → One Euro / Kalman temporal filtering → rule-based gesture recognition and a pinch-to-click virtual mouse. Runs on a single consumer webcam; the 3D output is in real millimetres with a documented error budget.

**Measured on a real camera** (1280×720 laptop webcam, single subject, single session):

| Check | Metric | Result |
|---|---|---|
| Camera calibration | reprojection RMS, 24 frames, 9×6 board | **0.662 px** |
| Wrist depth vs tape measure | relative error @ 350 / 400 / 500 mm | **≤ 1.5 %** (max abs. dev. 5.1 mm) |
| Post-processing latency | P95, PnP + filter + gesture, 21 keypoints | **0.23 ms** (≈1.4 % of the 60 FPS budget) |

Synthetic self-checks (`scripts/test_*.py`, also run in CI on Linux and Windows) verify each geometric module against known ground truth: calibration reaches 0.208 px reprojection RMS, PnP recovers pose to 0.50 mm / 0.32° under 1 px keypoint noise. Those prove *the implementation is correct*, not real-world accuracy — the table above is the real-world part.

```bash
pip install -r requirements.txt
python scripts/test_calibration.py   # intrinsics from synthetic checkerboards
python scripts/test_pnp.py           # 0.50 mm / 0.32° @ 1 px noise
python scripts/test_filter.py        # jitter -61 %, step settles in 8 frames
python scripts/test_gestures.py      # 7/7 static poses, hysteresis + debounce
```

---

## License

MIT，见 [LICENSE](LICENSE)。
