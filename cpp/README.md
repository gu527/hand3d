# cpp/ — C++ PnP 后端

给 `hand3d/pose3d.py` 的 PnP 解算做 C++ 实现，作为「Python/C++ 双实现」的对照基准。

## 两版并存，状态不同

| 文件 | 依赖 | 编译状态 | 与 golden 对账 |
|---|---|---|---|
| `hand3d_pnp_pure.cpp` | 仅 C++11 标准库 | **已编译**（MinGW g++ 4.9.2，-O2） | **通过**，与 Python 解一致到 5 位小数 |
| `hand3d_pnp.cpp` | OpenCV 4.x | **未编译**（本机无 MSVC / OpenCV C++ 头文件） | 未跑 |

之所以有 `_pure` 版：本机只有 Dev-C++ 的 MinGW g++，链不上官方 MSVC 编的 OpenCV，装 vcpkg 要拖 3GB 工具链。于是另写一版零依赖实现，让「C++ 这条路」当场可验证，而不是代码写完从没编译过。

### 对账结果（2026-11-27，同一组 21 点 / 640x480 / fx=fy=520）

```
Python (golden) : rvec [0.251082, -0.351547, 0.120787]  tvec [24.859, -40.059, 379.841]  rmse 0.547  inliers 21
pure-cpp11      : rvec [0.251082, -0.351547, 0.120787]  tvec [24.859, -40.059, 379.841]  rmse 0.547  inliers 21
```

**这个 0.220 mm 要理解对**：它是 `golden.json` 里 Python 侧在同一组含 0.5px 噪声的点上的误差。C++ 跑出同一个数，证明的是**两版收敛到同一解、实现没写错**。它既不是 C++ 的独立成绩，更不是真手精度。

### 耗时（口径必须一起写）

```
工具链: MinGW g++ 4.9.2 (tdm64-1)，编译选项 -O2 -std=c++11
机器:   MSI / Windows / 32 逻辑核
命令:   powershell -File cpp\bench.ps1        # 固定 -O2，先打印工具链再跑 200 次
```

| 变体 | LM 轮数 | total P50 | total P95 |
|---|---|---|---|
| LM 无判停（旧版） | ~25 | 0.168 ms | 0.198 ms |
| **LM 有判停（当前）** | **3** | **0.024–0.030 ms** | **0.028–0.035 ms** |
| 同上但 `-O0` 编译 | 3 | 0.089 ms | 0.141 ms |

- `total` 是整帧解算：DLT + LM + 剔点重解全部计入。旧版 bench 只算 DLT+LM、漏了剔点那段，已修。
- 编译选项直接改数：`-O0` 比 `-O2` 慢约 3.5–4 倍。**报耗时必须带 `-O2` 这个前提**，否则换个人编译就是另一个数。
- 早期写过的 0.221 ms 没标注编译选项，属于不可复现的写法，作废。
- 不再和 OpenCV 版比：`hand3d_pnp.cpp` 从未编译过；之前拿来对比的 0.115 ms 是 **Python** solvePnP 的计时，两者不可比。

### 剔点逻辑验证（合成外点）

把第 6/10/15 个点各平移 (+12, +8) px（偏移约 14.4 px）后重跑：

```
全点 rmse 5.477 px | 内点 rmse 0.530 px | 内点 18/21
tvec [24.879, -40.042, 379.794]   ← 真值 [25, -40, 380]
位置误差 = sqrt(0.121² + 0.042² + 0.206²) = 0.24 mm
```

（之前这里写 0.22 mm 是笔误：0.22 是干净用例的误差。）

全点 rmse 会被外点拉高，所以 JSON 同时输出 `reproj_rmse_px`（全点）和 `inlier_rmse_px`（内点）。位姿质量看内点那个数。

## pure 版怎么编、怎么跑

```powershell
# 编译 + 对账自检（不需要 OpenCV / CMake）
powershell -File cpp\build_pure.ps1

# 单帧：输出一行 JSON
.\build\hand3d_pnp_pure.exe --points data\img_points.csv --model data\hand_model.csv

# 可复现的微基准（固定 -O2，打印工具链）
powershell -File cpp\bench.ps1
```

`build/` 已在 .gitignore 里，不进仓库。

### 实现要点（面试会问的部分）

1. **DLT 闭式初值**：12 参数投影矩阵，2N×12 方程 → `M = AᵀA` → Jacobi 求最小特征向量（自写 12×12 对称阵特征分解，40 轮 sweep 收敛到 1e-24）。
2. **极分解取旋转**：`P[:, :3]` 带尺度自由度，先按 Frobenius 归一，再迭代 `R ← (R + R⁻ᵀ)/2` 拉成最近旋转矩阵（30 次，变化量 <1e-9 停）。det<0 的镜像解要翻回来。
3. **LM 精修**：6 维参数（rvec 3 + t 3），前向差分数值雅可比，`(JᵀJ + λ diag)δ = -Jᵀr`，λ 接受则 /3、拒绝则 ×5，6×6 高斯消元带主元。
4. **剔点重解**：残差 > max(3px, 2×median) 视为误检，用内点再跑一轮 DLT+LM。
5. **收敛判停**：接受一步后若 `(cost - new_cost)/cost < 1e-10` 就退出。没有这一行会一路做无用拒绝步、把 λ 乘到 1e6 才停——25 轮里 22 轮是白跑的。这一条是审稿时被指出来的，不是自己发现的。

两个 bug 都是自己踩的：

- 数值雅可比最初写成 `(proj_perturbed - obs)/h`，把基准残差放大了 1/h 倍，LM 每轮只降 1e-4 px，卡在 7.3 px 不动。正确写法是 `(proj_perturbed - proj_base)/h`。
- 归一化图像坐标下 DLT 的 `P` 本身就是 `[R|t]`，多乘一次 K 会让 `t.z` 解成 0.8 mm。

## OpenCV 版（未编译）

```powershell
git clone https://github.com/microsoft/vcpkg C:\vcpkg
C:\vcpkg\bootstrap-vcpkg.bat
C:\vcpkg\vcpkg install opencv4:x64-windows

cd cpp
cmake -B build -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release
& "D:\IT\python\python.exe" tools\compare.py --cpp-exe build\Release\hand3d_pnp.exe
```

**在 `compare.py` 输出 PASS 之前，不要声称 OpenCV 版「已实现」。** pure 版可以声称已实现，因为它真的编译并跑出了上面那三行对账数字。

## 文件

- `hand3d_pnp_pure.cpp` — 零依赖实现（当前可编译、可验证）
- `hand3d_pnp.cpp` — OpenCV 实现（`[CORE]` 标注：EPNP → RANSAC → LM → 重投影自检），未编译
- `build_pure.ps1` — 一键编译 + golden 对账
- `bench.ps1` — 固定 -O2 的可复现微基准，先打印工具链与机器
- `CMakeLists.txt` — 给 OpenCV 版用
- `data/hand_model.csv` — 21 点手部模板，由 `tools/export_model.py` 从 `hand3d/hand_model.py` 导出，与 Python **同源**
- `data/img_points.csv` + `data/golden.json` — 同一组 2D 点与 Python 参考解
- `tools/export_model.py` — 从 hand_model.py 导出模板 CSV（改了模板就要重跑，否则两边不同源）
- `tools/gen_golden.py` — 生成/重算 img_points 与 golden.json
- `tools/compare.py` — 跑 C++ 输出与 golden 对账（OpenCV 版用）
