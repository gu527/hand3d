# cpp/ — C++ PnP 后端

给 `hand3d/pose3d.py` 的 PnP 解算做 C++ 实现，作为「Python/C++ 双实现」的对照基准。

## 两版并存，状态不同

| 文件 | 依赖 | 编译状态 | 与 golden 对账 |
|---|---|---|---|
| `hand3d_pnp_pure.cpp` | 仅 C++11 标准库 | **已编译**（MinGW g++ 4.9.2） | **通过**，与 Python 解一致到 5 位小数 |
| `hand3d_pnp.cpp` | OpenCV 4.x | **未编译**（本机无 MSVC / OpenCV C++ 头文件） | 未跑 |

之所以有 `_pure` 版：本机只有 Dev-C++ 的 MinGW g++，链不上官方 MSVC 编的 OpenCV，装 vcpkg 要拖 3GB 工具链。于是另写一版零依赖实现，让「C++ 这条路」当场可验证，而不是代码写完从没编译过。

### pure 版对账结果（2026-11-27，同一组 21 点 / 640x480 / fx=fy=520）

```
Python (golden) : rvec [0.251082, -0.351547, 0.120787]  tvec [24.859, -40.059, 379.841]  rmse 0.547  inliers 21
pure-cpp11      : rvec [0.251082, -0.351547, 0.120787]  tvec [24.859, -40.059, 379.841]  rmse 0.547  inliers 21
```

精度对账（以 golden 的真值为基准）：位置误差 **0.220 mm**、旋转误差 **0.117°**、重投影 RMSE **0.547 px**，与 Python 侧完全相同。

耗时（`--bench 200`，本机 MSI / Windows，21 点）：

```
DLT+LM                 solve P50 0.012 ms | P95 0.013 ms | total P50 0.221 ms | P95 0.246 ms
DLT+LM+reject          solve P50 0.012 ms | P95 0.013 ms | total P50 0.225 ms | P95 0.246 ms
```

比 OpenCV 版（EPNP+RANSAC+LM，0.115 ms）慢约一倍，原因写明：数值雅可比（每轮 6×2N 次投影）+ 纯手写高斯消元，没有用解析雅可比和 Eigen。这是可解释的差距，不是缺陷。

### 剔点逻辑验证（合成外点）

把第 6/10/15 个点各平移 (+12, +8) px（偏移量约 14.4 px）后重跑：

```
全点 rmse 5.477 px | 内点 rmse 0.530 px | 内点 18/21
tvec [24.879, -40.042, 379.794]   ← 真值 [25, -40, 380]，仍差 0.22 mm
```

说明：全点 rmse 会被外点拉高，所以 JSON 同时输出 `reproj_rmse_px`（全点）和 `inlier_rmse_px`（内点）。位姿质量看内点那个数。

## pure 版怎么编、怎么跑

```powershell
# 编译（不需要 OpenCV / CMake）
& "D:\Dev-Cpp\MinGW64\bin\g++.exe" -O2 -std=c++11 hand3d_pnp_pure.cpp -o build\hand3d_pnp_pure.exe

# 单帧：输出一行 JSON
.\build\hand3d_pnp_pure.exe --points data\img_points.csv --model data\hand_model.csv

# 性能：P50 / P95
.\build\hand3d_pnp_pure.exe --points data\img_points.csv --model data\hand_model.csv --bench 200
```

`build/` 已在 .gitignore 里，不进仓库。

### 实现要点（面试会问的部分）

1. **DLT 闭式初值**：12 参数投影矩阵，2N×12 方程 → `M = AᵀA` → Jacobi 求最小特征向量（自己写的 12×12 对称阵特征分解，40 轮 sweep 收敛到 1e-24）。
2. **极分解取旋转**：`P[:, :3]` 带尺度自由度，先按 Frobenius 归一，再迭代 `R ← (R + R⁻ᵀ)/2` 拉成最近旋转矩阵（30 次，变化量 <1e-9 停）。det<0 的镜像解要翻回来。
3. **LM 精修**：6 维参数（rvec 3 + t 3），前向差分数值雅可比，`(JᵀJ + λ diag)δ = -Jᵀr`，λ 接受则 /3、拒绝则 ×5，6×6 高斯消元带主元。
4. **剔点重解**：残差 > max(3px, 2×median) 视为误检，用内点再跑一轮 DLT+LM。

调试时踩过一个坑，值得记：数值雅可比最初写成 `(proj_perturbed - obs)/h`，把基准残差也放大了 1/h 倍，LM 每轮只降 1e-4 px，卡在 7.3px 不动。正确写法是 `(proj_perturbed - proj_base)/h`。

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
- `CMakeLists.txt` — 给 OpenCV 版用
- `data/hand_model.csv` — 21 点手部模板，由 `tools/export_model.py` 从 `hand3d/hand_model.py` 导出，与 Python **同源**
- `data/img_points.csv` + `data/golden.json` — 同一组 2D 点与 Python 参考解
- `tools/export_model.py` — 从 hand_model.py 导出模板 CSV（改了模板就要重跑，否则两边不同源）
- `tools/gen_golden.py` — 生成/重算 img_points 与 golden.json
- `tools/compare.py` — 跑 C++ 输出与 golden 对账（OpenCV 版用）
