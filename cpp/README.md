# cpp/ — C++ PnP 后端（可选组件）

用途：给 `hand3d/pose3d.py` 的 PnP 解算做一份 C++ 实现，用于「Python/C++ 双实现」的对照基准。

**状态：本机没有编译过。** 这台机器只有 Python 的 cv2 wheel，没有 MSVC、没有 CMake、没有 OpenCV C++ 头文件/lib。代码按 OpenCV 4.x API 写的，构建前置是 Visual Studio 2022 + vcpkg。**编译成功并跑通 `tools/compare.py` 之前，不要在任何地方声称「C++ 已实现」。**

## 构建

```powershell
git clone https://github.com/microsoft/vcpkg C:\vcpkg
C:\vcpkg\bootstrap-vcpkg.bat
C:\vcpkg\vcpkg install opencv4:x64-windows

cd cpp
cmake -B build -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release
```

Dev-C++ 的 MinGW g++（GCC 4.9.2）链不上官方 MSVC 编译的 OpenCV，别用。

## 跑

```powershell
# 单帧：输出一行 JSON（rvec/tvec/reproj_rmse/inliers/耗时）
.\build\Release\hand3d_pnp.exe --points data\img_points.csv

# 与 Python golden 对账（PASS 才说明两版同解）
& "D:\IT\python\python.exe" tools\compare.py --cpp-exe build\Release\hand3d_pnp.exe

# 性能：EPNP 裸解 vs EPNP+RANSAC+LM，各 2000 次，P50/P95
.\build\Release\hand3d_pnp.exe --points data\img_points.csv --bench 2000
```

## 文件

- `hand3d_pnp.cpp` — 主程序，核心 30 行标了 `[CORE]`（EPNP 初值 → RANSAC 抗误检 → LM 细化 → 重投影自检）
- `CMakeLists.txt`
- `data/hand_model.csv` — 21 点手部模板（本目录自带，供 C++ 独立运行）
- `data/img_points.csv` + `data/golden.json` — 用于对账的同一组 2D 点与 Python 参考解
- `tools/gen_model.py` / `gen_golden.py` / `compare.py`

注意：`data/hand_model.csv` 是 C++ 侧自带的模板，与 `hand3d/hand_model.py` 的 `HAND_LANDMARKS_3D` **不是同一套数值**。要做严格对账，把 `HAND_LANDMARKS_3D` 导出成 CSV 传给 `--model`，两边用同一份。
