# -*- coding: utf-8 -*-
"""
C++ 结果与 Python golden 对齐检查。
用法（先编译出 build/Release/hand3d_pnp.exe）:
  python tools/compare.py --cpp-exe build/Release/hand3d_pnp.exe
判定: |tvec 差| <= 0.01 mm 且 |rvec 差| <= 1e-4 rad 视为同解（LM 收敛路径略有差异）。
"""
import argparse
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpp-exe", required=True)
    args = ap.parse_args()

    with open(os.path.join(DATA, "golden.json"), encoding="utf-8") as f:
        g = json.load(f)
    pts = os.path.join(DATA, "img_points.csv")
    model = os.path.join(DATA, "hand_model.csv")

    out = subprocess.run([args.cpp_exe, "--points", pts, "--model", model],
                         capture_output=True, text=True, check=True).stdout.strip()
    cpp = json.loads(out)  # C++ 输出本身就是一行 JSON
    py = g["python"]

    dt = max(abs(a - b) for a, b in zip(cpp["tvec"], py["tvec"]))
    dr = max(abs(a - b) for a, b in zip(cpp["rvec"], py["rvec"]))
    d_rmse = abs(cpp["reproj_rmse_px"] - py["reproj_rmse_px"])

    print(f"C++ rvec={['%.6f' % v for v in cpp['rvec']]} tvec={['%.3f' % v for v in cpp['tvec']]}")
    print(f"Py  rvec={['%.6f' % v for v in py['rvec']]} tvec={['%.3f' % v for v in py['tvec']]}")
    print(f"max|dt|={dt:.6f} mm  max|dr|={dr:.6f} rad  dRMSE={d_rmse:.4f} px")
    ok = dt <= 0.01 and dr <= 1e-4
    print("PASS: C++/Python 同解" if ok else "FAIL: 两版不一致，先查内参/模型/点序是否同一份")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
