"""从 hand3d/hand_model.py 导出 21 点模板到 data/hand_model.csv。

单一真相：C++ 与 Python 必须用同一份 3D 点，否则「双实现」对账没有意义。
改了 hand_model.py 的模板后，重跑本脚本 + gen_golden.py，再改 hand3d_pnp.cpp 里
内置的 HAND_MODEL 常量（或直接用 --model 传 CSV，避免改源码）。

用法:
  python tools/export_model.py
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.abspath(os.path.join(HERE, "..", "data", "hand_model.csv"))

sys.path.insert(0, REPO)

from hand3d.hand_model import HAND_LANDMARKS_3D  # noqa: E402


def main():
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        for i, p in enumerate(HAND_LANDMARKS_3D):
            w.writerow([i, f"{p[0]:.3f}", f"{p[1]:.3f}", f"{p[2]:.3f}"])
    print(f"exported {len(HAND_LANDMARKS_3D)} points -> {OUT}")


if __name__ == "__main__":
    main()
