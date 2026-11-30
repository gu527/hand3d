"""对已采集的 data/calib_frames 直接跑标定。

用途: 采集窗口被误关、崩了、或采到一半想先看结果时，帧还在磁盘上，不用重采。
注意: capture_calibrate.py 每次启动会清空旧帧，所以重跑采集会覆盖这里用的图。

用法:
  python scripts/calibrate_from_frames.py --target-mm 17.31
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hand3d.calibration import Calibrator

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", default=str(ROOT / "data" / "calib_frames"))
    ap.add_argument("--out", default=str(ROOT / "data" / "calibration.json"))
    ap.add_argument("--target-mm", type=float, default=17.31, help="打印后实测的方格边长(mm)")
    args = ap.parse_args()

    frames_dir = Path(args.frames_dir)
    if not frames_dir.exists():
        print(f"没有目录: {frames_dir}（先跑 capture_calibrate.py）")
        return 1
    n = len(list(frames_dir.glob("frame_*.jpg")))
    print(f"帧目录 {frames_dir} 里有 {n} 张")
    if n < 8:
        print("少于 8 张，标定不稳。回去补采。")
        return 1

    calib = Calibrator(pattern_size=(9, 6), square_mm=args.target_mm)
    K, dist, rms = calib.calibrate_from_images(frames_dir)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    calib.save(out)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    print(f"\n重投影 RMS {rms:.3f} px  (判读: <0.5 好 / 0.5-1.0 可用 / >1.0 重拍)")
    print(f"fx {fx:.1f}  fy {fy:.1f}  cx {cx:.1f}  cy {cy:.1f}  | 图像 {calib.image_size}")
    print(f"畸变 {np.round(dist.ravel(), 4).tolist()}")
    print(f"已保存: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
