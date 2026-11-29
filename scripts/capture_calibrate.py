"""真实相机标定采集（需要摄像头 + 一块平整的棋盘格）。

流程:
  1. 准备标定板: 打印 9x6 内角点棋盘格；没有打印机就用 scripts/gen_checkerboard.py
     生成图案，平板/显示器全屏显示（屏幕上方格的实际毫米数不影响 K，只影响外参尺度）
  2. 运行本脚本，画面里能检出 9x6 内角点时才允许保存；采 20 张不同视角
  3. 采完自动标定，存 data/calibration.json，并打印 RMS 与内参

为什么采图时就检测角点:
  采完再统一检测的话，反光/摩尔纹造成的废片会混进来，最后只用得上不到一半的图，
  而且你要等采集结束才知道。这里按住 s 之前先看到 "corners: OK 54" 才算数。

按键: s 保存一张 / q 结束并标定
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hand3d.calibration import Calibrator, imwrite_unicode

ROOT = Path(__file__).resolve().parents[1]
FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--target", type=int, default=20, help="目标张数")
    ap.add_argument("--out", default=str(ROOT / "data" / "calibration.json"))
    ap.add_argument("--frames-dir", default=str(ROOT / "data" / "calib_frames"))
    ap.add_argument("--target-mm", type=float, default=25.0, help="方格边长(mm)，屏幕显示时可随便填")
    ap.add_argument("--probe", action="store_true", help="只探测摄像头支持的分辨率，不采集")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("摄像头打开失败：检查是否被其他程序占用，或换 --camera 1")
        return 1

    if args.probe:
        # 标定和 demo 必须用同一个分辨率，否则内参要缩放；先在这里把真实分辨率问清楚
        print(f"[probe] camera {args.camera} 可用分辨率:")
        for (pw, ph) in [(1920, 1080), (1280, 720), (640, 480)]:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, pw)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ph)
            aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            ok, _ = cap.read()
            print(f"  请求 {pw}x{ph} -> 实际 {aw}x{ah}  帧读取 {'OK' if ok else 'FAIL'}")
        cap.release()
        cv2.destroyAllWindows()
        print("\n标定时用最大的那档（角点像素更多，内参更准），后面 verify/demo 也用同一档。")
        return 0

    frames_dir = Path(args.frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    # 清掉旧帧，避免上次的图混进这次标定
    for f in frames_dir.glob("frame_*.jpg"):
        f.unlink()

    calib = Calibrator(pattern_size=(9, 6), square_mm=args.target_mm)

    n_saved = 0
    last_save = 0.0
    print(f"目标 {args.target} 张。画面里显示 'corners: OK 54' 时按 s 保存；q 结束并标定。")
    print("视角要求：远近各拍几张，左右上下各倾斜 30-45 度，四角都要覆盖到。")

    while n_saved < args.target:
        ok, frame = cap.read()
        if not ok:
            print("读不到画面")
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, (9, 6), FLAGS)

        disp = frame.copy()
        if found:
            corners = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            cv2.drawChessboardCorners(disp, (9, 6), corners, found)
            cv2.putText(disp, f"corners: OK {len(corners)}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2)
        else:
            cv2.putText(disp, "corners: NOT FOUND - fit the whole board, avoid glare",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(disp, f"saved {n_saved}/{args.target}   [s]=shot  [q]=finish",
                    (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("capture (need OK before s)", disp)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            if not found:
                print("这一帧没检出角点，没保存。等出现 corners: OK 再按")
                continue
            if time.time() - last_save < 0.8:  # 防连按存重复帧
                continue
            out = frames_dir / f"frame_{n_saved:03d}.jpg"
            if not imwrite_unicode(out, frame):
                print(f"写文件失败: {out}")
                break
            n_saved += 1
            last_save = time.time()
            print(f"  保存 {n_saved}/{args.target}")

    cap.release()
    cv2.destroyAllWindows()

    if n_saved < 8:
        print(f"只采到 {n_saved} 张，标定至少要 8 张，退出。再跑一次多采几张。")
        return 1

    print(f"\n开始标定（{n_saved} 张）...")
    K, dist, rms = calib.calibrate_from_images(frames_dir)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    calib.save(out)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    print(f"\n重投影 RMS {rms:.3f} px  (判读: <0.5 好 / 0.5-1.0 可用 / >1.0 重拍)")
    print(f"fx {fx:.1f}  fy {fy:.1f}  cx {cx:.1f}  cy {cy:.1f}  | 图像 {calib.image_size}")
    print(f"畸变 {np.round(dist.ravel(), 4).tolist()}")
    print(f"已保存: {out}")
    print("\n下一步:")
    print(f'  python scripts/verify_real_hand.py --calib "{out}" --camera {args.camera} --truth-mm 400')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
