"""真手距离校验: 把 PnP 解出的手腕深度和卷尺实测值对比，算出真实尺度误差。

为什么需要这个:
  合成自检（synthetic_self_test）证明的是「解算实现没写错」——投影和求解用的是
  同一个 3D 模板，尺度天然自洽。它不能证明真手上的精度。
  真手精度必须有外部真值。最便宜的真值是卷尺：手放在距相机已知距离 d 处，
  比较 PnP 解出的手腕相机系 z 与 d 的相对误差。误差主要暴露的是 3D 目标点
  的尺度问题（固定模板腕-中指长 117.7mm，成人实际 180-200mm，会导致 t 系统性偏小）。

用法:
  # 单图
  python scripts/verify_real_hand.py --image hand.jpg --truth-mm 400
  # 实时：把手放到卷尺量好的位置，按 s 采样 30 帧取中位数
  python scripts/verify_real_hand.py --camera 0 --truth-mm 400

判读:
  相对误差 < 5%  → 尺度可信，可以是简历数字（注明「卷尺真值 n 帧」）
  5%-15%         → 只够内部调试，别写简历
  > 15%          → 3D 目标点尺度有问题，先查 world landmarks / 标定

两个必须记住的口径:
  1) 卷尺量的是「镜头 → 手腕（腕关节点 0）」的直线距离，不是到手心。量手心会
     系统性多几厘米，误差直接吃掉 5% 的判读区间。
  2) 没给 --calib 时内参是 0.87*W 估算的，这种情况下无论百分比多好看，都不能
     当简历数字。要写简历先跑 scripts/capture_calibrate.py 拿真实 K。
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hand3d.calibration import Calibrator
from hand3d.keypoint import HandKeypointDetector
from hand3d.pose3d import HandPoseSolver


def imread_unicode(path):
    try:
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def load_K(path, w, h):
    """返回 (K, dist, 是否来自标定文件)。

    估算内参的尺度不可信，判读时必须区别对待。另外标定分辨率和实际分辨率不同时，
    内参要按比例缩放，否则深度会差整数倍（这类错会让「尺度校验」直接误判）。
    """
    if path and Path(path).exists():
        c = Calibrator.load(path)
        K = c.K_for(w, h)
        note = ""
        if c.image_size and tuple(c.image_size) != (w, h):
            note = f"，内参已从 {c.image_size[0]}x{c.image_size[1]} 缩放到 {w}x{h}"
        print(f"[calib] {path} (rms {c.rms:.3f}px{note})")
        return K, c.dist, True
    print("[calib] ⚠ 无标定文件，用 0.87*W 估算内参；这个内参下量出的尺度不能当简历数字")
    return np.array([[0.87 * w, 0, w / 2], [0, 0.87 * w, h / 2], [0, 0, 1]], np.float64), None, False


def measure(frame, detector, solver):
    pts, _ = detector.detect(frame)
    if pts is None:
        return None
    world = detector.last_world
    R, t, p3 = solver.solve(pts, use_ransac=True, world3d=world)
    if p3 is None:
        return None
    return {"wrist_z": float(p3[0, 2]),
            "rmse": solver.reprojection_error(R, t, pts, world),
            "mode": "world" if world is not None else "template"}


def report(samples, truth_mm, calibrated):
    z = np.array([s["wrist_z"] for s in samples])
    rmse = np.array([s["rmse"] for s in samples])
    med = float(np.median(z))
    print(f"\n=== n={len(samples)} 帧 | 目标点={samples[0]['mode']} | 内参={'标定文件' if calibrated else '0.87*W 估算'} ===")
    print(f"手腕深度 中位数 {med:.1f} mm | P5 {np.percentile(z,5):.1f} | P95 {np.percentile(z,95):.1f}")
    print(f"重投影 RMSE 中位数 {np.median(rmse):.2f} px")
    if truth_mm:
        err = abs(med - truth_mm) / truth_mm * 100
        print(f"卷尺真值 {truth_mm} mm | 相对误差 {err:.1f}%", end="  ")
        if not calibrated:
            print("→ 内参估算，无论百分比多少都不能写简历；先跑 capture_calibrate.py")
        elif err < 5:
            print("→ 尺度可信，可写简历（注明真值来源与帧数）")
        elif err < 15:
            print("→ 只够内部调试")
        else:
            print("→ 尺度有问题，先查 3D 目标点与标定")
    else:
        print("没给 --truth-mm，只能看帧间稳定性")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--truth-mm", type=float, default=0)
    ap.add_argument("--calib")
    args = ap.parse_args()

    detector = HandKeypointDetector()

    if args.image:
        img = imread_unicode(args.image)
        if img is None:
            print("读不到图片")
            return 1
        h, w = img.shape[:2]
        K, dist, calibrated = load_K(args.calib, w, h)
        solver = HandPoseSolver(K, dist)
        m = measure(img, detector, solver)
        if not m:
            print("未检测到手，或 PnP 失败（拿固定模板配真实手时很常见）")
            return 1
        report([m], args.truth_mm, calibrated)
        return 0

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("摄像头打不开")
        return 1
    # 与标定同一档分辨率，避免后端默认不同导致内参缩放
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ok, frame = cap.read()
    if not ok:
        print("读不到画面")
        return 1
    h, w = frame.shape[:2]
    K, dist, calibrated = load_K(args.calib, w, h)
    solver = HandPoseSolver(K, dist)
    samples = []
    print(f"把手放到卷尺量好的位置，按 s 采样（目标 {args.frames} 帧），q 退出")
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        m = measure(frame, detector, solver)
        if m:
            cv2.putText(frame, f"{m['wrist_z']:.0f}mm rmse={m['rmse']:.1f}px n={len(samples)}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("verify real hand", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s") and m:
            samples.append(m)
    cap.release()
    cv2.destroyAllWindows()
    if samples:
        report(samples, args.truth_mm, calibrated)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
