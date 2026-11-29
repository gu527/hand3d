"""实时 Demo: 摄像头 → MediaPipe 21点 → solvePnP 3D → 滤波 → 可视化。

用法:
    python scripts/demo_live.py [--calib data/calibration.json]

无标定文件时使用默认内参（精度下降，仅演示）。
按 q 退出。左窗口 = 2D 关键点，右侧文字面板 = 3D 坐标与帧率。
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hand3d.calibration import Calibrator
from hand3d.filtering import LandmarkSmoother
from hand3d.hand_model import HAND_CONNECTIONS, LANDMARK_NAMES
from hand3d.keypoint import HandKeypointDetector
from hand3d.pose3d import HandPoseSolver


def default_K(w, h):
    # 未标定时的粗略内参: 假设 60° 水平FOV
    fx = 0.866 * w
    return np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1.0]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="data/calibration.json")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("❌ 摄像头打开失败")
        sys.exit(1)
    ret, frame = cap.read()
    if not ret:
        print("❌ 无法读取画面")
        sys.exit(1)
    h, w = frame.shape[:2]

    if Path(args.calib).exists():
        calib = Calibrator.load(args.calib)
        K, dist = calib.K_for(w, h), calib.dist
        if calib.image_size and tuple(calib.image_size) != (w, h):
            print(f"[demo] 标定分辨率 {calib.image_size[0]}x{calib.image_size[1]} -> 实际 {w}x{h}，内参已按比例缩放")
        print(f"[demo] 已加载标定: rms={calib.rms:.3f}px")
    else:
        K, dist = default_K(w, h), None
        print("[demo] ⚠ 未找到标定文件，使用默认内参（精度下降，t 只能做相对比较）")

    detector = HandKeypointDetector()
    solver = HandPoseSolver(K, dist)
    smoother = LandmarkSmoother(mode="one_euro", freq=30.0, min_cutoff=1.0, beta=0.02)

    t_prev = time.time()
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        pts2d, score = detector.detect(frame)
        world = detector.last_world  # 21x3 mm；None 时退回固定模板
        if pts2d is not None:
            R, t, pts3d = solver.solve(pts2d, use_ransac=True, world3d=world)
            if pts3d is not None:
                pts3d_s = smoother(pts3d)  # 对 3D 坐标滤波（单位 mm）
                # 2D 可视化
                for i, (x, y) in enumerate(pts2d):
                    cv2.circle(frame, (int(x), int(y)), 4, (0, 200, 255), -1)
                for a, b in HAND_CONNECTIONS:
                    pa, pb = pts2d[a], pts2d[b]
                    cv2.line(frame, tuple(pa.astype(int)), tuple(pb.astype(int)),
                             (80, 220, 80), 2)
                # HUD: 关键 3D 指标
                hud = [
                    f"mode: {'world' if world is not None else 'template'}",
                    f"hand depth (wrist): {pts3d_s[0, 2]:.0f} mm",
                    f"index tip XYZ: ({pts3d_s[8, 0]:.0f}, {pts3d_s[8, 1]:.0f}, {pts3d_s[8, 2]:.0f}) mm",
                    f"reproj err: {solver.reprojection_error(R, t, pts2d, world):.1f} px",
                ]
                for k, txt in enumerate(hud):
                    cv2.putText(frame, txt, (10, 25 + 25 * k),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                    cv2.putText(frame, txt, (10, 25 + 25 * k),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            else:
                cv2.putText(frame, "PnP failed", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            smoother.reset()  # 丢手时重置滤波器，避免回填拖影

        t_now = time.time()
        fps = 1.0 / max(t_now - t_prev, 1e-6)
        t_prev = t_now
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 140, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 140, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 100), 2)
        cv2.imshow("hand3d live", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
