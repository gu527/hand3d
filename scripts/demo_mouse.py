"""虚拟鼠标 Demo: 手势 → 光标控制 + 捏合点击。

用法:
    python scripts/demo_mouse.py [--calib data/calibration.json] [--control]

默认预览模式（光标画在画面上）；--control 需要 pip install pyautogui。

设计要点（工程细节）:
  1. 光标映射用食指尖相对手腕的 3D 位移（交互盒 -80~80 × -30~130 mm），
     而非 2D 像素坐标 —— 手整体平移不会带动光标，且 3D 已经过 One Euro 滤波。
  2. 捏合期间光标冻结（click-hold freeze），否则按下时手部微动会拖拽误触。
  3. 映射后加 1 层慢速 One Euro —— 交互盒放大了位移，需要额外平滑。
  4. 捏合事件 = PinchDetector 上升沿(开→捏)，只在上沿触发一次点击。
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hand3d.calibration import Calibrator
from hand3d.filtering import LandmarkSmoother, OneEuroFilter
from hand3d.gestures import GestureStabilizer, PinchDetector, classify
from hand3d.hand_model import HAND_CONNECTIONS
from hand3d.keypoint import HandKeypointDetector
from hand3d.pose3d import HandPoseSolver

# 交互盒: 食指尖相对手腕的 3D 位移范围 (mm)
BOX_X = (-80.0, 80.0)
BOX_Y = (-30.0, 130.0)


def map_to_screen(rel_x, rel_y, screen_w, screen_h):
    """交互盒线性映射到屏幕，超界裁剪。"""
    x = np.clip((rel_x - BOX_X[0]) / (BOX_X[1] - BOX_X[0]), 0.0, 1.0)
    y = np.clip((rel_y - BOX_Y[0]) / (BOX_Y[1] - BOX_Y[0]), 0.0, 1.0)
    return int(x * (screen_w - 1)), int(y * (screen_h - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="data/calibration.json")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--control", action="store_true",
                    help="真实控制鼠标 (需 pyautogui)，默认预览模式")
    args = ap.parse_args()

    mouse = None
    if args.control:
        import pyautogui
        pyautogui.FAILSAFE = True  # 甩到左上角紧急中止
        mouse = pyautogui

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("❌ 摄像头打开失败")
        sys.exit(1)
    ret, frame = cap.read()
    if not ret:
        print("❌ 无法读取画面")
        sys.exit(1)
    h, w = frame.shape[:2]
    screen_w, screen_h = (1920, 1080) if mouse is None else mouse.size()

    if Path(args.calib).exists():
        calib = Calibrator.load(args.calib)
        K, dist = calib.K, calib.dist
        print(f"[mouse] 已加载标定: rms={calib.rms:.3f}px")
    else:
        fx = 0.866 * w
        K = np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1.0]])
        dist = None
        print("[mouse] ⚠ 未标定，使用默认内参（精度下降）")

    detector = HandKeypointDetector()
    solver = HandPoseSolver(K, dist)
    smoother = LandmarkSmoother(mode="one_euro", freq=30.0, min_cutoff=1.0, beta=0.02)
    pinch_det = PinchDetector()
    stab = GestureStabilizer(votes=5)
    smooth_x = OneEuroFilter(freq=30.0, min_cutoff=0.6, beta=0.005)
    smooth_y = OneEuroFilter(freq=30.0, min_cutoff=0.6, beta=0.005)

    cursor = (screen_w // 2, screen_h // 2)
    was_pinching = False
    t_prev = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        pts2d, _ = detector.detect(frame)
        if pts2d is not None:
            R, t, pts3d = solver.solve(pts2d, use_ransac=True)
            if pts3d is not None:
                pts3d_s = smoother(pts3d)
                g = classify(pts3d_s)
                gesture = stab.update(g.name)
                pinching = pinch_det.update(g.pinch_mm)

                # 光标 = 食指尖相对手腕位移 → 交互盒 → 屏幕
                rel = pts3d_s[8] - pts3d_s[0]
                if not pinching:  # 捏合冻结: 按下时不移动光标
                    sx = smooth_x.filter(rel[0])
                    sy = smooth_y.filter(rel[1])
                    cursor = map_to_screen(sx, sy, screen_w, screen_h)
                    if mouse is not None:
                        mouse.moveTo(cursor[0], cursor[1])

                # 上升沿触发点击
                if pinching and not was_pinching and mouse is not None:
                    mouse.click()
                was_pinching = pinching

                # ---- HUD ----
                for i, (x, y) in enumerate(pts2d):
                    cv2.circle(frame, (int(x), int(y)), 4, (0, 200, 255), -1)
                for a, b in HAND_CONNECTIONS:
                    cv2.line(frame, tuple(pts2d[a].astype(int)),
                             tuple(pts2d[b].astype(int)), (80, 220, 80), 2)
                hud = [
                    f"gesture: {gesture}",
                    f"pinch: {'ON' if pinching else 'off'} ({g.pinch_mm:.0f}mm, "
                    f"freeze={pinching})",
                    f"cursor: {cursor}",
                    f"depth: {pts3d_s[0, 2]:.0f} mm",
                ]
                for k, txt in enumerate(hud):
                    cv2.putText(frame, txt, (10, 25 + 25 * k),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                    cv2.putText(frame, txt, (10, 25 + 25 * k),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                # 预览模式画虚拟光标
                if mouse is None:
                    px = int(cursor[0] / screen_w * w)
                    py = int(cursor[1] / screen_h * h)
                    color = (0, 0, 255) if pinching else (255, 180, 0)
                    cv2.circle(frame, (px, py), 12 if pinching else 8, color, -1)
        else:
            smoother.reset()
            was_pinching = False

        t_now = time.time()
        fps = 1.0 / max(t_now - t_prev, 1e-6)
        t_prev = t_now
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 140, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 140, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 100), 2)
        cv2.imshow("hand3d virtual mouse (q=quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
