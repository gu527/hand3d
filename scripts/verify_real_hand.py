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
  相对误差 < 5%  → 尺度可信（引用时注明「卷尺真值 n 帧」）
  5%-15%         → 仅够内部调试，不宜作为对外结论
  > 15%          → 3D 目标点尺度有问题，先查 world landmarks / 标定

两个必须记住的口径:
  1) 卷尺量的是「镜头 → 手腕（腕关节点 0）」的直线距离，不是到手心。量手心会
     系统性多几厘米，误差直接吃掉 5% 的判读区间。
  2) 没给 --calib 时内参是 0.87*W 估算的，这种情况下无论百分比多好看，都不能
     作为精度结论。需要可信尺度，先跑 scripts/capture_calibrate.py 拿真实 K。
"""
import argparse
import contextlib
import ctypes
import io
import json
import sys
import time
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
    print("[calib] ⚠ 无标定文件，用 0.87*W 估算内参；这个内参下量出的尺度不能作为精度结论")
    return np.array([[0.87 * w, 0, w / 2], [0, 0.87 * w, h / 2], [0, 0, 1]], np.float64), None, False


def bring_front(title):
    """把 OpenCV 窗口提到最前并抢前台焦点。

    cv2.waitKey 只能收到本窗口的键事件，窗口没焦点时按 s 完全没反应（不报错、不打印）。
    这台机器上 nanWindow 默认不抢焦点，所以必须显式来一次。
    """
    try:
        hwnd = ctypes.windll.user32.FindWindowW(None, title)
        if not hwnd:
            return False
        ctypes.windll.user32.ShowWindow(hwnd, 5)
        ctypes.windll.user32.SetForegroundWindow(hwnd)
        return True
    except Exception:
        return False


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
        # 只报到 0.1%：小于 0.05% 一律写 <0.1%，"0.0%"在技术面里等于数字是编的
        err_txt = "<0.1%" if err < 0.05 else f"{err:.1f}%"
        print(f"卷尺真值 {truth_mm} mm | 相对误差 {err_txt}", end="  ")
        if not calibrated:
            print("→ 内参估算，无论百分比多少都不能作为精度结论；先跑 capture_calibrate.py")
        elif err < 5:
            print("→ 尺度可信（注明真值来源与帧数）")
        elif err < 15:
            print("→ 只够内部调试")
        else:
            print("→ 尺度有问题，先查 3D 目标点与标定")
    else:
        print("没给 --truth-mm，只能看帧间稳定性")


def report_to_file(text, n, truth_mm, calib):
    """把报告追加到 data/verify_report.txt（不覆盖，便于多距离对比）。"""
    out = Path(__file__).resolve().parents[1] / "data" / "verify_report.txt"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        header = f"# {stamp} | n={n} | truth={truth_mm or '未给'}mm | calib={calib or '估算'}"
        with open(str(out), "a", encoding="utf-8") as f:
            f.write(header + "\n" + text.strip() + "\n\n")
        print(f"[report] 已追加到 {out}")
    except Exception as e:
        print(f"[report] 写文件失败: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--truth-mm", type=float, default=0)
    ap.add_argument("--calib")
    ap.add_argument("--auto", action="store_true", help="自动累计：手稳住就自动存，不用按键")
    ap.add_argument("--interval", type=float, default=0.25, help="自动模式的保存间隔(秒)")
    ap.add_argument("--warmup", type=float, default=10.0,
                    help="手进入画面后的准备倒计时(秒)，期间不计数，给量卷尺和摆位的时间")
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

    WIN = "verify real hand  (click here first, then s / space)"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass
    fronted = False
    hist = []              # [(时间戳, wrist_z)]
    last_save = 0.0
    first_hand_t = None    # 第一次检测到手的时刻，倒计时从这里开始
    last_hand_t = 0.0      # 最后一次检测到手的时刻
    start_count = False

    print(f"目标 {args.frames} 帧 | 卷尺真值 {args.truth_mm or '未给'} mm")
    print("手动: 在窗口里按 s / 空格 / 回车 保存一帧，q 结束")
    if args.auto:
        print(f"自动: 手进入画面后先给 {args.warmup:.0f} 秒准备时间（量卷尺、摆位置），"
              f"倒计时结束才开始计数；按空格可提前开始")

    while len(samples) < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        m = measure(frame, detector, solver)
        ready = False
        stable = False

        if m:
            last_hand_t = now
            if first_hand_t is None:
                first_hand_t = now
            hist.append((now, m["wrist_z"]))
            hist = [x for x in hist if now - x[0] <= 1.6]      # 只保留最近 1.6 秒
            if len(hist) >= 8:
                zr = max(x[1] for x in hist) - min(x[1] for x in hist)
                # 必须"稳定持续 1.2 秒"才算稳，6 帧 0.2 秒的判据太松（手还没动就被判稳）
                stable = zr <= 15.0 and (now - hist[0][0]) >= 1.2
            ready = start_count and stable

            cv2.putText(frame, f"wrist {m['wrist_z']:.0f}mm  rmse {m['rmse']:.1f}px",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 220, 0), 2)
            if not start_count:
                left = max(0.0, args.warmup - (now - first_hand_t))
                cv2.putText(frame, f"GET READY: {left:.0f}s  - measure now, [space] = start",
                            (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
            elif not stable:
                cv2.putText(frame, "HOLD STEADY about 1 s", (10, 56),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
        else:
            hist.clear()
            if now - last_hand_t > 1.5:
                first_hand_t = None      # 手离开画面超过 1.5 秒，倒计时重来
            cv2.putText(frame, "no hand / PnP failed - show palm, whole hand in frame",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 255), 2)

        if start_count:
            cv2.putText(frame, "COUNTING" if args.auto else "MANUAL",
                        (10, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 1)

        cv2.putText(frame, f"saved {len(samples)}/{args.frames}   [s]=save  [q]=finish",
                    (10, frame.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.imshow(WIN, frame)
        if not fronted:
            bring_front(WIN)
            fronted = True

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

        if key == 32 and not start_count:
            start_count = True
            if first_hand_t is None:
                first_hand_t = now
            print("开始计数（空格）")
            pressed = False
        else:
            pressed = key in (ord("s"), ord("S"), 32, 13, 10)

        if pressed and m is None:
            print("按键收到了，但这一帧没检测到手 / PnP 失败，没保存（把手放进画面、掌心朝镜头）")
        elif pressed and m is not None:
            samples.append(m)
            print(f"  保存 {len(samples)}/{args.frames}  wrist {m['wrist_z']:.0f}mm  rmse {m['rmse']:.1f}px")
        elif args.auto and ready and now - last_save >= args.interval:
            samples.append(m)
            last_save = now
            print(f"  自动保存 {len(samples)}/{args.frames}  wrist {m['wrist_z']:.0f}mm  rmse {m['rmse']:.1f}px")

    cap.release()
    cv2.destroyAllWindows()
    if samples:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            report(samples, args.truth_mm, calibrated)
        text = buf.getvalue()
        print(text, end="")
        report_to_file(text, len(samples), args.truth_mm, args.calib)
    else:
        print("一帧都没采到。检查: 手是否整个在画面内、掌心朝镜头、光够不够")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
