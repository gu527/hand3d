"""真实相机标定采集（需要摄像头 + 一块平整的棋盘格）。

流程:
  1. 准备标定板: 打印 9x6 内角点棋盘格；没有打印机就用 scripts/gen_checkerboard_a4.py
     生成 A4 打印版，或用 scripts/gen_checkerboard.py 生成图案在平板/显示器全屏显示
  2. 运行本脚本，画面里能检出 9x6 内角点时才允许保存；采 20 张不同视角
  3. 采完自动标定，存 data/calibration.json，并打印 RMS 与内参

为什么采图时就检测角点:
  采完再统一检测的话，反光/摩尔纹造成的废片会混进来，最后只用得上不到一半的图，
  而且你要等采集结束才知道。这里必须先看到 "corners: OK 54" 才算数。

按键没反应的坑:
  OpenCV 窗口只有拿到键盘焦点时 waitKey 才收得到按键。窗口被 cmd 黑窗挡住、
  或系统没把焦点给新窗口时，按 s 完全没反应（这就是「按了没反应」的典型）。
  这一版做了三层兜底:
    1) 窗口创建后主动置顶并抢一次前台焦点
    2) 除 s 外，空格 / 回车 / S 都能保存（避开输入法与大小写）
    3) --auto 自动模式: 检出角点且与已存视角明显不同就自动存，完全不用按键

按键: s / 空格 保存一张（手动模式）   q / Esc 结束并标定
"""
import argparse
import ctypes
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hand3d.calibration import Calibrator, imwrite_unicode

ROOT = Path(__file__).resolve().parents[1]
FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
WIN = "capture  (click here first, then s / space)"


def bring_front(title):
    """把 OpenCV 窗口提到最前并抢前台焦点。抢不到也不致命，置顶属性仍生效。"""
    try:
        hwnd = ctypes.windll.user32.FindWindowW(None, title)
        if not hwnd:
            return False
        ctypes.windll.user32.ShowWindow(hwnd, 5)          # SW_SHOW
        ctypes.windll.user32.SetForegroundWindow(hwnd)
        return True
    except Exception:
        return False


def feature(corners, w, h):
    """把一组角点压成「视角指纹」。

    只用归一化坐标会把「拉近 / 拉远」当成同一个视角，所以额外拼上板子尺度与中心位置。
    """
    p = corners.reshape(-1, 2).astype(np.float64)
    c = p.mean(axis=0)
    s = np.sqrt(((p - c) ** 2).sum(axis=1).mean()) + 1e-6
    norm = (p - c) / s
    return norm, float(np.log(s)), float(c[0] / max(w, 1)), float(c[1] / max(h, 1))


def view_distance(f1, f2):
    """两个视角的差异度，>0.06 视为「换了个姿态」。"""
    n1, ls1, cx1, cy1 = f1
    n2, ls2, cx2, cy2 = f2
    if n1.shape != n2.shape:
        return 1.0
    return (float(np.abs(n1 - n2).mean()) * 2.0
            + abs(ls1 - ls2) * 0.6
            + (abs(cx1 - cx2) + abs(cy1 - cy2)) * 2.0)


def is_new_view(f, saved, thr):
    if not saved:
        return True, 1.0
    d = min(view_distance(f, g) for g in saved)
    return d > thr, d


def save_frame(frame, frames_dir, n):
    out = frames_dir / f"frame_{n:03d}.jpg"
    if not imwrite_unicode(out, frame):
        print(f"写文件失败: {out}")
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--target", type=int, default=20, help="目标张数")
    ap.add_argument("--out", default=str(ROOT / "data" / "calibration.json"))
    ap.add_argument("--frames-dir", default=str(ROOT / "data" / "calib_frames"))
    ap.add_argument("--target-mm", type=float, default=25.0, help="方格边长(mm)")
    ap.add_argument("--probe", action="store_true", help="只探测摄像头支持的分辨率，不采集")
    ap.add_argument("--auto", action="store_true",
                    help="自动模式: 检出角点且视角与已存不同就自动保存，不用按键")
    ap.add_argument("--min-change", type=float, default=0.06,
                    help="自动模式的视角差异阈值，越大越挑；卡住不动时可调小")
    ap.add_argument("--cooldown", type=float, default=0.7, help="两次保存的最小间隔(秒)")
    ap.add_argument("--min-sharp", type=float, default=40.0,
                    help="拉普拉斯方差阈值，低于它认为画面糊了，跳过保存")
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

    # 固定分辨率: 不显式设置时不同后端给的默认不同（MSMF 常给 1280x720，DSHOW 常给 640x480），
    # 标定、verify、demo 必须同一档，否则内参要缩放、深度差整数倍。
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    rw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    rh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[camera] 实际分辨率 {rw}x{rh}（标定/verify/demo 都用这一档）")

    frames_dir = Path(args.frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    for f in frames_dir.glob("frame_*.jpg"):
        f.unlink()

    calib = Calibrator(pattern_size=(9, 6), square_mm=args.target_mm)

    n_saved = 0
    last_save = 0.0
    saved_feats = []
    fronted = False
    mode = "auto" if args.auto else "manual"

    print(f"目标 {args.target} 张，模式 {mode}。")
    if args.auto:
        print("自动模式：把板移到新姿态，HUD 的 saved 数字 +1 就说明存上了，不用按任何键。")
    else:
        print("手动模式：显示 'corners: OK 54' 时按 s（或空格/回车）保存；q 结束并标定。")
    print("视角要求：远近各拍几张，左右上下各倾斜 30-45 度，四角都要覆盖到。")

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)   # 置顶，防止被 cmd 黑窗挡住
    except Exception:
        pass

    while n_saved < args.target:
        ok, frame = cap.read()
        if not ok:
            print("读不到画面")
            break
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        found, corners = cv2.findChessboardCorners(gray, (9, 6), FLAGS)

        disp = frame.copy()
        feat = None
        if found:
            corners = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            cv2.drawChessboardCorners(disp, (9, 6), corners, found)
            feat = feature(corners, w, h)
            cv2.putText(disp, f"corners: OK {len(corners)}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2)
        else:
            cv2.putText(disp, "corners: NOT FOUND - fit the whole board, avoid glare", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.putText(disp, f"saved {n_saved}/{args.target}   mode: {mode}   [q]=finish", (10, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        if not args.auto:
            cv2.putText(disp, "click this window once, then press s / space", (10, 88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        elif found and sharp < args.min_sharp:
            cv2.putText(disp, f"blurry ({sharp:.0f} < {args.min_sharp:.0f}) - hold still", (10, 88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 140, 255), 1)
        elif found and time.time() - last_save > args.cooldown:
            ok_new, d = is_new_view(feat, saved_feats, args.min_change)
            cv2.putText(disp, f"new view? d={d:.2f} (need > {args.min_change:.2f})",
                        (10, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 200, 0) if ok_new else (150, 150, 150), 1)

        cv2.imshow(WIN, disp)
        if not fronted:
            bring_front(WIN)
            fronted = True

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

        # ---- 保存判定
        want_save = False
        pressed = key in (ord("s"), ord("S"), 32, 13, 10)
        if (found and feat is not None and sharp >= args.min_sharp
                and time.time() - last_save > args.cooldown):
            if args.auto:
                want_save = is_new_view(feat, saved_feats, args.min_change)[0]
            elif pressed:
                want_save = True
        elif pressed:
            if not found:
                print("这一帧没检出角点，没保存。等出现 corners: OK 再按")
            elif sharp < args.min_sharp:
                print(f"画面偏糊（{sharp:.0f} < {args.min_sharp:.0f}），没保存。稳住再按")

        if want_save:
            if not save_frame(frame, frames_dir, n_saved):
                break
            saved_feats.append(feat)
            n_saved += 1
            last_save = time.time()
            print(f"  保存 {n_saved}/{args.target}  (画面 {w}x{h})")
            bring_front(WIN)

    cap.release()
    cv2.destroyAllWindows()

    if n_saved < 8:
        print(f"\n只采到 {n_saved} 张，标定至少要 8 张，退出。")
        print("排查顺序: 1) 板是否完整入画、四个角都可见  2) 屏幕/灯光反光  3) 方格是否正方形"
              "  4) 距离太远导致每格像素太少（拉近到 35-45cm 再试）")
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
