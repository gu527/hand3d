"""真实相机标定采集（需要摄像头 + 一块平整的棋盘格）。

流程:
  1. 准备标定板: 打印 9x6 内角点棋盘格；没有打印机就用 scripts/gen_checkerboard_a4.py
     生成 A4 打印版，或用 scripts/gen_checkerboard.py 生成图案在平板/显示器全屏显示
  2. 运行本脚本，画面里能检出 9x6 内角点时才允许保存；采 20-24 张不同视角
  3. 采完自动标定，存 data/calibration.json，并打印 RMS 与内参

保存是"过了质量门才存"，不是"一动就存":
  RMS 能不能进 0.5px，主要看三件事——板够大、够清晰、视角够斜。这一版把这三条做成硬门，
  任何一条不满足都不存，HUD 直接告诉你缺哪条:
    board  板宽占画面 < 38%      -> 拉近（板小则每格只有 30-45px，角点精度不够）
    tilt   透视斜率 < 0.12       -> 倾斜到 30-45°（正面照对畸变没有约束）
    sharp  板区拉普拉斯方差 < 90  -> 开灯 / 稳住
    still  最近 6 帧质心漂移 > 3px -> 手停住 0.4 秒
  另外还要和已存帧"足够不同"（--min-change 0.15），避免把同一姿态存 20 遍。

按键: s / 空格 保存一张（手动模式）   q / Esc 结束并标定
自动模式 --auto: 质量门全过且是新姿态就自动存，完全不用按键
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
FLAGS_FAST = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
FLAGS_STRONG = FLAGS_FAST | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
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


def detect(gray, flags, subpix=True):
    found, corners = cv2.findChessboardCorners(gray, (9, 6), flags)
    if found and subpix:
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX)
    return found, corners


def board_metrics(corners, gray, w, h):
    """板宽占画面比例、透视斜率、板区清晰度。"""
    pts = corners.reshape(-1, 2)
    bw = float(pts[:, 0].max() - pts[:, 0].min()) / max(w, 1)
    slope = float(abs(np.polyfit(pts[:, 1], pts[:, 0], 1)[0]))
    x0, x1 = int(pts[:, 0].min()), int(pts[:, 0].max())
    y0, y1 = int(pts[:, 1].min()), int(pts[:, 1].max())
    roi = gray[max(y0, 0):y1, max(x0, 0):x1]
    sharp = float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size else 0.0
    return bw, slope, sharp


def board_planarity(corners):
    """板面平面度: 用单应变换拟合 54 个角点，返回残差 RMS（像素）。

    理想情况下平面板的成像严格满足一个 8 参数投影变换，残差应 <0.3px。
    实测 1.5px 以上说明"这 54 个点不在同一个平面上"——最常见原因是
    单张打印纸拿在手里，中央下垂、四边翘曲。这种弯曲 1-2mm，
    在板上 173mm 上就是 1%，倾斜拍照时投影到像面上就是 1-2px，
    并且无法被针孔+径向畸变模型吸收，直接把标定 RMS 顶到 1-2px。
    """
    src = np.mgrid[0:9, 0:6].T.reshape(-1, 2).astype(np.float64)
    dst = corners.reshape(-1, 2).astype(np.float64)
    H, _ = cv2.findHomography(src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2), 0)
    if H is None:
        return 999.0
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    e = np.linalg.norm(proj - dst, axis=1)
    return float(np.sqrt((e ** 2).mean()))


def feature(corners, w, h):
    """视角指纹: 归一化角点 + log 尺度 + 中心位置。"""
    p = corners.reshape(-1, 2).astype(np.float64)
    c = p.mean(axis=0)
    s = np.sqrt(((p - c) ** 2).sum(axis=1).mean()) + 1e-6
    return (p - c) / s, float(np.log(s)), float(c[0] / max(w, 1)), float(c[1] / max(h, 1))


def view_distance(f1, f2):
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


def is_still(hist, max_px, max_scale):
    if len(hist) < 6:
        return False
    xs = [p[0] for p in hist]
    ys = [p[1] for p in hist]
    ls = [p[2] for p in hist]
    return ((max(xs) - min(xs)) <= max_px
            and (max(ys) - min(ys)) <= max_px
            and (max(ls) - min(ls)) <= max_scale)


def save_frame(frame, frames_dir, n, quality=98):
    out = frames_dir / f"frame_{n:03d}.jpg"
    if not imwrite_unicode(out, frame, quality):
        print(f"写文件失败: {out}")
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--target", type=int, default=24, help="目标张数")
    ap.add_argument("--out", default=str(ROOT / "data" / "calibration.json"))
    ap.add_argument("--frames-dir", default=str(ROOT / "data" / "calib_frames"))
    ap.add_argument("--target-mm", type=float, default=25.0, help="方格边长(mm)")
    ap.add_argument("--probe", action="store_true", help="只探测摄像头支持的分辨率，不采集")
    ap.add_argument("--auto", action="store_true", help="自动模式: 质量门全过就自动保存")
    ap.add_argument("--min-change", type=float, default=0.15, help="与已存帧的最小姿态差")
    ap.add_argument("--cooldown", type=float, default=0.9, help="两次保存的最小间隔(秒)")
    ap.add_argument("--min-board", type=float, default=0.38, help="板宽至少占画面比例")
    ap.add_argument("--min-tilt", type=float, default=0.12, help="透视斜率下限")
    ap.add_argument("--min-sharp", type=float, default=90.0, help="板区拉普拉斯方差下限")
    ap.add_argument("--max-planar", type=float, default=0.8, help="板面平面度上限(px)，超了说明纸没贴平")
    ap.add_argument("--stable-px", type=float, default=3.0, help="静止判定的质心漂移(px)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("摄像头打开失败：检查是否被其他程序占用，或换 --camera 1")
        return 1

    if args.probe:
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
    hist = []
    fronted = False
    mode = "auto" if args.auto else "manual"

    print(f"目标 {args.target} 张，模式 {mode}。")
    print("质量门: 板宽>=%.0f%%画面  透视>=%.2f  板面平面度<=%.2fpx  清晰>=%.0f  手停稳  且与已存姿态差>%.2f"
          % (args.min_board * 100, args.min_tilt, args.max_planar, args.min_sharp, args.min_change))
    print("视角要求: 板占画面 45-65%%，左右上下各倾斜 30-45°，四个角都要覆盖。")
    print("板面必须是硬的平面: 单张 A4 拿在手里一定会弯，flat 会显示 1-2px 并拒绝保存。")
    if args.auto:
        print("自动模式: 摆好一个姿态、停住约半秒，saved 自己 +1；然后换下一个姿态。")
    else:
        print("手动模式: 质量门全绿时按 s（或空格/回车）保存；q 结束并标定。")

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass

    while n_saved < args.target:
        ok, frame = cap.read()
        if not ok:
            print("读不到画面")
            break
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = detect(gray, FLAGS_FAST)

        disp = frame.copy()
        feat = None
        gate = "none"
        info = ""

        if found:
            cv2.drawChessboardCorners(disp, (9, 6), corners, found)
            bw, slope, sharp = board_metrics(corners, gray, w, h)
            plan = board_planarity(corners)
            feat = feature(corners, w, h)
            hist.append((feat[2] * w, feat[3] * h, feat[1]))
            hist = hist[-6:]
            still = is_still(hist, args.stable_px, 0.015)

            cv2.putText(disp, f"corners OK  board {bw*100:.0f}%  tilt {slope:.2f}  flat {plan:.2f}px  sharp {sharp:.0f}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 220, 0), 2)

            if bw < args.min_board:
                gate, info = "small", f"MOVE CLOSER: board {bw*100:.0f}% < {args.min_board*100:.0f}%"
            elif slope < args.min_tilt:
                gate, info = "tilt", f"TILT MORE: {slope:.2f} < {args.min_tilt:.2f} (30-45 deg)"
            elif plan > args.max_planar:
                gate, info = "bent", (f"BOARD NOT FLAT: {plan:.2f}px > {args.max_planar:.2f}px "
                                      f"- single A4 in hand always warps, tape it to a rigid board")
            elif sharp < args.min_sharp:
                gate, info = "blur", f"SHARPER: {sharp:.0f} < {args.min_sharp:.0f} (light / hold still)"
            elif not still:
                gate, info = "moving", "HOLD STILL about 0.4 s"
            elif time.time() - last_save <= args.cooldown:
                gate, info = "cooldown", "just saved, move to next pose"
            else:
                ok_new, d = is_new_view(feat, saved_feats, args.min_change)
                if not ok_new:
                    gate, info = "repeat", f"TOO SIMILAR to saved (d={d:.2f} < {args.min_change:.2f})"
                else:
                    gate, info = "ready", f"READY (d={d:.2f}) - saving"
        else:
            cv2.putText(disp, "corners: NOT FOUND - fit the whole board, avoid glare",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            gate, info = "notfound", "no board in view"

        cv2.putText(disp, f"saved {n_saved}/{args.target}   mode: {mode}   [q]=finish", (10, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        color = (0, 220, 0) if gate == "ready" else ((0, 0, 255) if gate == "notfound" else (0, 170, 255))
        cv2.putText(disp, info, (10, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        if not args.auto:
            cv2.putText(disp, "manual: press s when READY", (10, 116),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow(WIN, disp)
        if not fronted:
            bring_front(WIN)
            fronted = True

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        pressed = key in (ord("s"), ord("S"), 32, 13, 10)

        want = gate == "ready" and (args.auto or pressed)
        if pressed and not args.auto and gate != "ready":
            print(f"没有保存：{info}")

        if want:
            # 保存前用强检测复核一遍（EXHAUSTIVE+ACCURACY），确认这张真的能用
            ok_strong, corners_s = detect(gray, FLAGS_STRONG)
            if not ok_strong:
                print("复核失败：强检测没找到角点，跳过这张")
                continue
            if not save_frame(frame, frames_dir, n_saved):
                break
            saved_feats.append(feature(corners_s, w, h))
            n_saved += 1
            last_save = time.time()
            print(f"  保存 {n_saved}/{args.target}  board {bw*100:.0f}%  tilt {slope:.2f}  "
                  f"flat {plan:.2f}px  sharp {sharp:.0f}")
            bring_front(WIN)

    cap.release()
    cv2.destroyAllWindows()

    if n_saved < 8:
        print(f"\n只采到 {n_saved} 张，标定至少要 8 张，退出。")
        print("排查顺序: 1) 板完整入画  2) 拉近到 25-30cm 让板占 45-65%  3) 倾斜到 30-45°"
              "  4) 开灯/稳住  5) 避开屏幕或灯光反光")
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
