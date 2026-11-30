"""把录制好的 Demo 视频转成 README 首屏用的 GIF。

用法：
    python scripts/make_demo_gif.py 录屏.mp4
    python scripts/make_demo_gif.py 录屏.mp4 --start 5 --duration 12 --fps 8 --width 560
    python scripts/make_demo_gif.py 录屏.mp4 --denoise nlm --crop none

默认输出 docs/demo.gif，控制台会打印最终体积；超过 10 MB 会给出降参建议。
只依赖 opencv + Pillow（opencv 在 requirements 里，Pillow 随 matplotlib 一起装）。

Win+G 录窗口时常把窗口外的桌面录成纯黑边，--crop auto（默认）会自动裁掉。
GIF 体积大头是相机噪点：--denoise median（默认，很快）能压掉三到四成，
--denoise nlm 更干净但每帧约 1 秒，只在追求画质时用。
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def detect_content_box(frame, tol=8, min_ratio=0.95):
    """找出画面里非纯黑区域的边界框，返回 (x, y, w, h)；几乎占满则返回 None。"""
    mask = frame.max(axis=2) > tol
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return None
    h, w = frame.shape[:2]
    x0, y0 = int(cols[0]), int(rows[0])
    x1, y1 = int(cols[-1]) + 1, int(rows[-1]) + 1
    if (x1 - x0) * (y1 - y0) >= min_ratio * w * h:
        return None
    x1 -= (x1 - x0) % 2  # 宽高取偶数，缩放时少一次插值误差
    y1 -= (y1 - y0) % 2
    return x0, y0, x1 - x0, y1 - y0


def denoise(frame, mode):
    if mode == "median":
        return cv2.medianBlur(frame, 3)
    if mode == "nlm":
        return cv2.fastNlMeansDenoisingColored(frame, None, 4, 4, 5, 12)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="录屏文件（mp4 / mkv / avi 都行）")
    ap.add_argument("--out", default="docs/demo.gif")
    ap.add_argument("--start", type=float, default=0.0, help="从第几秒开始截（默认 0）")
    ap.add_argument("--duration", type=float, default=0.0, help="截多长（0 = 到结尾）")
    ap.add_argument("--fps", type=float, default=12.0, help="GIF 帧率，默认 12；8 更省体积")
    ap.add_argument("--width", type=int, default=720, help="输出宽度，默认 720")
    ap.add_argument(
        "--crop",
        default="auto",
        help='裁剪：auto=自动去掉纯黑边（Win+G 录窗口常见）| none | "x,y,w,h"',
    )
    ap.add_argument("--denoise", default="median", choices=["none", "median", "nlm"],
                    help="去噪方式，默认 median")
    ap.add_argument("--colors", type=int, default=64, help="调色板颜色数，0 = 不量化（体积大）")
    ap.add_argument("--quantize", default="adaptive", choices=["adaptive", "global"],
                    help="adaptive=每帧独立调色板（默认）；global=共用中位帧调色板")
    args = ap.parse_args()

    src = Path(args.video)
    if not src.exists():
        raise SystemExit(f"找不到视频：{src}")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"打不开视频：{src}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = int(args.start * src_fps)
    end_f = total if args.duration <= 0 else min(total, int((args.start + args.duration) * src_fps))
    step = max(1, int(round(src_fps / args.fps)))

    # 先探一帧定裁剪框：Win+G 录窗口常把窗口外的桌面录成纯黑边
    crop_box = None
    mode = args.crop.strip().lower()
    if mode == "auto":
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, start_f + int(src_fps)))
        ok, probe = cap.read()
        if ok:
            crop_box = detect_content_box(probe)
    elif mode != "none":
        crop_box = tuple(int(v) for v in args.crop.split(","))
        if len(crop_box) != 4:
            raise SystemExit('--crop 格式应为 "x,y,w,h" 或 auto / none')

    frames = []
    idx = start_f
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    while idx < end_f:
        ok, frame = cap.read()
        if not ok:
            break
        if (idx - start_f) % step == 0:
            if crop_box:
                x, y, cw, ch = crop_box
                frame = frame[y:y + ch, x:x + cw]
            frame = denoise(frame, args.denoise)
            h, w = frame.shape[:2]
            if w > args.width:
                nh = int(h * args.width / w)
                frame = cv2.resize(frame, (args.width, nh), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()

    if not frames:
        raise SystemExit("没截到任何帧，检查 --start / --duration")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    imgs = [Image.fromarray(f) for f in frames]

    if args.colors > 0:
        palette = None
        if args.quantize == "global":
            palette = imgs[len(imgs) // 2].quantize(colors=args.colors, method=Image.Quantize.MEDIANCUT)
        quantized = []
        for im in imgs:
            if palette is not None:
                quantized.append(im.quantize(palette=palette, dither=Image.Dither.NONE))
            else:
                quantized.append(im.quantize(colors=args.colors, method=Image.Quantize.MEDIANCUT,
                                            dither=Image.Dither.NONE))
        imgs = quantized

    # duration 用毫秒；GIF 的无人区帧会撑大体积，所以默认给 8 fps 而不是 30
    imgs[0].save(
        out,
        save_all=True,
        append_images=imgs[1:],
        duration=int(1000 / args.fps),
        loop=0,
        optimize=args.colors <= 0,
    )

    size_mb = out.stat().st_size / 1024 / 1024
    box = f"，裁剪 {crop_box}" if crop_box else ""
    print(f"已写入 {out}：{len(frames)} 帧，{imgs[0].width}px 宽，{size_mb:.2f} MB{box}")
    if size_mb > 10:
        print("体积偏大，建议：--width 520 --fps 8 --duration 12")


if __name__ == "__main__":
    main()
