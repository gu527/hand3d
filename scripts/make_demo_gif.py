"""把录制好的 Demo 视频转成 README 首屏用的 GIF。

用法：
    python scripts/make_demo_gif.py 录屏.mp4
    python scripts/make_demo_gif.py 录屏.mp4 --start 2 --duration 15 --fps 12 --width 720

默认输出 docs/demo.gif，控制台会打印最终体积；超过 10 MB 会给出降参建议。
只依赖 opencv + Pillow（requirements 里已有 opencv，Pillow 随 matplotlib 一起装）。
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="录屏文件（mp4 / mkv / avi 都行）")
    ap.add_argument("--out", default="docs/demo.gif")
    ap.add_argument("--start", type=float, default=0.0, help="从第几秒开始截（默认 0）")
    ap.add_argument("--duration", type=float, default=0.0, help="截多长（0 = 到结尾）")
    ap.add_argument("--fps", type=float, default=12.0, help="GIF 帧率，默认 12")
    ap.add_argument("--width", type=int, default=720, help="输出宽度，默认 720")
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

    frames = []
    idx = start_f
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    while idx < end_f:
        ok, frame = cap.read()
        if not ok:
            break
        if (idx - start_f) % step == 0:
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
    # duration 用毫秒；optimize + 256 色量化能把体积压到可接受范围
    imgs[0].save(
        out,
        save_all=True,
        append_images=imgs[1:],
        duration=int(1000 / args.fps),
        loop=0,
        optimize=True,
    )

    size_mb = out.stat().st_size / 1024 / 1024
    print(f"已写入 {out}：{len(frames)} 帧，{args.width}px 宽，{size_mb:.2f} MB")
    if size_mb > 10:
        print("体积偏大，建议：--width 560 --fps 8 --duration 12")


if __name__ == "__main__":
    main()
