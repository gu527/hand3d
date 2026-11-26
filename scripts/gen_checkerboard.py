"""生成 9x6 内角点棋盘格标定板图案（10x7 格）。

为什么需要它:
  capture_calibrate.py 要一块平整的棋盘格。没有打印机时，可以用手机 / 平板全屏
  显示这张图对着摄像头标定——关键不是物理尺寸准不准，而是格子必须是正方形且平整。

  数学依据: 张正友标定里，棋盘格边长 square_mm 只用于外参平移量的尺度归一化，
  不参与 K 的求解。所以屏幕显示时方格实际是 23mm 还是 27mm，都不影响 fx/fy/cx/cy
  的估计。真正会拖低精度的是: 屏幕反光、格子边界模糊、格子不均匀。

用法:
  python scripts/gen_checkerboard.py                 # 默认每格 200px -> 2000x1400
  python scripts/gen_checkerboard.py --cell-px 320   # 平板全屏时用大一点，便于识别
  python scripts/gen_checkerboard.py --invert        # 白底黑格（反光更明显，默认黑底白格也行）

产物: data/checkerboard_9x6.png
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

COLS, ROWS = 10, 7  # 方格数（内角点是 9x6）


def build(cell_px: int, invert: bool, margin_px: int) -> np.ndarray:
    w = COLS * cell_px + 2 * margin_px
    h = ROWS * cell_px + 2 * margin_px
    img = np.zeros((h, w), np.uint8)
    # 标准标定板是白底 + 黑格（黑格构成棋盘图案，白格由背景提供）；
    # 黑底白格时最外圈黑格会和背景连成一片，角点检不出来
    img[:] = 0 if invert else 255

    for r in range(ROWS):
        for c in range(COLS):
            if (r + c) % 2 == 0:
                y0 = margin_px + r * cell_px
                x0 = margin_px + c * cell_px
                img[y0:y0 + cell_px, x0:x0 + cell_px] = 255 if invert else 0
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-px", type=int, default=200)
    ap.add_argument("--margin-px", type=int, default=40, help="四周留白，防止边缘格子被裁掉")
    ap.add_argument("--invert", action="store_true", help="白底黑格")
    args = ap.parse_args()

    img = build(args.cell_px, args.invert, args.margin_px)
    out_dir = Path(__file__).resolve().parents[1] / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "checkerboard_9x6.png"
    # cv2.imwrite 写不了中文路径（会静默失败），走 imencode + 二进制写文件
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG 编码失败")
    with open(out, "wb") as f:
        f.write(buf.tobytes())

    print(f"已生成: {out}")
    print(f"尺寸 {img.shape[1]}x{img.shape[0]} px | 方格 {COLS}x{ROWS}（内角点 9x6）| 每格 {args.cell_px}px")
    print("用法:")
    print("  1) 全屏打开这张图（手机/平板/显示器都行），别缩放变形，保持格子是正方形")
    print("  2) 把屏幕当作标定板，倾斜 30-45 度，覆盖画面四角，跑 scripts/capture_calibrate.py 采 20 张")
    print("  3) 屏幕反光会拖低精度；有哑光纸打印的条件更好")
    print("  注意: 屏幕显示的方格实际毫米数不准，但这只影响外参尺度，不影响 K 的估计")


if __name__ == "__main__":
    main()
