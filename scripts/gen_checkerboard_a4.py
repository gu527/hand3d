"""生成 A4/A3 打印版棋盘格标定板（默认 300 dpi，1:1 打印，附 100 mm 校验尺）。

为什么单独做一版:
  原 data/checkerboard_9x6.png 是给屏幕显示的（2080×1480），直接交给打印店会被
  "适应页面"缩放到不可预期的尺寸；更糟的是非等比缩放会把方格压成长方形，
  张正友标定会解出错误内参。这一版按纸张物理尺寸排版，并附一条 100 mm 校验尺：
  打印完拿尺子量那段线，短了就是被缩放过，必须让店里改成"实际大小/100%".

打印要求:
  纸张 A4（或 A3）、缩放选"实际大小/100%"、不要勾"适应纸张/缩放以适合"、
  黑白打印、质量选高。打印后贴在硬纸板或亚克力板上压平 —— 纸弯了板就不共面。

用法:
  python scripts/gen_checkerboard_a4.py                    # A4, 每格 18 mm
  python scripts/gen_checkerboard_a4.py --paper a3 --cell-mm 26
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
COLS, ROWS = 10, 7          # 10x7 格 -> 9x6 内角点
PAPER_MM = {"a4": (210.0, 297.0), "a3": (297.0, 420.0)}
FONT = r"C:\Windows\Fonts\msyh.ttc"


def load_font(size):
    for path in (FONT, r"C:\Windows\Fonts\simhei.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default="a4", choices=list(PAPER_MM))
    ap.add_argument("--cell-mm", type=float, default=18.0, help="名义方格边长(mm)")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    w_mm, h_mm = PAPER_MM[args.paper]
    dpi = args.dpi
    W = int(round(w_mm / 25.4 * dpi))
    H = int(round(h_mm / 25.4 * dpi))

    # 用整数像素固定格子，再反推真实边长（打印出来量的才是这行字）
    cell_px = int(round(args.cell_mm / 25.4 * dpi))
    cell_real_mm = cell_px / dpi * 25.4
    board_w, board_h = cell_px * COLS, cell_px * ROWS

    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    # ---- 棋盘：白底黑格，四周留白（留白不足会让最外圈黑格与纸边连片，检不出角点）
    x0 = (W - board_w) // 2
    y0 = int(H * 0.28)
    for r in range(ROWS):
        for c in range(COLS):
            if (r + c) % 2 == 0:
                d.rectangle([x0 + c * cell_px, y0 + r * cell_px,
                             x0 + (c + 1) * cell_px - 1, y0 + (r + 1) * cell_px - 1], fill="black")

    # ---- 标题与说明
    title_y = int(H * 0.105)
    d.text((x0, title_y), "hand3d 标定板 · 内角点 9×6（10×7 格）", font=load_font(50), fill="black")
    info = load_font(28)
    line = f"每格 {cell_real_mm:.2f} mm · 板面 {board_w / dpi * 25.4:.0f}×{board_h / dpi * 25.4:.0f} mm · 打印比例必须 100%"
    d.text((x0, title_y + 68), line, font=info, fill=(55, 55, 55))
    d.text((x0, title_y + 112), "打印后贴在硬纸板上压平；板弯曲会破坏共面性，标定 RMS 会变差", font=info, fill=(55, 55, 55))

    # ---- 100 mm 校验尺
    ruler_mm = 100.0
    ruler_px = int(round(ruler_mm / 25.4 * dpi))
    ry = y0 + board_h + int(H * 0.05)
    rx = (W - ruler_px) // 2
    tick = int(0.9 * dpi / 25.4 * 5)  # 5mm 高
    d.line([rx, ry, rx + ruler_px, ry], fill="black", width=max(2, dpi // 150))
    for i in range(11):  # 每 10 mm 一个刻度
        tx = rx + int(ruler_px * i / 10.0)
        hh = tick if i % 5 == 0 else tick // 2
        d.line([tx, ry - hh, tx, ry + hh], fill="black", width=max(2, dpi // 200))
    d.text((rx, ry + tick + 14),
           f"这段应等于 {ruler_mm:.0f}.0 mm。量出来偏短 = 打印被缩放过",
           font=load_font(24), fill=(120, 20, 20))
    d.text((rx, ry + tick + 48),
           "只要方格还是正方形，内参 K 不受影响，只需把实际边长填进 --target-mm；方格被压成矩形就必须重打",
           font=load_font(21), fill=(120, 20, 20))

    # ---- 底部：采集要点
    note_y = ry + tick + 100
    notes = [
        "采集：20 张，远近各几张，左右上下各倾斜 30-45°，画面四角都要覆盖",
        "判据：HUD 显示 corners: OK 54 才按 s 保存；标定 RMS < 0.5px 为好，> 1.0px 重拍",
    ]
    for i, t in enumerate(notes):
        d.text((x0, note_y + i * 40), t, font=load_font(23), fill=(60, 60, 60))

    out_base = Path(args.out) if args.out else ROOT / "data" / f"checkerboard_{args.paper}"
    out_base.parent.mkdir(parents=True, exist_ok=True)
    png = out_base.with_suffix(".png")
    pdf = out_base.with_suffix(".pdf")
    img.save(png, dpi=(dpi, dpi))
    img.save(pdf, "PDF", resolution=float(dpi))

    print(f"页面 {W}×{H}px @ {dpi}dpi = {w_mm:.0f}×{h_mm:.0f}mm")
    print(f"格子 {cell_px}px = {cell_real_mm:.3f}mm，板面 {board_w}×{board_h}px")
    print(f"校验尺 {ruler_px}px = {ruler_px / dpi * 25.4:.2f}mm")
    print(f"输出: {png}")
    print(f"      {pdf}")


if __name__ == "__main__":
    main()
