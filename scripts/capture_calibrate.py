"""真实相机标定流程（需要摄像头 + 一块平整的棋盘格）。

步骤:
  1. 准备标定板: 打印 9x6 内角点棋盘格（A4，贴硬板上）；
     没有打印机就用 scripts/gen_checkerboard.py 生成图案，平板/显示器全屏显示
     （屏幕显示的方格实际毫米数不准不影响 K，只影响外参尺度）
  2. 运行本脚本，按 s 采样 20 张不同视角（上下左右倾斜 + 覆盖画面四角）
  3. 自动标定并保存 data/calibration.json
"""
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hand3d.calibration import Calibrator

SAVE_DIR = Path(__file__).resolve().parents[1] / "data" / "calib_frames"


def main():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    calib = Calibrator(pattern_size=(9, 6), square_mm=25.0)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 摄像头打开失败")
        sys.exit(1)

    n_saved = 0
    n_target = 20
    last_save = 0.0
    print(f"目标: 采集 {n_target} 张棋盘格视角（按 s 采样, q 结束采集）")
    print("要点: 标板要覆盖画面不同区域，包含倾斜视角（30-45°）")

    while n_saved < n_target:
        ret, frame = cap.read()
        if not ret:
            break
        disp = frame.copy()
        cv2.putText(disp, f"saved {n_saved}/{n_target}  [s]=capture  [q]=finish",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("capture", disp)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s") and time.time() - last_save > 0.5:  # 防连按
            cv2.imwrite(str(SAVE_DIR / f"frame_{n_saved:03d}.jpg"), frame)
            n_saved += 1
            last_save = time.time()
        elif key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()

    if n_saved < 10:
        print("图片不足 10 张，退出")
        return

    print("\n开始标定...")
    calib.calibrate_from_images(SAVE_DIR)
    out = Path(__file__).resolve().parents[1] / "data" / "calibration.json"
    out.parent.mkdir(exist_ok=True)
    calib.save(out)
    print(f"\n✅ 标定结果已保存: {out}")
    print("K =")
    print(calib.K)
    print("dist =", calib.dist.ravel())


if __name__ == "__main__":
    main()
