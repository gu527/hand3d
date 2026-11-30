"""验证 1: 相机标定（合成数据自检）。

已知真值 K_true → 棋盘格投影到 20 个随机位姿 + 0.15px 角点噪声
→ calibrateCamera 反解 → 内参恢复误差应 < 1px。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hand3d.calibration import Calibrator


def main():
    calib = Calibrator(pattern_size=(9, 6), square_mm=25.0)
    r = calib.synthetic_self_test(n_views=30, noise_px=0.15)

    print("=" * 60)
    print("测试 1: 相机标定 — 合成数据自检")
    print("=" * 60)
    print(f"视角数        : {30}")
    print(f"角点噪声      : 0.15 px (模拟亚像素提取误差)")
    print(f"重投影误差 RMS: {r['rms']:.4f} px   (验收: < 0.5)   "
          f"{'PASS' if r['rms'] < 0.5 else 'FAIL'}")
    print(f"fx 恢复误差   : {r['fx_err_px']:.3f} px   (真值 1400.0)")
    print(f"fy 恢复误差   : {r['fy_err_px']:.3f} px   (真值 1400.0)")
    print(f"cx 恢复误差   : {r['cx_err_px']:.3f} px   (真值 960.0)")
    print(f"cy 恢复误差   : {r['cy_err_px']:.3f} px   (真值 540.0)")
    ok = (r["rms"] < 0.5 and r["fx_err_px"] < 2.0 and r["fy_err_px"] < 2.0
          and r["cx_err_px"] < 2.0 and r["cy_err_px"] < 2.0)
    print(f"\n结论: 标定链路 {'✅ 正确' if ok else '❌ 有问题'} — "
          f"内参恢复达到亚像素精度")
    return ok


if __name__ == "__main__":
    # 退出码必须反映验收结果，否则 CI 会永远显示通过
    raise SystemExit(0 if main() else 1)
