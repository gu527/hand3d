"""验证 2: solvePnP 3D 姿态解算（合成数据自检）。

随机 100 组手部位姿 → 21 点投影 + 1px 检测噪声 → SQPNP 解算
→ 位置误差应 < 5mm、旋转误差应 < 2°。
同时展示反投影误差自检指标。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hand3d.pose3d import HandPoseSolver

K = np.array([[1400.0, 0.0, 960.0],
              [0.0, 1400.0, 540.0],
              [0.0, 0.0, 1.0]])


def main():
    solver = HandPoseSolver(K)
    r = solver.synthetic_self_test(n_trials=100, noise_px=1.0)

    print("=" * 60)
    print("测试 2: solvePnP 3D 解算 — 合成数据自检 (SQPNP)")
    print("=" * 60)
    print(f"随机位姿数    : {r['n_trials']}")
    print(f"关键点噪声    : {r['noise_px']} px (模拟 MediaPipe 检测误差)")
    print(f"位置误差 均值 : {r['pos_err_mean_mm']:.2f} mm   (验收: < 5)")
    print(f"位置误差 P95  : {r['pos_err_p95_mm']:.2f} mm")
    print(f"旋转误差 均值 : {r['rot_err_mean_deg']:.2f}°    (验收: < 2)")
    print(f"旋转误差 P95  : {r['rot_err_p95_deg']:.2f}°")
    ok = r["pos_err_mean_mm"] < 5 and r["rot_err_mean_deg"] < 2
    print(f"\n结论: PnP 链路 {'✅ 正确' if ok else '❌ 有问题'} — "
          f"1px 检测噪声下毫米级位姿恢复")

    # 演示: 单个位姿的输出含义
    import cv2
    from hand3d.hand_model import HAND_LANDMARKS_3D
    rvec = np.array([0.15, -0.1, 0.2])
    t_true = np.array([30.0, 20.0, 450.0])
    pts2d, _ = cv2.projectPoints(HAND_LANDMARKS_3D, rvec, t_true, K, None)
    R, t, pts3d = solver.solve(pts2d.reshape(-1, 2))
    print(f"\n单例演示: 手腕距相机 {t[2]:.0f} mm (真值 {t_true[2]:.0f} mm)，"
          f"反投影误差 {solver.reprojection_error(R, t, pts2d.reshape(-1, 2)):.2f} px")
    return ok


if __name__ == "__main__":
    # 退出码必须反映验收结果，否则 CI 会永远显示通过
    raise SystemExit(0 if main() else 1)
