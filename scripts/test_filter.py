"""验证 3: 时序滤波（静止抖动 + 阶跃响应）。

场景 A: 指尖真实位置静止，观测加 σ=3px 噪声 → 滤波后 std 应降 > 60%
场景 B: 位置阶跃 100px → 统计收敛到 ±2px 内所需帧数（延迟代价）
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hand3d.filtering import OneEuroFilter, KalmanFilter1D


def jitter_test(noise_std=3.0, n=500, seed=0):
    rng = np.random.default_rng(seed)
    obs = 500.0 + rng.normal(0, noise_std, n)  # 静止指尖 + 检测噪声

    one = OneEuroFilter(freq=30.0, min_cutoff=1.0, beta=0.02)
    kal = KalmanFilter1D(process_noise=1e2, meas_noise=noise_std ** 2)
    f_one = np.array([one.filter(x) for x in obs])
    f_kal = np.array([kal.filter(x) for x in obs])

    return {
        "raw_std": float(np.std(obs)),
        "one_euro_std": float(np.std(f_one)),
        "kalman_std": float(np.std(f_kal)),
    }


def step_test(step=100.0, noise_std=3.0, n=300, seed=1):
    rng = np.random.default_rng(seed)
    truth = np.zeros(n)
    truth[n // 3:] = step
    obs = truth + rng.normal(0, noise_std, n)

    one = OneEuroFilter(freq=30.0, min_cutoff=1.0, beta=0.02)
    kal = KalmanFilter1D(process_noise=1e2, meas_noise=noise_std ** 2)
    f_one = np.array([one.filter(x) for x in obs])
    f_kal = np.array([kal.filter(x) for x in obs])

    def settle_frames(filtered, target):
        idx = np.where(np.arange(n) >= n // 3)[0]
        for i in idx:
            if abs(filtered[i] - target) < 2.0 and np.all(np.abs(filtered[i:i + 5] - target) < 2.0):
                return i - n // 3
        return n

    return {
        "one_euro_settle": settle_frames(f_one, step),
        "kalman_settle": settle_frames(f_kal, step),
    }


def main():
    print("=" * 60)
    print("测试 3: 时序滤波 — 静止抖动 + 阶跃响应")
    print("=" * 60)
    j = jitter_test()
    s = step_test()
    red_one = (1 - j["one_euro_std"] / j["raw_std"]) * 100
    red_kal = (1 - j["kalman_std"] / j["raw_std"]) * 100

    print(f"[场景A 静止抖动] 观测噪声 σ = 3 px, 500 帧")
    print(f"  无滤波     std = {j['raw_std']:.2f} px")
    print(f"  One Euro   std = {j['one_euro_std']:.2f} px  (↓ {red_one:.0f}%)  (验收: > 60%)")
    print(f"  卡尔曼Q=1e2 std = {j['kalman_std']:.2f} px  (↓ {red_kal:.0f}%)")

    print(f"\n[场景B 阶跃响应] 位置突跳 100 px 后收敛到 ±2px")
    print(f"  One Euro    收敛耗时 = {s['one_euro_settle']} 帧 (~{s['one_euro_settle'] / 30:.2f}s)")
    print(f"  卡尔曼Q=1e2 收敛耗时 = {s['kalman_settle']} 帧 (~{s['kalman_settle'] / 30:.2f}s)")

    print(f"\n[卡尔曼 Q 参数权衡扫描] 抖动抑制 vs 响应延迟 (二者不可兼得)")
    print(f"  {'Q':>8}  {'抖动std':>8}  {'抑制率':>6}  {'阶跃收敛':>10}")
    rng = np.random.default_rng(0)
    n = 500
    obs = 500.0 + rng.normal(0, 3.0, n)
    truth = np.zeros(300)
    truth[100:] = 100.0
    obs2 = truth + rng.normal(0, 3.0, 300)
    for q in [1e1, 3e1, 1e2, 3e2]:
        kal = KalmanFilter1D(process_noise=q, meas_noise=9.0)
        f = np.array([kal.filter(x) for x in obs])
        kal2 = KalmanFilter1D(process_noise=q, meas_noise=9.0)
        f2 = np.array([kal2.filter(x) for x in obs2])
        settle = 300
        for i in range(100, 300):
            if abs(f2[i] - 100) < 2 and np.all(np.abs(f2[i:i + 5] - 100) < 2):
                settle = i - 100
                break
        red = 100 * (1 - np.std(f) / 3.04)
        print(f"  {q:8.0f}  {np.std(f):6.2f}px  ↓{red:4.0f}%  {settle:4d}帧 ({settle / 30:.2f}s)")

    ok = red_one > 60
    print(f"\n结论: 滤波模块 {'✅ 达标' if ok else '❌ 未达标'}")
    print(f"  - One Euro: 抖动↓{red_one:.0f}% + 收敛仅 {s['one_euro_settle']} 帧 → 工程首选")
    print(f"  - 卡尔曼:   抖动↓60% 需 Q=1e1, 代价是 1.6s 延迟 → 单点跟踪场景不占优,")
    print(f"    但支持多传感器融合扩展(RGB-D), 保留在框架中")
    return ok


if __name__ == "__main__":
    # 退出码必须反映验收结果，否则 CI 会永远显示通过
    raise SystemExit(0 if main() else 1)
