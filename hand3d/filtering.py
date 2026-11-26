"""时序滤波模块 — One Euro Filter 与恒速卡尔曼滤波。

技术要点（面试常问）:
  1. 为什么需要滤波: 关键点检测是逐帧独立的，噪声 σ≈1-3px，
     直接用 3D 坐标控制光标/机械臂会出现高频抖动。
  2. One Euro Filter (Casiez et al., CHI'12):
     - 自适应低通: 速度慢 → 截止频率低 → 平滑狠; 速度快 → 截止频率高 → 延迟小
     - 只有 2 个参数 (fc, beta)，调参比卡尔曼容易，工程上对手部跟踪效果最好
  3. 恒速卡尔曼 (constant-velocity KF):
     - 状态 [x, v], 预测: x' = x + v·dt; 更新: 用观测残差 + 卡尔曼增益加权
     - Q(过程噪声)大 → 响应快但滤不干净; R(观测噪声)大 → 平滑但延迟大
     - 21 点 × 3 维独立跑 1D KF 是工程上常见的简化（忽略相关性，但够用）
  4. 评价指标: 静止抖动(std)↓ + 阶跃响应延迟(帧)↓，两者是权衡关系。
"""

import math

import numpy as np


class OneEuroFilter:
    """1D One Euro Filter。对每个坐标分量各建一个实例。"""

    def __init__(self, freq=30.0, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0

    @staticmethod
    def _alpha(cutoff, freq):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te = 1.0 / freq
        return 1.0 / (1.0 + tau / te)

    def filter(self, x):
        if self.x_prev is None:
            self.x_prev = x
            return x
        dx = (x - self.x_prev) * self.freq
        a_d = self._alpha(self.d_cutoff, self.freq)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, self.freq)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev = x_hat, dx_hat
        return x_hat


class KalmanFilter1D:
    """1D 恒速卡尔曼滤波。状态向量 [位置, 速度]。"""

    def __init__(self, process_noise=1e2, meas_noise=9.0, dt=1.0 / 30.0):
        # 状态: [x, v]
        self.x = None            # 2x1 状态
        self.P = np.eye(2) * 1e4  # 协方差，初始不确定度大
        self.F = np.array([[1.0, dt], [0.0, 1.0]])   # 状态转移
        self.H = np.array([[1.0, 0.0]])              # 只观测位置
        self.q = process_noise   # 过程噪声（加速度方差）
        self.r = meas_noise      # 观测噪声（检测方差 σ²=3²=9）

    def filter(self, z):
        if self.x is None:
            self.x = np.array([[z], [0.0]])
            return z
        # --- 预测 ---
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.q * np.array(
            [[self.F[0, 1] ** 2 / 3, self.F[0, 1] / 2],
             [self.F[0, 1] / 2, 1.0]]
        )
        # --- 更新 ---
        y = z - (self.H @ self.x)[0, 0]                    # 残差
        S = (self.H @ self.P @ self.H.T)[0, 0] + self.r    # 残差方差
        K_gain = (self.P @ self.H.T) / S                   # 卡尔曼增益 2x1
        self.x = self.x + K_gain * y
        I_KH = np.eye(2) - K_gain @ self.H
        self.P = I_KH @ self.P @ I_KH.T
        return float(self.x[0, 0])


class LandmarkSmoother:
    """对 21×3 关键点整体平滑（每坐标独立滤波器）。"""

    def __init__(self, mode="one_euro", **kwargs):
        self.mode = mode
        self.kwargs = kwargs
        self._filters = None

    def reset(self):
        self._filters = None

    def __call__(self, pts):
        """pts: (21, 3) → 滤波后 (21, 3)"""
        pts = np.asarray(pts, dtype=np.float64)
        if self._filters is None:
            if self.mode == "one_euro":
                self._filters = [[OneEuroFilter(**self.kwargs) for _ in range(3)]
                                 for _ in range(pts.shape[0])]
            else:
                self._filters = [[KalmanFilter1D(**self.kwargs) for _ in range(3)]
                                 for _ in range(pts.shape[0])]
        out = pts.copy()
        for i in range(pts.shape[0]):
            for j in range(3):
                out[i, j] = self._filters[i][j].filter(pts[i, j])
        return out
