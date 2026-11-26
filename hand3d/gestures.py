"""手势分类模块 — 基于手指卷曲度的规则分类器。

技术要点（面试常问）:
  1. 为什么用几何规则而非神经网络分类:
     - 3D 坐标下手指"伸展/弯曲"是强几何特征（卷曲度双峰分布），规则即可达 95%+ 准确率
     - 零训练数据、零推理延迟、可解释；后续升级 MLP 只需换 classify 这一层
  2. 卷曲度定义: curl = |tip - mcp| / |pip - mcp|
     - 伸展: ≈ 2.0~2.5; 弯曲: ≈ 0.4 → 阈值 1.4，双峰间隔大、天然鲁棒
     - 用 3D 距离而非 2D 像素距离，对手掌朝向变化不敏感（PnP 的价值体现）
  3. 捏合检测用滞回阈值（hysteresis）: 进入 < 35mm、退出 > 55mm
     - 单阈值会在边界抖动导致连点；双阈值+状态锁存是工程标配
  4. 手势识别要求连续 N 帧一致才切换（时序投票），滤除过渡帧误判。
"""

from dataclasses import dataclass

import numpy as np

from .hand_model import HAND_LANDMARKS_3D

FINGER_CHAINS = {
    "thumb": (1, 2, 3, 4),    # (MCP, PIP, DIP, TIP) 拇指对应 CMC/MCP/IP/TIP
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

CURL_THRESHOLD = 1.4          # 卷曲度阈值: > 1.4 判伸展
PINCH_CLOSE_MM = 35.0         # 捏合进入阈值
PINCH_OPEN_MM = 55.0          # 捏合退出阈值（滞回）


def finger_curl(pts3d, finger):
    """单指卷曲度: |tip-mcp| / |pip-mcp|。伸展≈2.2，弯曲≈0.4。"""
    mcp, pip, _, tip = (np.asarray(pts3d)[i] for i in FINGER_CHAINS[finger])
    len_pip = np.linalg.norm(pip - mcp)
    len_tip = np.linalg.norm(tip - mcp)
    return float(len_tip / max(len_pip, 1e-6))


@dataclass
class GestureResult:
    name: str                       # fist/point/two/three/four/five/ok/none
    extended: dict                  # 各手指伸展布尔值
    curls: dict                     # 各手指卷曲度
    pinch_mm: float                 # 拇指尖-食指尖距离


def classify(pts3d):
    """对 21×3 关键点做手势分类（单帧）。"""
    pts3d = np.asarray(pts3d, dtype=np.float64)
    curls = {f: finger_curl(pts3d, f) for f in FINGER_CHAINS}
    extended = {f: curls[f] > CURL_THRESHOLD for f in FINGER_CHAINS}
    pinch_mm = float(np.linalg.norm(pts3d[4] - pts3d[8]))

    n_ext = sum(extended[f] for f in ("index", "middle", "ring", "pinky"))
    mrf_ext = extended["middle"] and extended["ring"] and extended["pinky"]

    if mrf_ext and pinch_mm < PINCH_CLOSE_MM and not extended["index"]:
        name = "ok"
    elif all(extended.values()):
        name = "five"
    elif not any(extended.values()):
        name = "fist"
    elif n_ext == 4:
        name = "four"
    elif n_ext == 3 and extended["index"] and extended["middle"] and extended["ring"]:
        name = "three"
    elif n_ext == 2 and extended["index"] and extended["middle"]:
        name = "two"
    elif n_ext == 1 and extended["index"]:
        name = "point"
    else:
        name = "none"
    return GestureResult(name=name, extended=extended, curls=curls, pinch_mm=pinch_mm)


class PinchDetector:
    """滞回捏合检测器 + 连续帧投票防抖。"""

    def __init__(self, close_mm=PINCH_CLOSE_MM, open_mm=PINCH_OPEN_MM, votes=3):
        self.close_mm, self.open_mm, self.votes_needed = close_mm, open_mm, votes
        self.is_pinching = False
        self._votes = 0
        self._last_raw = False

    def update(self, pinch_mm):
        """输入本帧捏合距离，返回稳定后的捏合状态。

        滞回区间 (close_mm, open_mm) 内维持上一帧判决，
        避免投票期间的阈值抖动导致状态反复重置。
        """
        if pinch_mm < self.close_mm:
            raw = True
        elif pinch_mm > self.open_mm:
            raw = False
        else:
            raw = self._last_raw
        if raw == self._last_raw:
            self._votes += 1
        else:
            self._votes = 1
            self._last_raw = raw
        if self._votes >= self.votes_needed:
            self.is_pinching = raw
        return self.is_pinching


class GestureStabilizer:
    """手势名时序投票: 连续 N 帧一致才切换输出。"""

    def __init__(self, votes=5):
        self.votes_needed = votes
        self._cand, self._count, self.current = None, 0, "none"

    def update(self, name):
        if name == self._cand:
            self._count += 1
        else:
            self._cand, self._count = name, 1
        if self._count >= self.votes_needed and name != self.current:
            self.current = name
        return self.current
