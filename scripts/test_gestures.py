"""验证 4: 手势分类 — 合成姿态单元测试。

构造 7 种合成手部姿态（在张开模板上弯曲指定手指），验证规则分类器输出。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hand3d.gestures import (FINGER_CHAINS, GestureStabilizer,
                             PinchDetector, classify)
from hand3d.hand_model import HAND_LANDMARKS_3D


def curl_finger(pts, finger, factor=0.4):
    """把指定手指的指尖收到 MCP 与 PIP 之间（factor=0.4 → 卷曲度≈0.4）。"""
    pts = pts.copy()
    mcp, pip, dip, tip = FINGER_CHAINS[finger]
    m, p = pts[mcp], pts[pip]
    pts[tip] = m + factor * (p - m)
    pts[dip] = m + (0.5 + factor / 2) * (p - m)  # DIP 同步弯曲，视觉自然
    return pts


def make_pose(extended_fingers, pinch=False):
    """生成指定手指伸展、其余弯曲的合成姿态。"""
    pts = HAND_LANDMARKS_3D.copy()
    for f in FINGER_CHAINS:
        if f not in extended_fingers:
            pts = curl_finger(pts, f)
    if pinch:  # 拇指尖与食指尖捏到同一点（OK 手势环）
        mid = (pts[4] + pts[8]) / 2.0
        pts[4], pts[8] = mid, mid
    return pts


CASES = [
    ("five",  make_pose(["thumb", "index", "middle", "ring", "pinky"])),
    ("fist",  make_pose([])),
    ("point", make_pose(["index"])),
    ("two",   make_pose(["index", "middle"])),
    ("three", make_pose(["index", "middle", "ring"])),
    ("four",  make_pose(["index", "middle", "ring", "pinky"])),
    ("ok",    make_pose(["middle", "ring", "pinky"], pinch=True)),
]


def main():
    print("=" * 60)
    print("测试 4: 手势分类 — 合成姿态 (7 类)")
    print("=" * 60)
    n_ok = 0
    for expect, pts in CASES:
        g = classify(pts)
        hit = "✅" if g.name == expect else "❌"
        n_ok += g.name == expect
        print(f"  {hit} 期望 {expect:<6} → 识别 {g.name:<6} "
              f"(pinch {g.pinch_mm:5.1f} mm, curls: "
              + " ".join(f"{g.curls[f]:.1f}" for f in ("thumb", "index", "middle", "ring", "pinky"))
              + ")")

    # 捏合检测器: 滞回 + 投票
    pd = PinchDetector()
    seq = [80, 50, 40, 34, 36, 38, 50, 56, 60, 70]  # 逼近→边界抖动→释放
    states = [pd.update(d) for d in seq]
    # 期望: 34mm 进入投票, 36/38/50mm 滞回区维持 → 第7帧(索引6)锁定捏合,
    #       56/60/70mm 投票释放 → 索引9 变开; 中间无反复翻转
    flips = sum(1 for i in range(1, len(states)) if states[i] != states[i - 1])
    stable = states[6] and states[7] and not states[9] and flips == 2
    print(f"\n  [滞回测试] 距离序列 {seq}")
    print(f"    状态: {['捏' if s else '开' for s in states]}  (翻转 {flips} 次)")
    print(f"    {'✅' if stable else '❌'} 36/38/50mm 边界抖动全部被滞回区间 [{35}-{55}]mm 吸收")

    gs = GestureStabilizer(votes=4)
    seq2 = ["five", "five", "point", "point", "point", "point", "point"]
    outs = [gs.update(x) for x in seq2]
    switched_correctly = outs[3] == "none" and outs[5] == "point" and outs[6] == "point"
    print(f"\n  [防抖测试] 输入 {seq2}")
    print(f"    输出: {outs}  {'✅' if switched_correctly else '❌'} 连续 4 帧才切换（过渡帧 point×2 期间输出不变）")

    total = n_ok + (1 if stable else 0) + (1 if switched_correctly else 0)
    print(f"\n结论: 手势模块 {'✅ 达标' if total == 9 else '❌ 未达标'} — "
          f"{n_ok}/7 姿态识别正确 + 滞回/防抖逻辑通过")
    return total == 9


if __name__ == "__main__":
    # 退出码必须反映验收结果，否则 CI 会永远显示通过
    raise SystemExit(0 if main() else 1)
