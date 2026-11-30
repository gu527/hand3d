"""从 data/verify_report.txt 重新生成 data/verify_distance.png。

图是「真机验证」那一节的证据图，必须能从原始记录一键重画，避免图和记录脱节。
用法：python scripts/plot_verify_distance.py
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "data" / "verify_report.txt"
OUT = ROOT / "data" / "verify_distance.png"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def fmt_err(rel):
    """相对误差只报到 0.1%，小于 0.05% 一律写 <0.1%，不写 0.0%。"""
    return "<0.1%" if rel < 0.05 else f"{rel:.1f}%"


def load_points():
    text = REPORT.read_text(encoding="utf-8")
    pts = []
    for block in text.split("# ")[1:]:
        truth = re.search(r"truth=([\d.]+)mm", block)
        med = re.search(r"手腕深度 中位数 ([\d.]+) mm", block)
        p5 = re.search(r"P5 ([\d.]+)", block)
        p95 = re.search(r"P95 ([\d.]+)", block)
        rmse = re.search(r"RMSE 中位数 ([\d.]+) px", block)
        if all(x is not None for x in (truth, med, p5, p95, rmse)):
            pts.append(
                dict(
                    truth=float(truth.group(1)),
                    med=float(med.group(1)),
                    p5=float(p5.group(1)),
                    p95=float(p95.group(1)),
                    rmse=float(rmse.group(1)),
                )
            )
    pts.sort(key=lambda p: p["truth"])
    for p in pts:
        p["rel"] = abs(p["med"] - p["truth"]) / p["truth"] * 100
    return pts


def main():
    pts = load_points()
    if not pts:
        raise SystemExit("没从 data/verify_report.txt 解析到任何一次验证记录")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=110)

    # 左图：解出深度 vs 卷尺真值
    lim = (min(p["truth"] for p in pts) - 15, max(p["truth"] for p in pts) + 25)
    ax1.plot(lim, lim, "k--", lw=1.1, label="y = x（理想）")
    ax1.errorbar(
        [p["truth"] for p in pts],
        [p["med"] for p in pts],
        yerr=[
            [p["med"] - p["p5"] for p in pts],
            [p["p95"] - p["med"] for p in pts],
        ],
        fmt="o",
        ms=7,
        capsize=4,
        color="#1f77b4",
        label="30 帧中位数（误差棒 P5–P95）",
    )
    for p in pts:
        ax1.annotate(
            f"{p['med']:.1f} mm\n{fmt_err(p['rel'])}",
            (p["truth"], p["med"]),
            textcoords="offset points",
            xytext=(12, -18),
            fontsize=10,
        )
    ax1.set_xlim(lim)
    ax1.set_ylim(lim)
    ax1.set_xlabel("卷尺真值（mm）")
    ax1.set_ylabel("PnP 解出手腕深度（mm）")
    ax1.set_title("实测 vs 卷尺真值：每点 30 帧")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(alpha=0.3)

    # 右图：相对误差柱 + 2D 重投影 RMSE 线（同轴叠加，避免 twinx 把线画到文字之上）
    x = list(range(len(pts)))
    rel_max = max(p["rel"] for p in pts) * 1.35
    rmse_max = max(p["rmse"] for p in pts) * 1.35
    scale = rel_max / rmse_max

    ax2.bar(x, [p["rel"] for p in pts], width=0.5, color="#4c72b0", zorder=2)
    ax2.plot(
        x,
        [p["rmse"] * scale for p in pts],
        "o-",
        color="#c44e52",
        lw=1.8,
        zorder=3,
    )
    sec = ax2.secondary_yaxis(
        "right", functions=(lambda v: v / scale, lambda v: v * scale)
    )
    sec.set_ylabel("重投影 RMSE（px）", color="#c44e52")
    sec.tick_params(axis="y", colors="#c44e52")

    for i, p in enumerate(pts):
        ax2.annotate(
            fmt_err(p["rel"]),
            (i, p["rel"]),
            textcoords="offset points",
            xytext=(0, 18 if p["rel"] < 0.3 else 7),
            ha="center",
            fontsize=10,
            fontweight="bold",
            zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=1),
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{p['truth']:.0f} mm" for p in pts])
    ax2.set_ylim(0, rel_max)
    ax2.set_xlabel("卷尺真值")
    ax2.set_ylabel("相对误差（%）")
    ax2.set_title("相对误差（柱）与 2D 重投影残差（线）")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    print(f"已写入 {OUT}（{len(pts)} 个距离点）")


if __name__ == "__main__":
    main()
