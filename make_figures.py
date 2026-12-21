"""README에 쓰는 그래프를 figures/에 만든다.  python make_figures.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm

import covered_call as cc

OUT = Path(__file__).parent / "figures"
INK, BH, ATM, OTM = "#12233f", "#8a93a5", "#1d4fbf", "#e08a1e"

for name in ("Pretendard", "Malgun Gothic", "AppleGothic", "NanumGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({
    "axes.unicode_minus": False, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def assumption_figure():
    """프리미엄에 넣은 금리를 바꾸면 우열이 뒤집히는 지점도 옮겨 간다."""
    mus = np.linspace(-0.10, 0.15, 101)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for r, color in ((0.03, ATM), (0.08, OTM)):
        ax.plot(mus * 100, [cc.expected_cc_minus_bh(m, 0.20, 1.0, r) for m in mus],
                color=color, lw=2.6, label=f"프리미엄 계산에 r = {r:.0%}")
        x = cc.crossover_mu(0.20, 1.0, r) * 100
        ax.scatter([x], [0], color=color, zorder=5, s=60)
        ax.annotate(f"μ = {x:.1f}%", (x, 0), textcoords="offset points", xytext=(8, 10),
                    color=color, weight="bold")
    # 3,000개 경로 결과(점)가 식(선)과 맞는지 확인
    sim_mu, sim_delta = [], []
    for m in (-0.10, 0.00, 0.10):
        paths = cc.scenario_paths(m, 0.20)
        sim_mu.append(m * 100)
        sim_delta.append(np.mean(cc.covered_call(paths, 1.0, 0.20) - cc.buy_and_hold(paths)))
    ax.scatter(sim_mu, sim_delta, facecolors="white", edgecolors=ATM, s=55, lw=1.8, zorder=4,
               label="r = 3% 시뮬레이션(경로 3,000개)")
    ax.axhline(0, color="#999", lw=1)
    ax.set_xlabel("시장의 기대수익률 μ (연, %)")
    ax.set_ylabel("평균 손익 차이: 커버드콜 - 보유")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    save(fig, "assumption.png")


def heatmaps():
    rows = cc.run_grid()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    norm = TwoSlopeNorm(vmin=-13, vcenter=0, vmax=13)
    for ax, strike in zip(axes, ("ATM", "OTM")):
        grid = np.array([[next(r["mean_cc_minus_bh"] for r in rows
                               if r["strike"] == strike and r["mu"] == m and r["sigma"] == s)
                          for m in cc.MUS] for s in cc.SIGMAS])
        image = ax.imshow(grid, cmap="RdBu", norm=norm, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, f"{grid[i, j]:+.1f}", ha="center", va="center",
                        color="white" if abs(grid[i, j]) > 6 else INK)
        ax.set_xticks(range(len(cc.MUS)), [f"{m:+.0%}" if m else "0%" for m in cc.MUS])
        ax.set_yticks(range(len(cc.SIGMAS)), [f"{s:.0%}" for s in cc.SIGMAS])
        ax.set_title(f"{strike} (행사가 = 현재가의 {cc.STRIKES[strike]:.0%})", fontsize=12)
        ax.set_xlabel("μ")
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_ylabel("변동성 σ")
    fig.colorbar(image, ax=axes, label="평균 손익 차이 (파랑: 커버드콜 우위)", shrink=0.9)
    save(fig, "heatmap.png")


def distributions():
    scenes = (("약한 하락 (μ -10%, σ 10%)", -0.10, 0.10),
              ("횡보 (μ 0%, σ 20%)", 0.00, 0.20),
              ("강한 상승 (μ +20%, σ 30%)", 0.20, 0.30))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for ax, (title, mu, sigma) in zip(axes, scenes):
        paths = cc.scenario_paths(mu, sigma)
        bh = cc.buy_and_hold(paths)
        call = cc.covered_call(paths, 1.0, sigma)
        bins = np.linspace(np.quantile(bh, 0.005), np.quantile(bh, 0.99), 45)
        ax.hist(bh, bins=bins, color=BH, alpha=0.35, label="단순 보유")
        ax.hist(call, bins=bins, histtype="step", color=ATM, lw=2, label="커버드콜 ATM")
        ax.axvline(0, color="#555", ls="--", lw=1)
        ax.set_title(title, fontsize=11.5)
        ax.set_xlabel("1년 손익 (시작가 100)")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=10)
    save(fig, "distribution.png")


def rollover():
    """한 경로에서 매월 행사가가 어떻게 정해지고 정산되는지."""
    path = cc.gbm_paths(0.0, 0.20, 1, np.random.default_rng(cc.SEED))[0]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(path, color=INK, lw=1.4, label="기초자산 가격")
    for month, (start, end) in enumerate(zip(cc.MONTH_EDGES[:-1], cc.MONTH_EDGES[1:])):
        strike = path[start]
        called = path[end] > strike
        ax.hlines(strike, start, end, color=ATM, lw=2.4,
                  label="그달의 행사가" if month == 0 else None)
        ax.scatter([end], [path[end]], s=55, zorder=5,
                   marker="^" if called else "o", color=OTM if called else BH)
    ax.scatter([], [], marker="^", color=OTM, label="월말에 행사됨 (상승분 반납)")
    ax.scatter([], [], marker="o", color=BH, label="행사 안 됨")
    ax.set_xticks(cc.MONTH_EDGES[::2], [f"{m}개월" for m in range(0, 13, 2)])
    ax.set_ylabel("가격")
    ax.legend(frameon=False, ncol=2, fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    save(fig, "rollover.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    assumption_figure()
    heatmaps()
    distributions()
    rollover()
    print("figures/ 생성 완료")
