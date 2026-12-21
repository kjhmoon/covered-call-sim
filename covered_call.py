"""커버드콜(매월 콜옵션 매도)과 단순 보유를 같은 가격 경로에서 비교하는 Monte Carlo 시뮬레이션.

    python covered_call.py      # results/grid_results.csv 생성

가정: 가격은 일 단위 GBM, 프리미엄은 Black-Scholes(무위험이자율 r, 경로와 같은 sigma),
거래비용·세금·배당 없음, 받은 프리미엄은 재투자하지 않음.
"""
from __future__ import annotations

import csv
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np

S0 = 100.0
DAYS = 252                      # 1년 거래일
MONTHS = 12
R = 0.03                        # 프리미엄 계산에 쓰는 무위험이자율
PATHS = 3000
SEED = 42
MUS = (-0.20, -0.10, 0.00, 0.10, 0.20)
SIGMAS = (0.10, 0.20, 0.30, 0.40)
STRIKES = {"ATM": 1.00, "OTM": 1.05}
MONTH_EDGES = np.linspace(0, DAYS, MONTHS + 1, dtype=int)


def normal_cdf(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def bs_call(s, k, r, sigma, t):
    """유럽형 콜옵션의 Black-Scholes 가격."""
    d1 = (log(s / k) + (r + 0.5 * sigma ** 2) * t) / (sigma * sqrt(t))
    d2 = d1 - sigma * sqrt(t)
    return s * normal_cdf(d1) - k * exp(-r * t) * normal_cdf(d2)


def gbm_paths(mu, sigma, n, rng):
    dt = 1.0 / DAYS
    shocks = rng.standard_normal((n, DAYS))
    log_returns = (mu - 0.5 * sigma ** 2) * dt + sigma * sqrt(dt) * shocks
    paths = np.empty((n, DAYS + 1))
    paths[:, 0] = S0
    paths[:, 1:] = S0 * np.exp(np.cumsum(log_returns, axis=1))
    return paths


def scenario_paths(mu, sigma):
    """시장 조건마다 정해진 시드를 써서 같은 경로를 다시 만든다."""
    seed = SEED + int((mu + 1.0) * 1000) + int(sigma * 1000)
    return gbm_paths(mu, sigma, PATHS, np.random.default_rng(seed))


def buy_and_hold(paths):
    return paths[:, -1] - paths[:, 0]


def covered_call(paths, strike_ratio, sigma, r=R):
    """월초에 콜을 팔고 월말에 정산하기를 12번 반복한 누적 손익."""
    profit = np.zeros(len(paths))
    for start, end in zip(MONTH_EDGES[:-1], MONTH_EDGES[1:]):
        s0, s1 = paths[:, start], paths[:, end]
        strike = strike_ratio * s0
        t = (end - start) / DAYS
        # 행사가가 시작가에 비례하므로 프리미엄도 시작가에 비례한다
        premium = s0 * bs_call(1.0, strike_ratio, r, sigma, t)
        profit += (s1 - s0) - np.maximum(s1 - strike, 0.0) + premium
    return profit


def summarize(profits):
    return {
        "mean": float(np.mean(profits)),
        "std": float(np.std(profits, ddof=1)),
        "prob_loss": float(np.mean(profits < 0)),
        "q05": float(np.quantile(profits, 0.05)),
    }


def run_grid():
    rows = []
    for sigma in SIGMAS:
        for mu in MUS:
            paths = scenario_paths(mu, sigma)
            bh = buy_and_hold(paths)
            for label, ratio in STRIKES.items():
                cc = covered_call(paths, ratio, sigma)
                b, c = summarize(bh), summarize(cc)
                rows.append({
                    "mu": mu, "sigma": sigma, "strike": label,
                    **{f"bh_{k}": v for k, v in b.items()},
                    **{f"cc_{k}": v for k, v in c.items()},
                    "prob_cc_beats_bh": float(np.mean(cc > bh)),
                    "mean_cc_minus_bh": c["mean"] - b["mean"],
                })
    return rows


def expected_cc_minus_bh(mu, sigma, strike_ratio, r=R):
    """평균 손익 차이의 기댓값(식). 달마다 '받은 프리미엄 - 넘겨준 상승분'을 더한다."""
    t = 1.0 / MONTHS
    premium = bs_call(1.0, strike_ratio, r, sigma, t)
    payoff = bs_call(1.0, strike_ratio, mu, sigma, t) * exp(mu * t)   # 가격이 실제로 mu로 움직일 때
    return sum(S0 * exp(mu * month * t) * (premium - payoff) for month in range(MONTHS))


def crossover_mu(sigma, strike_ratio, r=R):
    """커버드콜과 단순 보유의 평균이 같아지는 mu."""
    lo, hi = -0.5, 0.5
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if expected_cc_minus_bh(mid, sigma, strike_ratio, r) > 0 else (lo, mid)
    return lo


def main():
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    rows = run_grid()
    with open(out / "grid_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)}개 조건 저장: results/grid_results.csv")
    for r in (0.03, 0.08):
        print(f"r={r:.0%} ATM sigma=20% 평균 손익이 뒤집히는 mu: {crossover_mu(0.20, 1.0, r):.2%}")


if __name__ == "__main__":
    main()
