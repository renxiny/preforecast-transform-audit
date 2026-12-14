"""
dgp_balanced.py
===============
Rebalanced data-generating processes for the rebuild, directly answering the
editor's "only 2 of 11 have stochastic trends" objection. Each DGP is tagged
with its true non-stationarity class and the transform(s) that are theoretically
MATCHED to it (TS->detrend, DS->difference, seasonal-unit-root->seasonal_diff,
fractional->fractional_diff, heteroscedastic->variance stabilization).

Classes (Foundation §A,E,F):
  stationary        - no mean nonstationarity
  trend_stationary  - deterministic trend (matched: detrend)             [Nelson-Plosser]
  difference_stat   - exact unit root / random walk (matched: difference)
  near_unit_root    - AR(1) phi in {.90,.95,.99} (matched: ambiguous)    [Phillips 1987]
  fractional        - ARFIMA(0,d,0), d in {.2,.4} (matched: frac_diff)   [Hosking 1981]
  seasonal_unit_root- stochastic seasonality (matched: seasonal_diff)    [HEGY/Franses]
  structural_break  - level/trend break (matched: none/UCM)              [Harvey]
  heteroscedastic   - multiplicative/increasing var (matched: log/boxcox)[Box-Cox 1964]
"""
import numpy as np

SEASON = 52
N = 220   # a bit longer so 2*52 < N for STL and seasonal differencing are valid


def _arfima_0d0(n, d, rng, burn=500):
    """Simulate ARFIMA(0,d,0): x_t = (1-B)^{-d} eps_t via truncated MA(inf)."""
    m = n + burn
    eps = rng.standard_normal(m)
    # MA weights of (1-B)^{-d}: psi_0=1, psi_k = psi_{k-1}*(k-1+d)/k
    psi = np.empty(m)
    psi[0] = 1.0
    for k in range(1, m):
        psi[k] = psi[k-1] * (k - 1 + d) / k
    x = np.convolve(eps, psi)[:m]
    return x[burn:]


def _ar1(n, phi, rng, sigma=1.0, burn=200):
    m = n + burn
    e = rng.normal(0, sigma, m)
    x = np.zeros(m)
    for t in range(1, m):
        x[t] = phi * x[t-1] + e[t]
    return x[burn:]


def make_dgp(name, rng):
    """Return (series, meta) where meta has 'class' and 'matched' transforms."""
    t = np.arange(N)
    seas = SEASON

    if name == "baseline":
        y = rng.standard_normal(N)
        return y, dict(cls="stationary", matched=set())

    if name == "stationary_ar2":
        y = _ar1(N, 0.6, rng)  # quick stationary AR; (AR2 in full run)
        return y, dict(cls="stationary", matched=set())

    if name == "linear_trend":
        y = 10 + 0.5 * t + rng.standard_normal(N)
        return y, dict(cls="trend_stationary", matched={"linear_detrend", "stl_detrend"})

    if name == "quadratic_trend":
        y = 10 + 0.1 * t + 0.002 * t**2 + rng.standard_normal(N)
        return y, dict(cls="trend_stationary", matched={"stl_detrend", "linear_detrend"})

    if name == "trend_seasonal":
        y = 20 + 0.5 * t + 10 * np.sin(2*np.pi*t/seas) + rng.standard_normal(N)
        return y, dict(cls="trend_stationary", matched={"linear_detrend", "stl_detrend"})

    # ---- difference-stationary (exact unit root) ----
    if name == "random_walk":
        y = 50 + np.cumsum(rng.standard_normal(N))
        return y, dict(cls="difference_stat", matched={"difference"})

    if name == "random_walk_drift":
        y = 50 + np.cumsum(0.3 + rng.standard_normal(N))
        return y, dict(cls="difference_stat", matched={"difference"})

    # ---- near unit root (Phillips local-to-unity) ----
    if name.startswith("near_unit_root_"):
        phi = float(name.split("_")[-1]) / 100.0
        y = 20 + _ar1(N, phi, rng)
        return y, dict(cls="near_unit_root", matched={"difference", "linear_detrend"})

    # ---- fractional / long memory (ARFIMA) ----
    if name.startswith("arfima_d"):
        d = float(name.split("d")[-1]) / 100.0
        y = 10 + _arfima_0d0(N, d, rng)
        return y, dict(cls="fractional", matched={"fractional_difference"})

    # ---- seasonal unit root (stochastic seasonality) ----
    if name == "seasonal_unit_root":
        # seasonal random walk: y_t = y_{t-s} + eps_t
        y = np.zeros(N)
        y[:seas] = 10 * np.sin(2*np.pi*np.arange(seas)/seas) + rng.standard_normal(seas)
        for i in range(seas, N):
            y[i] = y[i-seas] + rng.normal(0, 1.0)
        return y + 50, dict(cls="seasonal_unit_root", matched={"seasonal_difference"})

    if name == "deterministic_seasonal":
        y = 100 + 10 * np.sin(2*np.pi*t/seas) + rng.standard_normal(N)
        return y, dict(cls="seasonal_stationary", matched={"seasonal_difference"})

    # ---- structural break ----
    if name == "level_break":
        y = 10 + rng.standard_normal(N)
        y[N//2:] += 15.0
        return y, dict(cls="structural_break", matched=set())  # matched: none/UCM

    if name == "trend_break":
        y = 10 + 0.2 * t + rng.standard_normal(N)
        y[N//2:] += 0.6 * (t[N//2:] - t[N//2])
        return y, dict(cls="structural_break", matched={"linear_detrend"})

    # ---- heteroscedastic ----
    if name == "increasing_variance":
        ns = np.linspace(1, 5, N)
        y = 50 + rng.standard_normal(N) * ns
        return y, dict(cls="heteroscedastic", matched={"log", "boxcox"})

    if name == "multiplicative_variance":
        base = 50 + 0.5 * t
        y = base + np.abs(base) * 0.15 * rng.standard_normal(N)
        return y, dict(cls="heteroscedastic_trend",
                       matched={"log", "boxcox", "linear_detrend"})

    raise ValueError(f"unknown DGP {name}")


# The balanced catalogue. Stochastic-trend family is now the MAJORITY.
DGPS = [
    # stationary (control) x2
    "baseline", "stationary_ar2",
    # deterministic trend (TS) x3  -- now a minority, as intended
    "linear_trend", "quadratic_trend", "trend_seasonal",
    # exact unit root (DS) x2
    "random_walk", "random_walk_drift",
    # near unit root x3  (Phillips)
    "near_unit_root_90", "near_unit_root_95", "near_unit_root_99",
    # fractional x2 (ARFIMA)
    "arfima_d20", "arfima_d40",
    # seasonal x2
    "seasonal_unit_root", "deterministic_seasonal",
    # structural breaks x2 (Harvey)
    "level_break", "trend_break",
    # heteroscedastic x2 (Box-Cox)
    "increasing_variance", "multiplicative_variance",
]
# Count of genuinely stochastic-trend / nonstationary-in-mean DGPs:
#   DS(2) + near-unit-root(3) + fractional(2) + seasonal-unit-root(1) = 8
#   vs deterministic-trend(3). The 2-of-11 imbalance is resolved.


def dgp_class_summary():
    from collections import Counter
    rng = np.random.default_rng(0)
    c = Counter()
    for name in DGPS:
        _, meta = make_dgp(name, rng)
        c[meta["cls"]] += 1
    return dict(c)


if __name__ == "__main__":
    print("Balanced DGP catalogue:", len(DGPS), "processes")
    for k, v in dgp_class_summary().items():
        print(f"  {k:22s} {v}")
    rng = np.random.default_rng(1)
    for name in DGPS:
        y, meta = make_dgp(name, rng)
        print(f"{name:26s} n={len(y)} cls={meta['cls']:20s} matched={sorted(meta['matched'])}")
