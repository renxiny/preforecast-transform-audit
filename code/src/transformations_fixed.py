"""
transformations_fixed.py
=========================
Corrected, origin-aware time-series transforms for the stationarity-transform
forecasting study.

Design principle (Box-Jenkins / FPP3, see SCHOLARLY_FOUNDATION.md sec. C):
  - A transform is FIT on the TRAINING data only (no leakage).
  - It exposes:  transform(train) -> (transformed_train, state)
                 invert_forecast(fc_transformed, state) -> level_forecast
  - The level forecast is reconstructed by integrating from the FORECAST ORIGIN
    (last training level / last training season), never from the series start.
  - Ground-truth test values are the ORIGINAL untransformed series tail; they are
    NEVER produced by re-inverting (that was the source of the original bug).

Key invariant (enforced by tests):
  Feeding the TRUE future increments into invert_forecast must reproduce the TRUE
  future levels exactly (up to float tolerance). The original code violated this.
"""

import numpy as np
import pandas as pd
from scipy.stats import boxcox, boxcox_llf, yeojohnson, yeojohnson_llf, yeojohnson_normmax
from scipy.special import inv_boxcox
from scipy.optimize import minimize_scalar


# --------------------------------------------------------------------------- #
#  State container
# --------------------------------------------------------------------------- #
class TState:
    """Carries everything invert_forecast needs to map a transformed-scale
    forecast back to the original level scale."""
    def __init__(self, kind, **kw):
        self.kind = kind
        self.__dict__.update(kw)


# --------------------------------------------------------------------------- #
#  Single transforms — each returns (transformed_train: np.ndarray, state)
# --------------------------------------------------------------------------- #
def _t_none(train):
    return train.copy(), TState("none")

def _inv_none(fc, st):
    return np.asarray(fc, float)


def _t_log(train):
    shift = 0.0
    mn = train.min()
    if mn <= 0:
        shift = abs(mn) + 1.0
    return np.log(train + shift), TState("log", shift=shift)

def _inv_log(fc, st):
    return np.exp(np.asarray(fc, float)) - st.shift


def _t_boxcox(train):
    shift = 0.0
    mn = train.min()
    if mn <= 0:
        shift = abs(mn) + 1.0
    tr, lmbda = boxcox(train + shift)
    return np.asarray(tr, float), TState("boxcox", lmbda=lmbda, shift=shift)

def _inv_boxcox(fc, st):
    arr = np.asarray(fc, float)
    out = inv_boxcox(arr, st.lmbda) - st.shift
    # guard: inv_boxcox can yield nan for out-of-domain values
    return out


def _t_boxcox_bounded(train, bounds=(-1.0, 1.0)):
    shift = 0.0
    mn = train.min()
    if mn <= 0:
        shift = abs(mn) + 1.0
    y = np.asarray(train, float) + shift
    result = minimize_scalar(
        lambda lam: -float(boxcox_llf(lam, y)),
        bounds=bounds,
        method="bounded",
        options={"xatol": 1e-8},
    )
    candidates = [float(result.x), float(bounds[0]), float(bounds[1])]
    lmbda = max(candidates, key=lambda lam: float(boxcox_llf(lam, y)))
    transformed = boxcox(y, lmbda=lmbda)
    return np.asarray(transformed, float), TState(
        "boxcox_bounded", lmbda=lmbda, shift=shift, bounds=bounds
    )


def _yeojohnson_forward(x, lmbda):
    x = np.asarray(x, float)
    out = np.empty_like(x)
    pos = x >= 0
    if abs(lmbda) < 1e-12:
        out[pos] = np.log1p(x[pos])
    else:
        out[pos] = ((x[pos] + 1.0) ** lmbda - 1.0) / lmbda
    neg = ~pos
    if abs(lmbda - 2.0) < 1e-12:
        out[neg] = -np.log1p(-x[neg])
    else:
        out[neg] = -(((1.0 - x[neg]) ** (2.0 - lmbda) - 1.0) / (2.0 - lmbda))
    return out


def _yeojohnson_inverse(value, lmbda):
    value = np.asarray(value, float)
    out = np.empty_like(value)
    pos = value >= 0
    if abs(lmbda) < 1e-12:
        out[pos] = np.expm1(value[pos])
    else:
        out[pos] = (lmbda * value[pos] + 1.0) ** (1.0 / lmbda) - 1.0
    neg = ~pos
    if abs(lmbda - 2.0) < 1e-12:
        out[neg] = 1.0 - np.exp(-value[neg])
    else:
        out[neg] = 1.0 - (1.0 - (2.0 - lmbda) * value[neg]) ** (1.0 / (2.0 - lmbda))
    return out


def _t_yeojohnson(train, bounds=(-2.0, 2.0)):
    train = np.asarray(train, float)
    result = minimize_scalar(
        lambda lam: -float(yeojohnson_llf(lam, train)),
        bounds=bounds,
        method="bounded",
        options={"xatol": 1e-8},
    )
    candidates = [float(result.x), float(bounds[0]), float(bounds[1])]
    lmbda = max(candidates, key=lambda lam: float(yeojohnson_llf(lam, train)))
    transformed = yeojohnson(train, lmbda=lmbda)
    return np.asarray(transformed, float), TState("yeojohnson", lmbda=lmbda, bounds=bounds)


def _inv_yeojohnson(fc, st):
    return _yeojohnson_inverse(fc, st.lmbda)


def _t_asinh(train):
    train = np.asarray(train, float)
    center = float(np.median(train))
    scale = float(1.4826 * np.median(np.abs(train - center)))
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = float(np.std(train, ddof=0))
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = 1.0
    transformed = np.arcsinh((train - center) / scale)
    return np.asarray(transformed, float), TState("asinh", center=center, scale=scale)


def _inv_asinh(fc, st):
    return st.scale * np.sinh(np.asarray(fc, float)) + st.center


def _t_difference(train, order=1):
    # store the last `order` levels at the forecast origin for integration
    x = np.asarray(train, float)
    d = x.copy()
    tails = []
    for _ in range(order):
        tails.append(d[-1])          # last level BEFORE this differencing pass
        d = np.diff(d)
    # tails recorded outermost-first; we need them to integrate in reverse
    return d, TState("difference", order=order, origin_levels=np.asarray(tails, float),
                     last_level=float(x[-1]))

def _inv_difference(fc, st):
    """Integrate forecast increments from the forecast origin.
    For order=1: y_{T+k} = y_T + cumsum(fc)_k."""
    fc = np.asarray(fc, float)
    res = fc.copy()
    # integrate `order` times, innermost first.
    # origin_levels[i] is the last level of the series differenced i times.
    for i in range(st.order - 1, -1, -1):
        res = st.origin_levels[i] + np.cumsum(res)
    return res


def _t_seasonal_difference(train, period):
    x = np.asarray(train, float)
    if len(x) <= period:
        raise ValueError(f"series length {len(x)} <= seasonal period {period}")
    d = x[period:] - x[:-period]
    # need the last full season of TRAINING levels to integrate forecasts
    last_season = x[-period:].copy()
    return d, TState("seasonal_difference", period=period, last_season=last_season)

def _inv_seasonal_difference(fc, st):
    """y_{T+k} = y_{T+k-s} + w_{T+k}.  For k<=s use known training levels
    (last_season); for k>s use previously reconstructed forecasts."""
    fc = np.asarray(fc, float)
    s = st.period
    hist = list(st.last_season)        # length s, the training tail
    out = []
    for k in range(len(fc)):
        base = hist[-s]                # value s steps back
        val = base + fc[k]
        out.append(val)
        hist.append(val)
    return np.asarray(out, float)


# --------------------------------------------------------------------------- #
#  Fractional differencing (GPH), with stationary-band default
# --------------------------------------------------------------------------- #
def _frac_weights(d, n):
    w = [1.0]
    for k in range(1, n):
        w.append(w[-1] * (d - k + 1) / k)
    return np.array(w)

def _estimate_d_gph(x):
    n = len(x)
    xc = x - x.mean()
    fv = np.fft.fft(xc)
    m = int(np.sqrt(n))
    freqs = np.arange(1, m + 1)
    omega = 2 * np.pi * freqs / n
    periodogram = (np.abs(fv[1:m + 1]) ** 2) / (2 * np.pi * n)
    y = np.log(periodogram + 1e-12)
    X = np.log(2 * np.sin(omega / 2))
    slope = np.polyfit(X, y, 1)[0]
    return -slope / 2

def _t_fractional_difference(train, d=None):
    x = np.asarray(train, float)
    if d is None:
        d = _estimate_d_gph(x)
    # Stationary long-memory target band (Hosking 1981): keep d in (0, 0.5).
    d = float(np.clip(d, 0.01, 0.49))
    n = len(x)
    w = _frac_weights(d, n)
    tr = np.full(n, np.nan)
    for t in range(n):
        wk = w[:t + 1]
        tr[t] = np.dot(wk, x[t::-1][:len(wk)])
    # store original training series + d for inversion
    return tr, TState("fractional_difference", d=d, train=x.copy())

def _inv_fractional_difference(fc, st):
    """Invert fractional differencing using the inverse operator (1-B)^{-d},
    anchored on the training history so forecasts continue the real series.
    We reconstruct by applying (1-B)^{-d} to the concatenation of the
    (re-derivable) transformed training tail and the forecast, then taking
    the forecast portion. In practice for short h we use the convolution form
    with inverse weights and the training context."""
    fc = np.asarray(fc, float)
    d = st.d
    x = st.train
    n_train = len(x)
    h = len(fc)
    # transformed training values
    w = _frac_weights(d, n_train)
    tr_train = np.full(n_train, np.nan)
    for t in range(n_train):
        wk = w[:t + 1]
        tr_train[t] = np.dot(wk, x[t::-1][:len(wk)])
    full_tr = np.concatenate([tr_train, fc])
    # inverse operator weights (1-B)^{-d}
    iw = _frac_weights(-d, n_train + h)
    rec = np.zeros(n_train + h)
    for t in range(n_train + h):
        wk = iw[:t + 1]
        rec[t] = np.dot(wk, full_tr[t::-1][:len(wk)])
    return rec[n_train:]


# --------------------------------------------------------------------------- #
#  Registry + pipeline composition
# --------------------------------------------------------------------------- #
def _t_linear_detrend(train):
    """Remove a deterministic linear trend (the TS-matched transform; Nelson &
    Plosser 1982, Pierce 1977). Store slope/intercept so the forecast origin's
    trend can be added back at future indices."""
    x = np.asarray(train, float)
    n = len(x)
    t = np.arange(n)
    b, a = np.polyfit(t, x, 1)        # x ~ a + b*t  -> returns [b, a]
    resid = x - (a + b * t)
    return resid, TState("linear_detrend", a=a, b=b, n_train=n)

def _inv_linear_detrend(fc, st):
    """Add the deterministic trend back at future time indices t = n .. n+h-1."""
    fc = np.asarray(fc, float)
    t_future = np.arange(st.n_train, st.n_train + len(fc))
    return fc + (st.a + st.b * t_future)


def _t_stl_detrend(train, period):
    """Remove an STL-estimated (possibly nonlinear) trend. We extrapolate the
    trend linearly from its last slope for forecasting (a standard, simple rule)."""
    from statsmodels.tsa.seasonal import STL
    x = np.asarray(train, float)
    n = len(x)
    # STL needs period >= 2 and series length > 2*period
    p = period if (period and 2 * period < n) else max(2, min(12, n // 4))
    res = STL(x, period=p, robust=True).fit()
    trend = np.asarray(res.trend, float)
    detr = x - trend
    # local slope at the end for extrapolation
    k = min(2 * p, n - 1)
    slope = (trend[-1] - trend[-1 - k]) / k
    return detr, TState("stl_detrend", trend_end=float(trend[-1]),
                        slope=float(slope), n_train=n)

def _inv_stl_detrend(fc, st):
    fc = np.asarray(fc, float)
    steps = np.arange(1, len(fc) + 1)
    trend_future = st.trend_end + st.slope * steps
    return fc + trend_future


EXTENDED_TRANSFORMS = ("boxcox_bounded", "yeojohnson", "asinh")

_SINGLE = {
    "none":                 (_t_none,                 _inv_none),
    "log":                  (_t_log,                  _inv_log),
    "boxcox":               (_t_boxcox,               _inv_boxcox),
    "boxcox_bounded":       (_t_boxcox_bounded,       _inv_boxcox),
    "yeojohnson":           (_t_yeojohnson,           _inv_yeojohnson),
    "asinh":                (_t_asinh,                _inv_asinh),
    "difference":           (_t_difference,           _inv_difference),
    "seasonal_difference":  (_t_seasonal_difference,  _inv_seasonal_difference),
    "fractional_difference":(_t_fractional_difference,_inv_fractional_difference),
    "linear_detrend":       (_t_linear_detrend,       _inv_linear_detrend),
    "stl_detrend":          (_t_stl_detrend,          _inv_stl_detrend),
}


class FixedTransformEngine:
    """Fit transforms on training data; invert forecasts with origin awareness."""

    def __init__(self, seasonal_period=52):
        self.seasonal_period = seasonal_period

    def fit_transform(self, train, names=None):
        """Returns a dict: name -> (transformed_train, state_chain)."""
        train = np.asarray(train, float)
        out = {}
        if names is None:
            names = ["none", "difference", "seasonal_difference", "log", "boxcox",
                     "fractional_difference", "linear_detrend", "stl_detrend",
                     "log+difference", "boxcox+difference",
                     "log+seasonal_difference", "boxcox+seasonal_difference",
                     "log+fractional_difference", "boxcox+fractional_difference",
                     "log+difference+seasonal_difference",
                     "boxcox+difference+seasonal_difference"]
        for name in names:
            try:
                out[name] = self._fit_one(train, name)
            except Exception as e:
                out[name] = (None, [TState("FAILED", msg=str(e))])
        return out

    def _apply_single(self, data, step):
        t_fn, _ = _SINGLE[step]
        if step in ("seasonal_difference", "stl_detrend"):
            return t_fn(data, self.seasonal_period)
        return t_fn(data)

    def _fit_one(self, train, name):
        steps = [s.strip() for s in name.split("+")]
        cur = train.copy()
        chain = []
        for s in steps:
            transformed, st = self._apply_single(cur, s)
            chain.append(st)
            cur = transformed
        return cur, chain

    def forward_with_state(self, future_levels, chain):
        """Map TRUE future *levels* onto the transformed scale using an EXISTING
        (training-fitted) state chain. Used only for testing/validation: it lets
        us construct the exact transformed-scale target a perfect model would
        produce, so we can verify invert_forecast recovers the true levels.
        Pointwise steps use stored params; differencing steps difference the
        future against the training origin."""
        vals = [np.asarray(future_levels, float)]
        cur = np.asarray(future_levels, float)
        for st in chain:
            if st.kind in ("none",):
                nxt = cur
            elif st.kind == "log":
                nxt = np.log(cur + st.shift)
            elif st.kind in ("boxcox", "boxcox_bounded"):
                nxt = boxcox(cur + st.shift, lmbda=st.lmbda)
            elif st.kind == "yeojohnson":
                nxt = _yeojohnson_forward(cur, st.lmbda)
            elif st.kind == "asinh":
                nxt = np.arcsinh((cur - st.center) / st.scale)
            elif st.kind == "difference":
                # increments of [origin, future]; order handled iteratively
                seq = cur
                for i in range(st.order):
                    anchor = st.origin_levels[i]
                    seq = np.diff(np.concatenate([[anchor], seq]))
                nxt = seq
            elif st.kind == "seasonal_difference":
                s = st.period
                hist = list(st.last_season)
                nxt = []
                for k in range(len(cur)):
                    nxt.append(cur[k] - hist[-s])
                    hist.append(cur[k])
                nxt = np.asarray(nxt, float)
            elif st.kind == "fractional_difference":
                # forward frac-diff of future given training context
                d = st.d
                x = st.train
                full = np.concatenate([x, cur])
                w = _frac_weights(d, len(full))
                out = np.full(len(full), np.nan)
                for t in range(len(full)):
                    wk = w[:t + 1]
                    out[t] = np.dot(wk, full[t::-1][:len(wk)])
                nxt = out[len(x):]
            elif st.kind == "linear_detrend":
                t_future = np.arange(st.n_train, st.n_train + len(cur))
                nxt = cur - (st.a + st.b * t_future)
            elif st.kind == "stl_detrend":
                steps = np.arange(1, len(cur) + 1)
                nxt = cur - (st.trend_end + st.slope * steps)
            else:
                raise ValueError(st.kind)
            cur = np.asarray(nxt, float)
        return cur

    def invert_forecast(self, fc_transformed, chain):
        """Map a transformed-scale forecast back to original levels by composing
        each step's origin-aware inverse in reverse order."""
        val = np.asarray(fc_transformed, float)
        for st in reversed(chain):
            inv = _SINGLE_INV[st.kind]
            val = inv(val, st)
        return val


_SINGLE_INV = {
    "none": _inv_none, "log": _inv_log, "boxcox": _inv_boxcox,
    "boxcox_bounded": _inv_boxcox, "yeojohnson": _inv_yeojohnson, "asinh": _inv_asinh,
    "difference": _inv_difference, "seasonal_difference": _inv_seasonal_difference,
    "fractional_difference": _inv_fractional_difference,
    "linear_detrend": _inv_linear_detrend, "stl_detrend": _inv_stl_detrend,
}
