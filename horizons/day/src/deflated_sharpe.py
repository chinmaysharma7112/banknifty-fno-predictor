"""
Deflated Sharpe Ratio (Bailey & López de Prado, 2014).

Corrects observed Sharpe for selection bias (N trials) and non-normality.
DSR is a probability in [0,1]: P(true SR > 0 | observed track record, N trials).
Conventionally require DSR >= 0.95 to claim significance.
"""

from __future__ import annotations

from math import e as EULER_E

import numpy as np
from scipy.stats import norm

EULER_MASCHERONI = 0.5772156649015329


def non_annualized_sharpe(returns: np.ndarray) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return float("nan")
    sd = r.std(ddof=1)
    if sd <= 1e-18:
        return float("nan")
    return float(r.mean() / sd)


def expected_max_sharpe(n_trials: int, sr_var: float = 1.0) -> float:
    """
    E[max SR] under H0: true SR = 0 across N independent trials.
    SR_0 = sqrt(V) * ((1-γ) Z^{-1}(1-1/N) + γ Z^{-1}(1-1/(N e)))
    """
    n = max(int(n_trials), 2)
    v = max(float(sr_var), 1e-12)
    z1 = norm.ppf(1.0 - 1.0 / n)
    z2 = norm.ppf(1.0 - 1.0 / (n * EULER_E))
    return float(np.sqrt(v) * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2))


def probabilistic_sharpe(
    sr: float,
    n_obs: int,
    skew: float,
    kurtosis: float,
    sr_benchmark: float = 0.0,
) -> float:
    """
    PSR = Φ( (SR - SR*) * sqrt(T-1) / sqrt(1 - γ3 SR + ((γ4-1)/4) SR^2) )
    kurtosis is the raw 4th moment (3 = normal), not excess.
    """
    if not np.isfinite(sr) or n_obs < 3:
        return float("nan")
    denom = 1.0 - skew * sr + ((kurtosis - 1.0) / 4.0) * (sr**2)
    if denom <= 0:
        return float("nan")
    z = (sr - sr_benchmark) * np.sqrt(n_obs - 1) / np.sqrt(denom)
    return float(norm.cdf(z))


def deflated_sharpe(
    returns: np.ndarray,
    n_trials: int,
    sr_trials_var: float | None = None,
) -> dict:
    """
    Compute DSR and components from a return series (e.g. daily PnL).

    Parameters
    ----------
    returns : array
        Strategy returns used for Sharpe (same frequency as T).
        SR is non-annualized (mean/std); SR_annual is reported separately.
    n_trials : int
        Estimated number of independent configurations tried to select this strategy
        (thresholds, features, gates, meta-label tweaks, etc.).
    sr_trials_var : float, optional
        Variance of *non-annualized* Sharpe estimates across those trials.
        If None, uses the null approximation Var(SR) ≈ 1/(T-1) for IID normal returns.
        Do NOT pass 1.0 unless your trial Sharpes are standardized that way — that
        makes SR_0 enormous vs non-annualized SR and collapses DSR to ~0.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 3:
        return {
            "sr": float("nan"),
            "sr_annual": float("nan"),
            "sr0": float("nan"),
            "psr_zero": float("nan"),
            "dsr": float("nan"),
            "n_obs": t,
            "n_trials": n_trials,
            "skew": float("nan"),
            "kurtosis": float("nan"),
            "significant_95": False,
        }

    sr = non_annualized_sharpe(r)
    skew = float(pd_skew(r))
    kurt = float(pd_kurtosis(r))  # Fisher=False → raw kurtosis
    # Null variance of non-annualized SR ≈ 1/(T-1); override if measured across trials
    var = (1.0 / (t - 1)) if sr_trials_var is None else float(sr_trials_var)
    sr0 = expected_max_sharpe(n_trials, sr_var=var)
    psr0 = probabilistic_sharpe(sr, t, skew, kurt, sr_benchmark=0.0)
    dsr = probabilistic_sharpe(sr, t, skew, kurt, sr_benchmark=sr0)
    sr_ann = sr * np.sqrt(252) if np.isfinite(sr) else float("nan")

    return {
        "sr": sr,
        "sr_annual": float(sr_ann),
        "sr0": sr0,
        "psr_zero": psr0,
        "dsr": dsr,
        "n_obs": t,
        "n_trials": int(n_trials),
        "sr_trials_var": var,
        "skew": skew,
        "kurtosis": kurt,
        "significant_95": bool(dsr >= 0.95) if np.isfinite(dsr) else False,
    }


def pd_skew(r: np.ndarray) -> float:
    r = np.asarray(r, dtype=float)
    m = r.mean()
    s = r.std(ddof=1)
    if s <= 1e-18:
        return 0.0
    return float(np.mean(((r - m) / s) ** 3))


def pd_kurtosis(r: np.ndarray) -> float:
    """Raw kurtosis (normal = 3)."""
    r = np.asarray(r, dtype=float)
    m = r.mean()
    s = r.std(ddof=1)
    if s <= 1e-18:
        return 3.0
    return float(np.mean(((r - m) / s) ** 4))


def dsr_sensitivity(
    returns: np.ndarray,
    trial_grid: list[int] | None = None,
) -> list[dict]:
    """DSR across a grid of assumed independent-trial counts."""
    trial_grid = trial_grid or [5, 10, 25, 50, 100, 200, 500]
    return [{"n_trials": n, **deflated_sharpe(returns, n_trials=n)} for n in trial_grid]
