"""
Supervised 3-state Gaussian HMM for regime smoothing.

IMPORTANT: Inference uses causal forward filtering only.
Full-path Viterbi / forward-backward uses future observations and leaks
into regime labels at time t — do not use those for live or OOS predict.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import REGIME_STATES


def _raw_obs(df: pd.DataFrame) -> np.ndarray:
    cols = []
    for c in ("ret_1m", "ret_5m", "vol_15m", "forecast_vol", "bank_breadth", "india_vix_z"):
        if c in df.columns:
            cols.append(df[c].fillna(0.0).to_numpy(dtype=float))
        else:
            cols.append(np.zeros(len(df)))
    return np.column_stack(cols)


def _gauss_logpdf(x: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    var = np.maximum(var, 1e-8)
    return -0.5 * (
        np.sum(np.log(2 * np.pi * var)) + np.sum((x - mean) ** 2 / var, axis=1)
    )


class RegimeHMM:
    def __init__(self, n_states: int = 3):
        self.n_states = n_states
        self.means_: np.ndarray | None = None
        self.vars_: np.ndarray | None = None
        self.trans_: np.ndarray | None = None
        self.start_: np.ndarray | None = None
        self.mu_scale_: np.ndarray | None = None
        self.sd_scale_: np.ndarray | None = None

    def fit(self, df: pd.DataFrame, state_col: str = "regime_id") -> "RegimeHMM":
        raw = _raw_obs(df)
        self.mu_scale_ = np.nanmean(raw, axis=0)
        self.sd_scale_ = np.nanstd(raw, axis=0)
        self.sd_scale_ = np.where(self.sd_scale_ < 1e-8, 1.0, self.sd_scale_)
        x = (raw - self.mu_scale_) / self.sd_scale_
        y = df[state_col].to_numpy(dtype=int)
        d = x.shape[1]
        means = np.zeros((self.n_states, d))
        vars_ = np.ones((self.n_states, d))
        for s in range(self.n_states):
            xs = x[y == s]
            if len(xs) < 5:
                means[s] = 0.0
                vars_[s] = 1.0
            else:
                means[s] = xs.mean(axis=0)
                vars_[s] = xs.var(axis=0) + 1e-4

        trans = np.ones((self.n_states, self.n_states))
        start = np.ones(self.n_states)
        for t in range(1, len(y)):
            trans[y[t - 1], y[t]] += 1
        start[y[0]] += 1
        self.trans_ = trans / trans.sum(axis=1, keepdims=True)
        self.start_ = start / start.sum()
        self.means_ = means
        self.vars_ = vars_
        return self

    def _scale(self, df: pd.DataFrame) -> np.ndarray:
        raw = _raw_obs(df)
        assert self.mu_scale_ is not None and self.sd_scale_ is not None
        return (raw - self.mu_scale_) / self.sd_scale_

    def filter_forward(self, df: pd.DataFrame) -> np.ndarray:
        """
        Causal filtered regime path: argmax P(state_t | obs_0..t).
        No future bars enter the estimate at t.
        """
        assert self.means_ is not None and self.trans_ is not None
        x = self._scale(df)
        t_len = len(x)
        n = self.n_states
        log_emit = np.zeros((t_len, n))
        for s in range(n):
            log_emit[:, s] = _gauss_logpdf(x, self.means_[s], self.vars_[s])

        log_trans = np.log(self.trans_ + 1e-12)
        log_start = np.log(self.start_ + 1e-12)

        # Forward filtered (normalized in log space each step)
        log_alpha = np.full((t_len, n), -np.inf)
        log_alpha[0] = log_start + log_emit[0]
        log_alpha[0] -= np.logaddexp.reduce(log_alpha[0])
        for t in range(1, t_len):
            for s in range(n):
                log_alpha[t, s] = (
                    np.logaddexp.reduce(log_alpha[t - 1] + log_trans[:, s]) + log_emit[t, s]
                )
            log_alpha[t] -= np.logaddexp.reduce(log_alpha[t])
        return np.argmax(log_alpha, axis=1).astype(int)

    def decode(self, df: pd.DataFrame) -> np.ndarray:
        """Default decode = causal forward filter (safe for predict/OOS)."""
        return self.filter_forward(df)

    def viterbi(self, df: pd.DataFrame) -> np.ndarray:
        """
        Offline-only smoothed path. Uses the full sequence — DO NOT use for
        live prediction or OOS features (lookahead via future emissions).
        """
        assert self.means_ is not None and self.trans_ is not None
        x = self._scale(df)
        t_len = len(x)
        n = self.n_states
        log_emit = np.zeros((t_len, n))
        for s in range(n):
            log_emit[:, s] = _gauss_logpdf(x, self.means_[s], self.vars_[s])

        log_trans = np.log(self.trans_ + 1e-12)
        log_start = np.log(self.start_ + 1e-12)

        dp = np.full((t_len, n), -np.inf)
        ptr = np.zeros((t_len, n), dtype=int)
        dp[0] = log_start + log_emit[0]
        for t in range(1, t_len):
            for s in range(n):
                scores = dp[t - 1] + log_trans[:, s]
                ptr[t, s] = int(np.argmax(scores))
                dp[t, s] = scores[ptr[t, s]] + log_emit[t, s]

        path = np.zeros(t_len, dtype=int)
        path[-1] = int(np.argmax(dp[-1]))
        for t in range(t_len - 2, -1, -1):
            path[t] = ptr[t + 1, path[t + 1]]
        return path

    def predict_states(self, df: pd.DataFrame) -> pd.Series:
        ids = self.decode(df)
        names = [REGIME_STATES[i] if i < len(REGIME_STATES) else "high_vol" for i in ids]
        return pd.Series(names, index=df.index, name="hmm_regime")
