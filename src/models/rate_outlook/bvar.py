"""A Minnesota-prior BVAR and its scenario simulation.

Estimation is equation by equation with the prior's error variances fixed at
AR(1) residual variances, the textbook closed form. The posterior for each
equation's coefficients is Normal; the shock covariance is taken from the
posterior-mean residuals.

Simulation draws coefficients from that posterior and shocks from the
covariance. Two kinds of step:

- observe: some variables are already published for the quarter. The others
  are drawn from the shock distribution conditional on the published ones.
- policy: the cash rate is set to the scenario's value. Identification is
  recursive in VARIABLES order, so the macro variables ordered before the
  cash rate take their own shocks and the policy shock is whatever puts the
  cash rate on its path. With no rate given, the policy shock is drawn too.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.models.rate_outlook import CASH, LAMBDA_CROSS, LAMBDA_TIGHT, LEVELS, LOCKDOWN, N_LAGS, VARIABLES

DIFFUSE = 1e6  # prior variance on the constant


@dataclass
class BVARFit:
    """Posterior moments: per-equation coefficient means and covariances."""

    means: np.ndarray  # (1 + n * N_LAGS, n)
    covs: list[np.ndarray]  # one (k, k) per equation
    sigma: np.ndarray  # (n, n) shock covariance
    n_obs: int


def _lag_rows(panel: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Regressand and regressor matrices, without rows touching the lockdown."""
    idx = panel.index
    if not isinstance(idx, pd.PeriodIndex):
        msg = "panel must have a PeriodIndex"
        raise TypeError(msg)
    values = panel.to_numpy(dtype=float)
    in_lockdown = (idx >= LOCKDOWN[0]) & (idx <= LOCKDOWN[1])
    ys, xs = [], []
    for t in range(N_LAGS, len(panel)):
        if in_lockdown[t - N_LAGS : t + 1].any():
            continue
        ys.append(values[t])
        xs.append(np.concatenate([[1.0], *[values[t - lag] for lag in range(1, N_LAGS + 1)]]))
    return np.array(ys), np.array(xs)


def _ar1_sd(series: np.ndarray) -> float:
    """Residual standard deviation of an AR(1) with constant."""
    x = np.column_stack([np.ones(len(series) - 1), series[:-1]])
    beta, *_ = np.linalg.lstsq(x, series[1:], rcond=None)
    return float(np.std(series[1:] - x @ beta, ddof=2))


def fit(panel: pd.DataFrame) -> BVARFit:
    """Fit the BVAR to a balanced panel in VARIABLES order."""
    y, x = _lag_rows(panel)
    n = len(VARIABLES)
    k = x.shape[1]
    sd = np.array([_ar1_sd(panel[v].to_numpy(dtype=float)) for v in VARIABLES])

    means = np.zeros((k, n))
    covs = []
    for i, var in enumerate(VARIABLES):
        prior_mean = np.zeros(k)
        prior_var = np.full(k, DIFFUSE)
        for lag in range(1, N_LAGS + 1):
            for j in range(n):
                col = 1 + (lag - 1) * n + j
                scale = 1.0 if j == i else LAMBDA_CROSS * sd[i] / sd[j]
                prior_var[col] = (LAMBDA_TIGHT * scale / lag) ** 2
        if var in LEVELS:
            prior_mean[1 + i] = 1.0
        s2 = sd[i] ** 2
        precision = np.diag(1 / prior_var) + x.T @ x / s2
        cov = np.linalg.inv(precision)
        means[:, i] = cov @ (prior_mean / prior_var + x.T @ y[:, i] / s2)
        covs.append(cov)

    resid = y - x @ means
    sigma = resid.T @ resid / len(y)
    return BVARFit(means=means, covs=covs, sigma=sigma, n_obs=len(y))


@dataclass
class Step:
    """One simulated quarter: published values to condition on, or a cash rate to set."""

    observed: dict[str, float] | None = None  # observe step
    cash: float | None = None  # policy step; None draws the policy shock


def simulate(bvar: BVARFit, history: pd.DataFrame, steps: list[Step], n_draws: int, seed: int) -> np.ndarray:
    """Return simulated paths, shape (n_draws, len(steps), n), in VARIABLES order."""
    rng = np.random.default_rng(seed)
    n = len(VARIABLES)
    c = VARIABLES.index(CASH)
    chol_sigma = np.linalg.cholesky(bvar.sigma)
    chol_coef = [np.linalg.cholesky(cov) for cov in bvar.covs]
    start = history[VARIABLES].to_numpy(dtype=float)[-N_LAGS:]

    out = np.empty((n_draws, len(steps), n))
    for d in range(n_draws):
        coef = bvar.means + np.column_stack([chol_coef[i] @ rng.standard_normal(len(bvar.covs[i])) for i in range(n)])
        lags = list(start)
        for h, step in enumerate(steps):
            x = np.concatenate([[1.0], *[lags[-lag] for lag in range(1, N_LAGS + 1)]])
            mean = x @ coef
            if step.observed is not None:
                y = _conditional_draw(mean, bvar.sigma, step.observed, rng)
            else:
                e = rng.standard_normal(n)
                if step.cash is not None:
                    e[c] = (step.cash - mean[c] - chol_sigma[c, :c] @ e[:c]) / chol_sigma[c, c]
                y = mean + chol_sigma @ e
            out[d, h] = y
            lags.append(y)
    return out


def _conditional_draw(
    mean: np.ndarray, sigma: np.ndarray, observed: dict[str, float], rng: np.random.Generator
) -> np.ndarray:
    """Draw a quarter given some of its values, from the Gaussian shock distribution."""
    known = [VARIABLES.index(v) for v in observed]
    free = [i for i in range(len(VARIABLES)) if i not in known]
    y = mean.copy()
    y[known] = [observed[v] for v in observed]
    if free:
        u_known = y[known] - mean[known]
        s_kk = sigma[np.ix_(known, known)]
        s_fk = sigma[np.ix_(free, known)]
        gain = s_fk @ np.linalg.inv(s_kk)
        cond_cov = sigma[np.ix_(free, free)] - gain @ s_fk.T
        y[free] = mean[free] + gain @ u_known + np.linalg.cholesky(cond_cov) @ rng.standard_normal(len(free))
    return y
