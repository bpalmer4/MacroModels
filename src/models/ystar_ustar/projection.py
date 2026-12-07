"""Project inflation and unemployment from the saved run, given a path for GDP.

For each posterior draw and each quarter after the run's data end:

    y*_h  = y*_{h-1} + g                     g held at the draw's last trend growth
    gap_h has two readings, combined by their precisions:
      from GDP:        log_gdp_h - y*_h = gap_h + e_c             (sd sigma_e)
      from the model:  gap_h = c x (ann(pi_h) - a) + v_h          (sd sigma_v)
                       with pi_h from the Phillips curve, which itself depends on
                       gap_h through Okun, solved together (ann() linearised
                       about last quarter's rate)
    pi_h  = q(a) + lambda [pi_{h-1} - q(a)] + (1 - lambda) beta_pi excess
            + gamma (u_h - u*)/u_h + gamma_ue (ue_h - ue*)/ue_h + e_p
    u_h   = u* - beta gap_h + e_o,   ue_h = ue* - beta_ue gap_h + e_ue

Held for the horizon, as in `JointResults.disinflation_unemployment`: u* and
ue* at their last values, the expectations excess where it stands, and the
supply terms (import prices, GSCPI) at zero. A quarter whose trimmed mean is
already published takes the published rate instead of the Phillips curve's.
"""

import mgplot as mg
import numpy as np
import pandas as pd

from src.data.abs_loader import load_series
from src.data.gdp import get_log_gdp
from src.data.inflation import get_trimmed_mean_qrtly_from_index
from src.data.series_specs import LABOUR_FORCE_TOTAL, UNEMPLOYED_TOTAL
from src.models.ystar_ustar.results import JointResults, load_results
from src.paths import CHARTS
from src.utilities.rate_conversion import annualize, quarterly

CHART_DIR = CHARTS / "ystar-ustar-projection"

# RBA Statement on Monetary Policy, November 2026, Table 3.1 (forecasts
# finalised 28 October): year-ended GDP growth and trimmed mean inflation.
RBA_GDP_YEAR_ENDED = {"2026Q4": 1.6, "2027Q2": 1.6, "2027Q4": 1.3}
RBA_TRIMMED_MEAN = {"2026Q4": 3.6, "2027Q2": 3.5, "2027Q4": 2.9}
RBA_UNEMPLOYMENT = {"2026Q4": 4.7, "2027Q2": 4.8, "2027Q4": 4.9}
RBA_SOURCE = "RBA SMP Nov 2026"

QUARTERS_PER_YEAR = 4
HALF_YEAR = 2
REPORT_QUARTERS = ("2026Q4", "2027Q2", "2027Q4")
CHART_FROM = pd.Period("2019Q1", "Q-DEC")
RBA_MARKER_SIZE = 5  # points: the RBA's three forecast dates
TARGET_CEILING = 3.0
SEED = 20261202

# The gap's two readings are solved together through 1 - c x A x slope; near
# zero, inflation and the gap feed each other without limit, so the share of
# draws below this is reported.
SMALL_DIVISOR = 0.2

# Posterior scalars the projection uses, and the states it starts from.
PARAMETERS = (
    "lambda_pi",
    "beta_pi",
    "gamma_pi",
    "gamma_ue",
    "beta_okun",
    "beta_okun_ue",
    "c",
    "sigma_v",
    "sigma_e",
    "epsilon_pi",
)
LAST_STATES = ("potential_output", "trend_growth", "ustar", "uestar")

RBA_PATH = "GDP on the RBA's path"
POTENTIAL_PATH = "GDP growing at potential"


def _draws(results: JointResults, name: str) -> np.ndarray:
    """Return a posterior variable's draws: (S,) for a scalar, (S, T) for a time series."""
    values = np.asarray(results.posterior[name].values, dtype=float)
    chains, draws = values.shape[:2]
    return values.reshape(chains * draws, *values.shape[2:])


def rba_log_gdp(results: JointResults, horizon: pd.PeriodIndex) -> np.ndarray:
    """Log GDP x 100 along the RBA's path: equal quarterly growth within each half-year.

    The quarters of each half-year not yet published grow at the rate that
    hits the RBA's year-ended figure at its end, given the quarters before;
    published quarters keep their actual growth.
    """
    log_gdp = np.asarray(results.obs["log_gdp"], dtype=float)
    growth = dict(zip(results.obs_index[1:], np.diff(log_gdp), strict=True))
    # GDP published after the run's sample ends (it stops where its slowest input does).
    published = get_log_gdp().data.dropna().diff()
    for q, rate in zip(published.index, published.to_numpy(dtype=float), strict=True):
        if isinstance(q, pd.Period) and q > results.obs_index[-1]:
            growth[q] = float(rate)
    for end, target in RBA_GDP_YEAR_ENDED.items():
        quarter = pd.Period(end, "Q-DEC")
        window = pd.period_range(quarter - (QUARTERS_PER_YEAR - 1), quarter, freq="Q-DEC")
        # Quarters of the half-year not yet published share what the target leaves.
        unknown = [q for q in window[-HALF_YEAR:] if q not in growth]
        if not unknown:
            continue
        known = sum(growth[q] for q in window if q in growth)
        for q in unknown:
            growth[q] = (target - known) / len(unknown)
    missing = [q for q in horizon if q not in growth]
    if missing:
        msg = f"the RBA path does not cover {missing}"
        raise ValueError(msg)
    return log_gdp[-1] + np.cumsum([growth[q] for q in horizon])


def _anchor_and_excess(results: JointResults) -> tuple[float, float, float]:
    """Return the anchor (annual), its quarterly rate, and the expectations excess held for the horizon."""
    anchor = float(results.anchor_annual[-1])
    qa = quarterly(anchor)
    expectations_q = quarterly(float(np.asarray(results.obs["pi_exp"], dtype=float)[-1]))
    if not isinstance(qa, float) or not isinstance(expectations_q, float):
        msg = "quarterly() of a float should be a float"
        raise TypeError(msg)
    return anchor, qa, expectations_q - qa


def project(
    results: JointResults,
    horizon: pd.PeriodIndex,
    log_gdp: np.ndarray | None,
    observed_u: dict[pd.Period, float],
    published: dict[pd.Period, float],
) -> dict[str, np.ndarray]:
    """Return (S, H) paths of quarterly inflation, unemployment and the gap.

    With `log_gdp` None, GDP grows at potential: each draw's last GDP-implied
    gap is carried forward. A quarter in `published` takes that quarterly
    trimmed mean rate; the run's last quarter there starts the inflation lag.
    A quarter in `observed_u` takes that unemployment rate, and Okun's law makes it a third reading of the gap,
    `(u* - u) / beta` with sd `sigma_okun / |beta|`.
    """
    rng = np.random.default_rng(SEED)
    anchor, qa, excess = _anchor_and_excess(results)

    p = {name: _draws(results, name) for name in PARAMETERS}
    lam, beta_pi, c = p["lambda_pi"], p["beta_pi"], p["c"]
    slope_parts = (p["gamma_pi"] * p["beta_okun"], p["gamma_ue"] * p["beta_okun_ue"])
    sigma_v, sigma_e = p["sigma_v"], p["sigma_e"]
    sigma_o = float(results.constants["sigma_okun"])

    last = {name: _draws(results, name)[:, -1] for name in LAST_STATES}
    ystar = last["potential_output"]
    carried_gap = np.asarray(results.obs["log_gdp"], dtype=float)[-1] - ystar

    n = len(ystar)
    pi_prev = np.full(n, published[results.obs_index[-1]])
    u_prev = np.full(n, float(np.asarray(results.obs["u"], dtype=float)[-1]))
    ue_prev = np.full(n, float(np.asarray(results.obs["ue"], dtype=float)[-1]))

    out = {k: np.empty((n, len(horizon))) for k in ("pi", "u", "gap", "d")}
    for h, quarter in enumerate(horizon):
        ystar = ystar + last["trend_growth"]
        observed_gap = (log_gdp[h] - ystar) if log_gdp is not None else carried_gap
        base = qa + lam * (pi_prev - qa) + (1 - lam) * beta_pi * excess + p["epsilon_pi"] * rng.standard_normal(n)
        slope = -(slope_parts[0] / u_prev + slope_parts[1] / ue_prev)  # inflation per unit of gap

        if quarter in published:
            pi = np.full(n, published[quarter])
            prior_mean = c * (annualize(pi) - anchor)
            prior_sd = sigma_v
            divisor = np.ones(n)
        else:
            ann_prev = annualize(pi_prev)
            ann_slope = QUARTERS_PER_YEAR * (1 + pi_prev / 100) ** (QUARTERS_PER_YEAR - 1)
            divisor = 1 - c * ann_slope * slope
            prior_mean = c * (ann_prev + ann_slope * (base - pi_prev) - anchor) / divisor
            prior_sd = sigma_v / np.abs(divisor)

        precision = 1 / prior_sd**2 + 1 / sigma_e**2
        weighted = prior_mean / prior_sd**2 + observed_gap / sigma_e**2
        if quarter in observed_u:
            okun_precision = (p["beta_okun"] / sigma_o) ** 2
            precision = precision + okun_precision
            weighted = weighted + (last["ustar"] - observed_u[quarter]) / p["beta_okun"] * okun_precision
        gap = weighted / precision + rng.standard_normal(n) / np.sqrt(precision)
        if quarter not in published:
            pi = base + slope * gap

        u_mean = last["ustar"] - p["beta_okun"] * gap
        if quarter in observed_u:
            u_mean = np.full(n, observed_u[quarter])
        ue_mean = last["uestar"] - p["beta_okun_ue"] * gap
        out["pi"][:, h] = pi
        noise = 0.0 if quarter in observed_u else sigma_o * rng.standard_normal(n)
        out["u"][:, h] = u_mean + noise
        out["gap"][:, h] = gap
        out["d"][:, h] = divisor
        pi_prev, u_prev, ue_prev = pi, u_mean, ue_mean
    return out


def published_unemployment(results: JointResults) -> dict[pd.Period, float]:
    """Return Labour Force unemployment for the quarters after the run.

    Built as the model's series is: unemployed over labour force, each a
    quarterly mean of the monthly counts, except that the latest quarter uses
    whatever months are out.
    """
    monthly = pd.DataFrame(
        {"unemployed": load_series(UNEMPLOYED_TOTAL).data, "labour force": load_series(LABOUR_FORCE_TOTAL).data}
    ).dropna()
    months = monthly.index
    if not isinstance(months, pd.PeriodIndex):
        msg = "unemployment must have a PeriodIndex"
        raise TypeError(msg)
    by_quarter = monthly.groupby(months.asfreq("Q-DEC"))
    means = by_quarter.mean()
    months_in = dict(zip(means.index, by_quarter.size().to_numpy(), strict=True))
    rate = 100 * means["unemployed"] / means["labour force"]
    after = rate[rate.index > results.obs_index[-1]]
    imposed: dict[pd.Period, float] = {}
    print("Imposed unemployment (Labour Force Survey, the model's own series):")
    for q, value in zip(after.index, after.to_numpy(dtype=float), strict=True):
        if not isinstance(q, pd.Period):
            msg = "quarters must be Periods"
            raise TypeError(msg)
        imposed[q] = float(value)
        print(f"  {q}: {imposed[q]:.2f} from {months_in[q]} month(s)")
    return imposed


def _year_ended(history: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Year-ended per cent change along each path, from quarterly per cent changes."""
    hist = np.tile(history[-(QUARTERS_PER_YEAR - 1) :], (path.shape[0], 1))
    growth = 1 + np.concatenate([hist, path], axis=1) / 100
    windows = np.lib.stride_tricks.sliding_window_view(growth, QUARTERS_PER_YEAR, axis=1)
    return (windows.prod(axis=2) - 1) * 100


def main() -> None:
    """Print the projection against the RBA's forecast and chart it."""
    results = load_results()
    last = results.obs_index[-1]
    horizon = pd.period_range(last + 1, pd.Period(REPORT_QUARTERS[-1], "Q-DEC"), freq="Q-DEC")
    # Unrounded: compounding the published one-decimal rates misstates year-ended inflation.
    tm = get_trimmed_mean_qrtly_from_index().data.dropna()
    history = tm.reindex(results.obs_index).to_numpy(dtype=float)

    observed_u = published_unemployment(results)
    published = dict(zip(tm.index, tm.to_numpy(dtype=float), strict=True))
    runs = {
        RBA_PATH: project(results, horizon, rba_log_gdp(results, horizon), observed_u, published),
        POTENTIAL_PATH: project(results, horizon, None, observed_u, published),
    }
    growth = pd.Series(_draws(results, "trend_growth")[:, -1] * QUARTERS_PER_YEAR)
    print(f"Saved run ends {last}; projecting {horizon[0]} to {horizon[-1]}")
    print(f"Potential growth at the end of the run: {growth.median():.2f}% a year (median)")
    d = runs[RBA_PATH]["d"]
    print(
        f"Simultaneity divisor 1 - c x A x slope: median {np.median(d):.2f}, "
        f"below {SMALL_DIVISOR:g} in {(d < SMALL_DIVISOR).mean():.1%}"
    )

    rows = []
    for name, run in runs.items():
        ye = _year_ended(history, run["pi"])
        for q in REPORT_QUARTERS:
            i = horizon.get_loc(pd.Period(q, "Q-DEC"))
            rows.append(
                {
                    "path": name,
                    "quarter": q,
                    "trimmed mean y/y": np.median(ye[:, i]),
                    "70% low": np.quantile(ye[:, i], 0.15),
                    "70% high": np.quantile(ye[:, i], 0.85),
                    f"P(< {TARGET_CEILING:g})": (ye[:, i] < TARGET_CEILING).mean(),
                    "unemployment": np.median(run["u"][:, i]),
                    "output gap": np.median(run["gap"][:, i]),
                    "RBA trimmed mean": RBA_TRIMMED_MEAN[q],
                }
            )
    print(pd.DataFrame(rows).set_index(["path", "quarter"]).round(2).to_string())

    mg.set_chart_dir(str(CHART_DIR))
    mg.clear_chart_dir()
    actual = (
        (1 + pd.Series(history, index=results.obs_index) / 100).rolling(QUARTERS_PER_YEAR).apply(np.prod, raw=True) - 1
    ) * 100
    _projection_chart(
        title="Trimmed mean, year-ended: ystar_ustar projection",
        actual=actual[actual.index >= CHART_FROM],
        paths={name: _year_ended(history, run["pi"]) for name, run in runs.items()},
        rba_points=RBA_TRIMMED_MEAN,
        horizon=horizon,
        axhline={"y": TARGET_CEILING, "color": "gray", "linestyle": ":", "linewidth": 1},
    )

    u = pd.Series(np.asarray(results.obs["u"], dtype=float), index=results.obs_index)
    ustar = results.ustar_posterior().median(axis=1)
    ustar = pd.concat([ustar, pd.Series(ustar.iloc[-1], index=horizon)])
    _projection_chart(
        title="Unemployment rate: ystar_ustar projection",
        actual=u[u.index >= CHART_FROM],
        paths={name: run["u"] for name, run in runs.items()},
        rba_points=RBA_UNEMPLOYMENT,
        horizon=horizon,
        extra={"u* (held over the projection)": ustar[ustar.index >= CHART_FROM]},
    )
    print(f"\nCharts written to: {CHART_DIR}")


def _projection_chart(
    *,
    title: str,
    actual: pd.Series,
    paths: dict[str, np.ndarray],
    rba_points: dict[str, float],
    horizon: pd.PeriodIndex,
    axhline: dict[str, object] | None = None,
    extra: dict[str, pd.Series] | None = None,
) -> None:
    """Chart actuals, each path's median, the RBA-path band and the RBA's forecast points.

    Each projection starts from the last actual, so the lines join.
    """
    start = actual.iloc[-1:]
    rba = paths[RBA_PATH]
    band = pd.concat(
        [
            pd.DataFrame({"low": start, "high": start}),
            pd.DataFrame(
                {"low": np.quantile(rba, 0.15, axis=0), "high": np.quantile(rba, 0.85, axis=0)}, index=horizon
            ),
        ]
    )
    medians = {name: pd.concat([start, pd.Series(np.median(p, axis=0), index=horizon)]) for name, p in paths.items()}
    points = pd.Series(rba_points.values(), index=pd.PeriodIndex(list(rba_points), freq="Q-DEC"))
    extra = extra or {}
    lines = pd.DataFrame({"Actual": actual, **medians, f"{RBA_SOURCE} forecast": points, **extra})
    ax = mg.fill_between_plot(band, color="cornflowerblue", alpha=0.3, label="70% interval, RBA GDP path")
    mg.line_plot(
        lines,
        ax=ax,
        color=["darkblue", "darkorange", "gray", "brown"] + ["darkred"] * len(extra),
        width=[2.0, 2.0, 1.5, 1.5] + [1.5] * len(extra),
        style=["-", "-", "--", "-"] + ["-."] * len(extra),
        marker=["none", "none", "none", "o"] + ["none"] * len(extra),
        markersize=RBA_MARKER_SIZE,
        annotate=False,
        dropna=False,
    )
    mg.finalise_plot(
        ax,
        title=title,
        ylabel="Per cent",
        lfooter=f"Australia. Quarterly. Model data to {horizon[0] - 1}. ",
        rfooter=f"Source: ABS, {RBA_SOURCE}",
        legend={"loc": "best", "fontsize": "x-small"},
        axhline=axhline,
        show=False,
    )


if __name__ == "__main__":
    main()
