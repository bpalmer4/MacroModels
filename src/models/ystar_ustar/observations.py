"""Observation assembly for the joint y*/u* model.

Seven series on one aligned quarterly sample:

- log GDP x 100                        (ABS 5206.0, chain volume, SA)
- trimmed mean inflation, y/y %        (ABS 6401.0)  -> defines the gap
- trimmed mean inflation, q/q %        (ABS 6401.0)  -> the Phillips curve's LHS
  and, under `inflation_lag`, its value last quarter
- unemployment rate, %                 (ABS 6202.0 via `labour_force`), or
  the underutilisation rate, %          (ABS 6202.0) under `--slack underutilisation`
- underemployment rate, %               (ABS 6202.0), added under `--slack both`
- inflation expectations, %            (the `expectations` model's saved output)
- import price growth, lagged annual   (ABS 6457.0)
- GSCPI, lagged                        (live series)
- unit labour cost growth, q/q %       (ABS 5206.0), added under `ulc_phillips`

**Two inflation horizons, and it is a live specification choice rather than
housekeeping.** `ystar` defines the gap on the four-quarter rate, because there
inflation is a regressor and never a dependent variable, so overlapping
observations cost nothing and "at target" is an annual concept. `ustar`
estimates the Phillips curve on the quarterly rate, because there inflation is
the dependent variable and a four-quarter series shares three of its four
quarters with its own lag.

Here inflation is both at once, which neither parent had to face. Keeping the
horizons apart is the only thing stopping the Phillips curve's regressor from
containing its own left-hand side exactly. On the quarterly basis the gap is
c·(ann(pi_q) - anchor), a monotone transform of the Phillips curve's dependent
variable, so that correlation is 1.0 by construction to within rounding. On the annual basis it is
0.828, measured on this sample.

That is a reason to prefer "annual", not a reason to think the problem is
handled. The correlation is not the same quantity as the contamination share of
gamma_pi, which in `ustar` is 21.4% of the regressor's variance, and nothing
here has established what that share becomes under either basis.
`ModelConfig.gap_pi_basis` exists so the comparison can be run rather than
argued.

Unlike `ustar`, nothing here is read from a completed model run except
expectations. The output gap is estimated rather than imported, which is the
point of the exercise.
"""

import numpy as np
import pandas as pd

from src.data.expectations_model import get_model_expectations_short, get_model_expectations_unanchored
from src.data.gdp import get_log_gdp
from src.data.gscpi_live import get_gscpi_qrtly_live
from src.data.import_prices import get_import_price_growth_lagged_annual
from src.data.inflation import (
    get_trimmed_mean_annual,
    get_trimmed_mean_qrtly,
    get_trimmed_mean_qrtly_from_index,
)
from src.data.labour_force import (
    get_underemployment_rate_qrtly,
    get_underutilisation_rate_qrtly,
    get_unemployment_rate_qrtly,
)
from src.data.ulc import get_ulc_growth_qrtly
from src.models.common.sources import SourceSet
from src.models.ystar_ustar.config import SHORT_EXPECTATIONS_START
from src.utilities.rate_conversion import annualize

_NAME_WIDTH = 34


def _gscpi_lagged(index: pd.Index, sources: SourceSet, lag: int = 2) -> pd.Series:
    """Return the GSCPI, lagged, unmasked, from the live source.

    Both choices are `ustar`'s and the reasons carry over unchanged. Unmasked,
    so the coefficient is identified on the whole history rather than on the
    pandemic alone. Live, because the checked-in workbook stops at 2024Q1 while
    the published series runs past 2026, and unmasked those quarters matter.

    Zero-filled before the index begins in 1998Q1: GSCPI is standardised in
    deviations from its own mean, so zero is neutral pressure rather than a
    hole in the data, and the alternative would cost five years of sample.
    """
    gscpi = sources.take(get_gscpi_qrtly_live(), "GSCPI, lagged", key="gscpi").astype(float)
    return gscpi.shift(lag).reindex(index).fillna(0.0)


def _phillips_columns(
    sources: SourceSet,
    *,
    pi_source: str,
    inflation_lag: bool,
    inflation_lag_window: int,
    expectations_series: str,
) -> dict[str, pd.Series]:
    """Return the series only the Phillips curve reads, on their full histories.

    Quarterly inflation (published, or from the index), its lag, expectations
    (and the short-run series for the excess when selected), import prices
    and the GSCPI.
    """
    columns: dict[str, pd.Series] = {}
    if pi_source == "index":
        columns["pi_qtr"] = sources.take(
            get_trimmed_mean_qrtly_from_index(), "trimmed mean q/q (from index)", key="pi_qtr")
    else:
        columns["pi_qtr"] = sources.take(get_trimmed_mean_qrtly(), "trimmed mean q/q", key="pi_qtr")
    if inflation_lag:
        # Shifted and averaged on the full history, so the first sample
        # quarter still has its lags. A window of one is the plain lag.
        columns["pi_qtr_lag"] = columns["pi_qtr"].shift(1).rolling(inflation_lag_window).mean()
    try:
        columns["pi_exp"] = sources.take(
            get_model_expectations_unanchored(), "expectations", key="pi_exp",
        ).astype(float)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "No saved expectations model output found. The Phillips curve reads the "
            "unanchored expectations series, so the expectations model must be run "
            "first: ./run-expectations.sh. To estimate without it, use --no-phillips, "
            "but note that u* is then a trend through unemployment rather than a NAIRU.",
        ) from exc
    if expectations_series == "short":
        short = sources.take(get_model_expectations_short(), "short-run expectations", key="pi_exp_short")
        short = short.astype(float).reindex(columns["pi_exp"].index)
        first = pd.Period(SHORT_EXPECTATIONS_START, freq="Q")
        columns["pi_exp_phillips"] = short.where(short.index >= first, columns["pi_exp"])
    columns["d4pm"] = sources.take(
        get_import_price_growth_lagged_annual(), "import price growth", key="d4pm",
    )
    columns["gscpi"] = _gscpi_lagged(columns["pi_qtr"].index, sources)
    return columns


def _align(columns: dict[str, pd.Series], start: str | None, end: str | None) -> pd.DataFrame:
    """Put the series on one quarterly index, drop partial rows, trim the sample."""
    df = pd.DataFrame(columns)

    period_index = df.index
    if not isinstance(period_index, pd.PeriodIndex):
        period_index = pd.PeriodIndex(period_index, freq="Q")
    df.index = period_index.asfreq("Q")
    df = df.dropna()

    if start:
        df = df.loc[df.index >= pd.Period(start, "Q")]
    if end:
        df = df.loc[df.index <= pd.Period(end, "Q")]

    if df.empty:
        raise ValueError(f"No observations remain for start={start!r}, end={end!r}")

    return df


def build_observations(
    start: str | None = "1993Q1",
    end: str | None = None,
    *,
    gap_pi_basis: str = "annual",
    include_phillips: bool = True,
    inflation_lag: bool = False,
    inflation_lag_window: int = 1,
    expectations_series: str = "unanchored",
    pi_source: str = "published",
    slack: str = "unemployment",
    ulc_phillips: bool = False,
    verbose: bool = False,
) -> tuple[dict[str, np.ndarray], pd.PeriodIndex, pd.DataFrame, SourceSet]:
    """Build observation arrays for joint estimation.

    `gap_pi_basis` selects the series the gap is defined on. "quarterly" is the
    quarterly rate compounded over four quarters, so it sits on the anchor's scale; see
    `ModelConfig.gap_pi_basis` for why this is a switch and not a settled
    choice. `slack` selects the labour-market series observed as `u`: the
    unemployment rate or the underutilisation rate. `inflation_lag` adds
    `pi_qtr_lag`, for the Phillips curve's persistence term: the mean of the
    last `inflation_lag_window` quarters' rates. `expectations_series` "short"
    adds `pi_exp_phillips`, the short-run series from SHORT_EXPECTATIONS_START
    and the unanchored one before, for the Phillips curve's excess alone;
    `pi_exp` stays unanchored. `pi_source` "index" takes the quarterly rate,
    its lag and the quarterly-basis gap from the published index, unrounded.

    Returns:
        Tuple of:
          - obs: dict of numpy arrays keyed by variable name
          - obs_index: the aligned PeriodIndex
          - chart_obs: DataFrame of the same series, for charting
          - sources: the providers behind those series, for the chart footers

    """
    sources = SourceSet()

    if gap_pi_basis == "quarterly":
        pi_qtr_loader = get_trimmed_mean_qrtly_from_index if pi_source == "index" else get_trimmed_mean_qrtly
        gap_pi = annualize(sources.take(pi_qtr_loader(), "trimmed mean q/q ann.", key="pi_gap"))
    else:
        gap_pi = sources.take(get_trimmed_mean_annual(), "trimmed mean y/y", key="pi_gap")
    if not isinstance(gap_pi, pd.Series):
        raise TypeError("the gap's inflation series must be a Series")

    columns: dict[str, pd.Series] = {
        "log_gdp": sources.take(get_log_gdp(), "log GDP", key="log_gdp"),
        "pi_gap": gap_pi,
        "u": (
            sources.take(get_underutilisation_rate_qrtly(), "underutilisation rate", key="u")
            if slack == "underutilisation"
            else sources.take(get_unemployment_rate_qrtly(), "unemployment rate", key="u")
        ),
    }
    if slack == "both":
        columns["ue"] = sources.take(get_underemployment_rate_qrtly(), "underemployment rate", key="ue")

    if include_phillips:
        columns.update(_phillips_columns(
            sources, pi_source=pi_source, inflation_lag=inflation_lag,
            inflation_lag_window=inflation_lag_window, expectations_series=expectations_series,
        ))
    if ulc_phillips:
        # The ULC curve's regressors, built on the full histories so the first
        # sample quarter keeps its lags: last quarter's price inflation (the
        # plain lag, whatever the price curve's window) and Cusbert's speed
        # limit, last quarter's change in the slack rate over this quarter's rate.
        columns["dulc"] = sources.take(get_ulc_growth_qrtly(), "unit labour cost growth q/q", key="dulc")
        columns["pi_qtr_prev"] = columns["pi_qtr"].shift(1)
        columns["du_speed"] = columns["u"].diff().shift(1) / columns["u"]

    if verbose:
        print("Input series coverage:")
        for key, series in columns.items():
            clean = series.dropna()
            print(
                f"  {sources.label(key):<{_NAME_WIDTH}} {clean.index.min()} -> "
                f"{clean.index.max()}  n={len(clean)}",
            )

    df = _align(columns, start, end)

    if verbose:
        print(f"\nAligned sample: {df.index.min()} to {df.index.max()}  ({len(df)} quarters)")

    obs = {name: df[name].to_numpy(dtype=float) for name in df.columns}
    index = df.index
    if not isinstance(index, pd.PeriodIndex):
        raise TypeError("aligned observations must carry a PeriodIndex")

    return obs, index, df, sources
