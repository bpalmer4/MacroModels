"""The quarterly panel: complete quarters only, NaN where a release is still to come."""

import numpy as np
import pandas as pd

from src.data.abs_loader import ReqsTuple, load_series
from src.data.cash_rate import get_cash_rate_monthly
from src.data.gdp import get_gdp_growth
from src.data.inflation import get_trimmed_mean_qrtly_from_index
from src.data.series_specs import UNEMPLOYMENT_RATE
from src.data.twi import get_twi_monthly
from src.models.rate_outlook import CASH, GDP, N_LAGS, START, TM, TWI, UR, VARIABLES, WPI

MONTHS_PER_QUARTER = 3

# Seasonally adjusted WPI: the original series jumps every September quarter
# when the annual wage review lands.
WPI_SA = ReqsTuple(
    cat="6345.0",
    table="634501",
    did=(
        "Quarterly Index ;  Total hourly rates of pay excluding bonuses ;  "
        "Australia ;  Private and Public ;  All industries ;"
    ),
    stype="S",
    unit="Index Numbers",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)


def _quarterly(monthly: pd.Series, how: str) -> pd.Series:
    """Collapse a monthly series to the quarters whose three months are all in."""
    s = monthly.dropna()
    idx = s.index
    if not isinstance(idx, pd.PeriodIndex):
        msg = "monthly series must have a PeriodIndex"
        raise TypeError(msg)
    grouped = s.groupby(idx.asfreq("Q-DEC"))
    out = grouped.mean() if how == "mean" else grouped.last()
    return out[grouped.count() == MONTHS_PER_QUARTER]


def _as_quarterly(s: pd.Series) -> pd.Series:
    """Coerce to a Q-DEC PeriodIndex and drop the empty tail."""
    s = s.dropna()
    idx = s.index
    if not isinstance(idx, pd.PeriodIndex):
        msg = "series must have a PeriodIndex"
        raise TypeError(msg)
    s.index = idx.asfreq("Q-DEC")
    return s


def build_panel() -> pd.DataFrame:
    """Return the panel from START to the last complete quarter.

    The last rows are ragged: a variable whose release for the quarter is not
    yet out is NaN there.
    """
    twi = _quarterly(get_twi_monthly().data, "mean")
    p = pd.DataFrame(
        {
            GDP: _as_quarterly(get_gdp_growth(1).data),
            UR: _quarterly(load_series(UNEMPLOYMENT_RATE).data, "mean"),
            TM: _as_quarterly(get_trimmed_mean_qrtly_from_index().data),
            WPI: _as_quarterly(100 * load_series(WPI_SA).data.astype(float).apply(np.log).diff()),
            CASH: _quarterly(get_cash_rate_monthly().data, "last"),
            TWI: 100 * twi.astype(float).apply(np.log).diff(),
        }
    ).sort_index()
    p = p[VARIABLES]
    # The last complete quarter is the one before today's: the cash rate
    # series carries the current rate into months not yet finished.
    last = pd.Period(pd.Timestamp.today(), "Q-DEC") - 1
    return p.loc[START - N_LAGS : last]
