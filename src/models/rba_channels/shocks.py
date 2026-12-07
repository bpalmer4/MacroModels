"""Romer-Romer monetary policy shocks for Australia, after Beckers (RDP 2020-01).

One observation a quarter: the board meeting at which the RBA had just
published new forecasts in the Statement on Monetary Policy. The shock is
built in two stages.

1. Rule: the cash rate change at that meeting on the cash rate before it, the
   RBA's forecasts (or, without them, realised data) and credit spreads. The
   residual is the change the rule did not explain.
2. Anticipation: that residual on the change the yield curve expected at the
   end of the month before the meeting. The residual is the shock: the part
   of the decision neither the rule nor the market predicted.

Financial variables are end-of-month values from the month before the meeting,
because the board meets at the start of the month.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.linear_model import RegressionResultsWrapper

from src.models.rba_channels import BECKERS_DATA, BECKERS_END, BECKERS_SHOCKS, BECKERS_SHOCKS_UNANT, BECKERS_START
from src.models.rba_channels.market import build_market_inputs

# Beckers' policy rule: SMP forecasts of year-ended underlying inflation and
# GDP growth two quarters ahead, the current-quarter unemployment forecast, and
# the revisions to the first two since the previous SMP.
FORECASTS = ["fccpiiq2", "fcgdpq2", "fcurq0", "fcrcpiiq2", "fcrgdpq2"]

# Realised stand-ins for FORECASTS, in the same order: what the RBA could see
# instead of what it expected. Levels for the forecasts, changes over the
# previous quarter for the revisions.
REALISED = ["infl_ye", "gdp_ye", "ur", "d_infl_ye", "d_gdp_ye"]

# Credit spreads in Beckers' preferred rule (BT-CS): bank bills over OIS, large
# business lending over bank bills, US BAA over 10-year Treasuries.
SPREADS = ["sprd_ir_bab_ois3", "sprd_ir_lbiz_bab3", "sprd_ir_us_cbb_gb10"]

# The cash rate change the yield curve expected over the next three months.
EXPECTED = "sprd_yc_ois3"

LAGGED_CASH_RATE = "l1_cr"

MONTHS_PER_QUARTER = 3
MONTHS_PER_YEAR = 12


def _read_beckers(path: Path, sheet: str | int = 0) -> pd.DataFrame:
    """One of Beckers' spreadsheets, indexed by month."""
    d = pd.read_excel(path, sheet_name=sheet).set_index("Date").sort_index()
    idx = d.index
    if not isinstance(idx, pd.DatetimeIndex):
        msg = f"{path.name} dates did not parse"
        raise TypeError(msg)
    d.index = idx.to_period("M")
    return d


def load_beckers_monthly() -> pd.DataFrame:
    """Beckers' monthly dataset, timed for the meeting (see `_time_for_meeting`)."""
    return _time_for_meeting(_read_beckers(BECKERS_DATA, "Data"))


def load_public_monthly() -> pd.DataFrame:
    """Beckers' dataset with every market input replaced by its public rebuild.

    The forecasts and forecast-meeting months stay Beckers'.
    """
    d = _read_beckers(BECKERS_DATA, "Data")
    market = build_market_inputs()
    for col in market.columns:
        d[col] = market[col].reindex(d.index)
    return _time_for_meeting(d)


def _time_for_meeting(d: pd.DataFrame) -> pd.DataFrame:
    """Time the inputs for a meeting at the start of the month, and add the realised stand-ins.

    Financial variables are shifted to the end of the previous month, and the
    cash rate is shifted to its value before the meeting.
    """
    d = d.copy()
    for col in [EXPECTED, *SPREADS]:
        d[col] = d[col].shift(1)
    d[LAGGED_CASH_RATE] = d["cr"].shift(1)

    d["infl_ye"] = 100 * np.log(d["cpii"] / d["cpii"].shift(MONTHS_PER_YEAR))
    d["gdp_ye"] = 100 * np.log(d["gdp"] / d["gdp"].shift(MONTHS_PER_YEAR))
    d["d_infl_ye"] = d["infl_ye"] - d["infl_ye"].shift(MONTHS_PER_QUARTER)
    d["d_gdp_ye"] = d["gdp_ye"] - d["gdp_ye"].shift(MONTHS_PER_QUARTER)
    return d


def forecast_meetings(d: pd.DataFrame) -> pd.DataFrame:
    """Return the one meeting a quarter that followed an SMP, within Beckers' sample."""
    idx = d.index
    if not isinstance(idx, pd.PeriodIndex):
        msg = "frame must have a PeriodIndex"
        raise TypeError(msg)
    keep = (d["fc_mth"] == 1) & (idx >= BECKERS_START) & (idx <= BECKERS_END)
    return d.loc[keep]


def _residuals(y: pd.Series, x: pd.DataFrame) -> pd.Series:
    """OLS residuals of y on x and a constant, over rows with no NaN."""
    x = sm.add_constant(x)
    ok = y.notna() & x.notna().all(axis=1)
    fitted = sm.OLS(y[ok], x[ok]).fit()
    if not isinstance(fitted, RegressionResultsWrapper):
        msg = "unexpected statsmodels result type"
        raise TypeError(msg)
    resid = fitted.resid
    if not isinstance(resid, pd.Series):
        msg = "residuals must be a Series"
        raise TypeError(msg)
    return resid


def rule_shock(q: pd.DataFrame, info: list[str]) -> pd.Series:
    """Stage 1: the cash rate change the rule on `info` did not explain."""
    return _residuals(q["cr_chg"], q[[LAGGED_CASH_RATE, *info]])


def unanticipated(q: pd.DataFrame, shock: pd.Series) -> pd.Series:
    """Stage 2: the part of a rule shock the yield curve did not expect."""
    return _residuals(shock, q.loc[shock.index, [EXPECTED]])


def beckers_published() -> pd.DataFrame:
    """Beckers' published shocks, indexed by meeting month."""
    return _read_beckers(BECKERS_SHOCKS).join(_read_beckers(BECKERS_SHOCKS_UNANT))


def shock_variants(q: pd.DataFrame) -> pd.DataFrame:
    """Every rule built here, stage 1 and stage 2, side by side."""
    rules = {
        "BT": FORECASTS,
        "BT-CS": [*FORECASTS, *SPREADS],
        "realised": REALISED,
        "realised-CS": [*REALISED, *SPREADS],
        "spreads only": SPREADS,
    }
    out = {"cash rate change": q["cr_chg"]}
    for name, info in rules.items():
        stage1 = rule_shock(q, info)
        out[name] = stage1
        out[f"{name} (unanticipated)"] = unanticipated(q, stage1)
    return pd.DataFrame(out)
