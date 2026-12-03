"""What a nominal spending target would have prescribed, shaded behind the cash rate.

The target is nominal growth of mean g* + PI_TARGET, drawn on two horizons:
year-ended, and quarterly annualised, which turns sooner and is about twice
as noisy. Both share one shading scale, so a shade means the same gap on
each, and its cap keeps outliers from dominating. Bygones are bygones: a
shortfall last year does not raise this year's target. A level
target, which would make shortfalls up, is not drawn: its gap is dominated by
a price path whose base date decides the answer.

Two spending measures. Nominal GDP is the textbook target, but its deflator
carries the terms of trade, export prices the RBA cannot move. Nominal
domestic final demand leaves them out.

Red quarters sit above target, where the target prescribes tighter policy;
blue below, looser. A direction, not a rate: the shading says which way the
target leans and how hard, not where the cash rate should be.

The COVID quarters are hatched. Growth over n quarters is distorted whenever
the quarter or the one n before falls in the lockdowns, so the hatch runs
from the first lockdown quarter to n after the last.
"""

import mgplot as mg
import pandas as pd
from matplotlib.axes import Axes

from src.data.abs_loader import load_series
from src.data.cash_rate import get_cash_rate_monthly
from src.data.gdp import get_gdp
from src.data.rba_loader import PI_TARGET
from src.data.series_specs import DFD_CURRENT_PRICE
from src.models.gstar_summary.sources import SOURCES

# Inflation targeting begins: where the cash rate is drawn from.
TARGET_START = pd.Period("1993Q1", freq="Q")

# The lockdown quarters, as ystar excludes them. Growth over n quarters is
# distorted from the first to n after the last.
LOCKDOWN_START = pd.Period("2020Q2", freq="Q")
LOCKDOWN_END = pd.Period("2021Q3", freq="Q")
COVID_HATCH = "///"
COVID_COLOR = "dimgrey"

# Backplane shading, in percentage points from target. Within NEUTRAL_PP is
# left clear; each further STEP_PP is one shade darker, up to MAX_SHADES.
NEUTRAL_PP = 0.5
STEP_PP = 1.0
MAX_SHADES = 5
ALPHA_PER_SHADE = 0.07
KEY_SHADE = 3  # the shade the legend key is drawn in

ABOVE = "tab:red"
BELOW = "tab:blue"
QUARTERS_PER_YEAR = 4
PERCENT = 100

# Growth horizons charted, in quarters: how each is named, and its filename
# tag (the year-ended charts keep the untagged name).
HORIZONS: dict[int, tuple[str, str]] = {
    QUARTERS_PER_YEAR: ("year-ended", ""),
    1: ("quarterly annualised", "q-annualised"),
}
RFOOTER = "ABS 5206.0. RBA"

GDP = "nominal GDP"
DFD = "nominal domestic final demand"


def _quarterly(series: pd.Series) -> pd.Series:
    """Return `series` as floats on a quarterly PeriodIndex."""
    series = series.astype(float)
    if isinstance(series.index, pd.DatetimeIndex):
        series.index = series.index.to_period("Q")
    elif isinstance(series.index, pd.PeriodIndex):
        series.index = series.index.asfreq("Q")
    else:
        raise TypeError(f"expected a date or period index, got {type(series.index).__name__}")
    return series


def nominal_growth(nominal: pd.Series, periods: int) -> pd.Series:
    """Return nominal growth over `periods` quarters, annualised, in per cent."""
    return ((nominal / nominal.shift(periods)) ** (QUARTERS_PER_YEAR / periods) - 1) * PERCENT


def _shades(gap: float) -> int:
    """Return how many shades dark a quarter is: 0 within NEUTRAL_PP, capped at MAX_SHADES."""
    if abs(gap) < NEUTRAL_PP:
        return 0
    return min(MAX_SHADES, int((abs(gap) - NEUTRAL_PP) // STEP_PP) + 1)


def _months(quarter: pd.Period) -> tuple[int, int]:
    """Return a quarter's span on a monthly axis: its first month's ordinal, and the next quarter's."""
    return quarter.asfreq("M", how="start").ordinal, quarter.asfreq("M", how="end").ordinal + 1


def _shade(ax: Axes, gap: pd.Series, periods: int) -> None:
    """Shade each quarter by its gap: red above target, blue below, darker each STEP_PP.

    Hatch the COVID quarters, which for growth over `periods` quarters run to
    `periods` after the last lockdown quarter.

    Zero-width key spans lead, so the legend carries both colours. A quarter
    spans its three months at monthly period ordinals, the x-coordinates
    mgplot uses for a monthly period axis.
    """
    first = _months(gap.index[0])[0]
    key_alpha = KEY_SHADE * ALPHA_PER_SHADE
    ax.axvspan(first, first, color=ABOVE, alpha=key_alpha, lw=0, label="Above target: tighter")
    ax.axvspan(first, first, color=BELOW, alpha=key_alpha, lw=0, label="Below target: looser")
    for period, value in gap.items():
        if not isinstance(period, pd.Period):
            raise TypeError(f"gap index {period!r} is not a Period")
        shades = _shades(value)
        if not shades:
            continue
        start, end = _months(period)
        ax.axvspan(
            start, end,
            color=ABOVE if value > 0 else BELOW,
            alpha=shades * ALPHA_PER_SHADE,
            lw=0,
            zorder=0,
        )
    covid_end = LOCKDOWN_END + periods
    ax.axvspan(
        _months(LOCKDOWN_START)[0], _months(covid_end)[1],
        fill=False, hatch=COVID_HATCH, edgecolor=COVID_COLOR, lw=0, zorder=0,
        label=f"COVID: growth distorted ({LOCKDOWN_START}-{covid_end})",
    )


def _chart(cash: pd.Series, gap: pd.Series, periods: int, *, title: str, lheader: str) -> None:
    """Draw the monthly cash rate from TARGET_START as steps, over the shaded gap."""
    cash = cash[cash.index >= TARGET_START.asfreq("M", how="start")].rename("Cash rate")
    ax = mg.line_plot(cash, color="black", width=1.5, drawstyle="steps-post", annotate=True, rounding=2)
    _shade(ax, gap, periods)
    data_end = {
        "x": _months(gap.index[-1])[1],
        "color": "grey",
        "linestyle": ":",
        "linewidth": 1.5,
        "label": f"Data end ({gap.index[-1]})",
    }
    mg.finalise_plot(
        ax,
        title=title,
        ylabel="Per cent",
        lheader=lheader,
        lfooter=f"Australia. Clear within ±{NEUTRAL_PP:g}pp, a shade darker each {STEP_PP:g}pp. ",
        rfooter=RFOOTER,
        axvline=data_end,
        legend={"loc": "best", "fontsize": "xx-small"},
        tag=HORIZONS[periods][1],
        show=False,
    )


def _growth_chart(growth: pd.Series, target: pd.Series, periods: int, *, name: str, models: str) -> None:
    """Draw nominal growth against its target, g* + PI_TARGET, from TARGET_START.

    Drawn at full scale, so on the quarterly annualised horizon the COVID
    quarters set the axis.
    """
    data = pd.concat([growth, target], axis=1).dropna()
    data = data[data.index >= TARGET_START]
    mg.line_plot_finalise(
        data,
        title=f"{name.capitalize()} growth against target",
        ylabel="Per cent",
        color=["darkblue", "darkorange"],
        style=["-", "--"],
        width=[1.5, 2.0],
        annotate=True,
        rounding=1,
        y0=True,
        lheader=f"Target: g* + {PI_TARGET:g}%, g* the {models}",
        lfooter=f"Australia. Current prices, seasonally adjusted. Data to {data.index.max()}. ",
        rfooter=RFOOTER,
        legend={"loc": "best", "fontsize": "x-small"},
        tag=HORIZONS[periods][1],
        show=False,
    )


def plot_ngdp_targeting(gstar: pd.DataFrame) -> None:
    """Draw the cash rate over the nominal growth gap: nominal GDP and DFD, on each of HORIZONS.

    Args:
        gstar: potential growth by source, year-ended per cent. Every source
            is averaged to set the target, and every one must be present,
            since a mean that silently lost a member is a different target.

    """
    labels = [source.label for source in SOURCES]
    missing = [label for label in labels if label not in gstar.columns]
    if missing:
        raise KeyError(f"target sources not loaded: {missing}")
    gstar_mean = gstar[labels].dropna(how="any").mean(axis=1)

    nominal = {
        GDP: _quarterly(get_gdp(gdp_type="CP", seasonal="SA").data),
        DFD: _quarterly(load_series(DFD_CURRENT_PRICE).data),
    }
    cash = get_cash_rate_monthly().data
    if not isinstance(cash.index, pd.PeriodIndex):
        raise TypeError("the monthly cash rate should carry a PeriodIndex")

    models = f"mean of {len(labels)} sources"
    target = (gstar_mean + PI_TARGET).rename(f"Target: g* + {PI_TARGET:g}%")
    print(f"\nNominal growth against target (g*: {models}):")
    for name, series in nominal.items():
        for periods, (horizon, _) in HORIZONS.items():
            growth = nominal_growth(series, periods)
            gap = (growth - target).dropna()
            _growth_chart(growth.rename(f"{name.capitalize()} growth, {horizon}"), target, periods, name=name,
                          models=models)
            _chart(
                cash, gap, periods,
                title=f"Cash rate and {name} growth against target",
                lheader=f"Growth {horizon}. Target: g* + {PI_TARGET:g}%, g* the {models}",
            )
            print(f"  {name:<32} {horizon:<21} {gap.iloc[-1]:+6.2f}pp   ({gap.index[-1]})")
