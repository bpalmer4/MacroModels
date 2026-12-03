"""Charts for the potential-growth summary."""

from pathlib import Path

import mgplot as mg
import pandas as pd
from matplotlib.axes import Axes

from src.data.gdp import get_gdp
from src.models.gstar_summary.ngdp import plot_ngdp_targeting
from src.paths import CHARTS

CHART_DIR = CHARTS / "gstar-summary"

# A range needs at least two models on the same quarters.
MIN_MODELS_FOR_RANGE = 2


def plot_summary(
    frame: pd.DataFrame,
    notes: dict[str, str],
    start: str | None = "1993Q1",
) -> None:
    """Plot every model's potential growth on one axis."""
    data = frame.loc[frame.index >= pd.Period(start, freq="Q")] if start else frame
    index = data.index
    if not isinstance(index, pd.PeriodIndex):
        index = pd.PeriodIndex(index, freq="Q")

    # Actual GDP growth is deliberately NOT drawn here. Its COVID swing runs
    # -6 to +10 and squeezes lines that differ by a tenth of a point into an
    # unreadable band, which defeats the one job this chart has. `ystar` pairs
    # actual against potential on its own charts, at a sensible scale.
    ax = mg.line_plot(
        data,
        width=2.0,
        annotate=True,
        rounding=2,
    )
    # No "latest" header: each line's end is annotated with its value already.
    mg.finalise_plot(
        ax,
        title="Australian potential output growth: every model that estimates one",
        ylabel="Year-ended per cent",
        y0=True,
        legend={"loc": "best", "fontsize": "x-small"},
        lheader="All share a slowly drifting potential: agreement is not independence",
        rfooter="Built using: ABS",
        lfooter=f"Australia. Data to {data.dropna(how='all').index.max()}. ",
        show=False,
    )
    print("\nWhat each line is built from:")
    for label, note in notes.items():
        print(f"  {label:<36} {note}")


def _draw_range(usable: pd.DataFrame) -> Axes:
    """Draw the range across models as a band, with the mean across them."""
    band = pd.DataFrame({"lower": usable.min(axis=1), "upper": usable.max(axis=1)})
    ax = mg.fill_between_plot(band, color="darkblue", alpha=0.18, label="Range across models")
    # The band's edges as thin lines, so their latest values are annotated. The
    # leading underscore keeps them out of the legend.
    mg.line_plot(
        band.rename(columns={"upper": "_top", "lower": "_bottom"})[["_top", "_bottom"]],
        ax=ax, color=["darkblue", "darkblue"], width=[0.25, 0.25], annotate=True, rounding=2,
    )
    return _draw_mean(usable, ax=ax)


def _draw_mean(usable: pd.DataFrame, ax: Axes | None = None) -> Axes:
    """Draw the mean across models."""
    # A mean across structural assumptions is a value no model produces. It
    # describes where the models sit; it is not an estimate. Same caveat as
    # `rstar_summary`, and the same reason `rstar_hlw`'s notes object to its
    # own blended median.
    return mg.line_plot(
        usable.mean(axis=1).rename("Mean across models"),
        ax=ax, color=["darkblue"], width=2.5, annotate=True, rounding=2,
    )


def plot_against_gdp(frame: pd.DataFrame, start: str | None = "1993Q1") -> None:
    """Plot the mean of potential growth against actual real GDP growth.

    Actual growth on two horizons: year-ended, the same horizon as the
    potential lines, and six-month annualised, which turns sooner and is
    noisier. Both are percentage changes in chain volume, seasonally adjusted
    GDP. Drawn at full scale, so the COVID quarters set the axis.
    """
    data = frame.loc[frame.index >= pd.Period(start, freq="Q")] if start else frame
    usable = data.dropna(how="any")
    if usable.empty or len(usable.columns) < MIN_MODELS_FOR_RANGE:
        print("  note: fewer than two models overlap; skipping the GDP chart")
        return

    gdp = get_gdp(gdp_type="CVM", seasonal="SA").data.astype(float)
    if isinstance(gdp.index, pd.DatetimeIndex):
        gdp.index = gdp.index.to_period("Q")
    actual = pd.DataFrame({
        "Actual GDP growth, year-ended": (gdp / gdp.shift(4) - 1) * 100,
        "Actual GDP growth, six-month annualised": ((gdp / gdp.shift(2)) ** 2 - 1) * 100,
    }).reindex(usable.index)

    # Actual growth is the reference, drawn thin over the models' mean.
    ax = _draw_mean(usable)
    mg.line_plot(
        actual,
        ax=ax,
        color=["darkgrey", "brown"],
        style=["--", ":"],
        width=[1.0, 1.0],
        annotate=True,
        rounding=2,
    )
    mg.finalise_plot(
        ax,
        title="Actual GDP growth against potential growth",
        ylabel="Per cent",
        y0=True,
        legend={"loc": "best", "fontsize": "x-small"},
        lheader=f"Potential: mean across {len(usable.columns)} sources",
        rfooter="Built using: ABS 5206.0",
        lfooter=f"Australia. Real GDP, chain volume, seasonally adjusted. Data to {usable.index.max()}. ",
        show=False,
    )


def plot_spread(frame: pd.DataFrame, start: str | None = "1993Q1") -> None:
    """Plot the range across models, which is the disagreement itself.

    Worth reading against `rstar_summary`'s equivalent chart. There the band is
    about a percentage point wide and no model identifies a level. Here it is a
    fifth of that, which is the substantive difference between what this repo
    knows about potential growth and what it knows about the neutral rate.
    """
    data = frame.loc[frame.index >= pd.Period(start, freq="Q")] if start else frame
    usable = data.dropna(how="any")
    if usable.empty or len(usable.columns) < MIN_MODELS_FOR_RANGE:
        print("  note: fewer than two models overlap; skipping the spread chart")
        return

    ax = _draw_range(usable)
    width = usable.max(axis=1) - usable.min(axis=1)
    mg.finalise_plot(
        ax,
        title="How much the models disagree about potential growth",
        ylabel="Year-ended per cent",
        y0=True,
        legend={"loc": "best", "fontsize": "small"},
        lheader=f"Across {len(usable.columns)} sources, on their common quarters",
        rheader=f"Widest {width.max():.2f}pp in {width.idxmax()}; "
                f"latest {width.iloc[-1]:.2f}pp",
        rfooter="Built using: ABS",
        lfooter=f"Australia. The mean describes where the models sit, not an estimate. Data to {usable.index.max()}. ",
        show=False,
    )


def run_analyse(
    frame: pd.DataFrame,
    notes: dict[str, str],
    start: str | None = "1993Q1",
    chart_dir: Path | str | None = None,
) -> None:
    """Write every chart and print the latest readings."""
    directory = Path(chart_dir) if chart_dir else CHART_DIR
    directory.mkdir(parents=True, exist_ok=True)
    mg.set_chart_dir(str(directory))
    mg.clear_chart_dir()

    plot_summary(frame, notes, start=start)
    plot_spread(frame, start=start)
    plot_against_gdp(frame, start=start)
    plot_ngdp_targeting(frame)

    print("\nLatest potential growth:")
    for label, series in frame.items():
        clean = series.dropna()
        if not clean.empty:
            print(f"  {label!s:<36} {clean.iloc[-1]:5.2f}   ({clean.index[-1]})")
    print(f"\nCharts written to: {directory}")
