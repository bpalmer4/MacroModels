"""The summary chart: every r* this repo produces, on one nominal scale.

The point is the DISAGREEMENT. Each model anchors r* to a different thing and
each returns roughly what its anchor implies, so the spread between these lines
is not sampling error, it is four different structural assumptions. Nothing
here picks a winner.

The nominal cash rate is drawn behind them because it is the comparison anyone
reading an r* chart is actually making, and because a line that tracks it is
reporting policy back rather than measuring neutral.
"""

from collections.abc import Iterable
from pathlib import Path

import mgplot as mg
import pandas as pd

from src.data.aofm_loader import get_aofm_5y5y_forward
from src.data.cash_rate import get_cash_rate_monthly, get_cash_rate_qrtly
from src.data.gdp import get_gdp_per_capita
from src.data.inflation import get_trimmed_mean_annual
from src.models.common.charts import model_data_end, quarter_end_month
from src.models.common.inflation_scale import scale_label, to_nominal, to_real
from src.models.rstar_summary.sources import DEFAULT_SCALE, NO_FORWARD_SOURCE, SOURCES
from src.models.ystar_ustar.results import load_results
from src.paths import CHARTS

CHART_DIR = CHARTS / "rstar-summary"

# A range needs at least two models on the same quarters.
MIN_MODELS_FOR_RANGE = 2

# A quarter counts as complete if it has at least this share of the median
# number of trading days. The AOFM series runs to the current month, so the
# last quarter is otherwise an average over a partial window.
_COMPLETE_QUARTER = 0.8

# Quarters in the rolling window behind trend per-capita growth. Ten years, so
# the window spans a cycle and neither the mining boom nor the pandemic can own
# it: at 40 quarters the trend moves between 0.63 and 2.84 over its life, where
# a 20-quarter window runs 0.11 to 3.18 and reads as a cycle rather than a
# trend. Long enough that the last observation is not news, which is the point
# of a reference line.
_TREND_WINDOW = 40

# One label, because the line appears on two charts and a reader moving between
# them must be able to see it is the same series.
TREND_G_LABEL = f"{_TREND_WINDOW}Q trend GDP per capita growth + inflation expectations"

# Named so the proxy chart can subtract one proxy from the other by name. It
# used to difference `iloc[:, 0] - iloc[:, 1]`, which was the forward less the
# cash rate and silently became the wrong pair the moment a column was added.
FORWARD_LABEL = "AOFM 5y5y risk-neutral forward"

# Every line a chart may carry, opt-in ones included, so footers and titles can
# look up what a plotted label is.
_BY_LABEL = {source.label: source for source in (*SOURCES, NO_FORWARD_SOURCE)}


# This is not a model and collects almost nothing of its own: the r* paths come
# from the models, and the only series loaded here are the cash rate, inflation
# and one model's supply term. Crediting ABS, NY Fed, Bloomberg and the rest
# would claim data these charts never touched, and each model's own footer
# already names its providers. So the footer names the MODELS plus what the
# summary reads itself.
def _footer(labels: Iterable[str], *, inflation: bool = False, supply: bool = False) -> str:
    """Return the "built from" line for one chart.

    PER CHART, not one constant for all four. The charts do not share inputs:
    only the stance-against-inflation chart loads inflation, and only that chart
    nets out a supply contribution, which it takes from a THIRD model that never
    appears in `SOURCES` because `_demand_gap` imports it inside the function.
    A single shared footer silently omitted `ystar_ustar` while its output was a
    plotted line on that chart.

    Args:
        labels: the lines plotted; each one's saved run is credited
        inflation: the chart reads trimmed-mean inflation (ABS 6401.0)
        supply: the chart nets out `ystar_ustar`'s Phillips supply term, which
            brings that model's imposed `sigma_okun` and gap definition with it

    """
    models = [*(_BY_LABEL[label].prefix for label in labels if label in _BY_LABEL), "expectations"]
    if supply:
        models.append("ystar_ustar")
    data = ["RBA F1"]
    if inflation:
        data.append("ABS 6401.0")
    return f"Models: {', '.join(models)}; {'; '.join(data)}"


def _forward_monthly() -> pd.Series:
    """Return the AOFM 5y5y risk-neutral forward as monthly means, complete months only.

    The same daily BC series the models read, averaged to months for the
    charts that show it beside the monthly cash rate. The month in progress is
    dropped on the same rule as the part-quarter: fewer than
    `_COMPLETE_QUARTER` of the median month's trading days.
    """
    daily = get_aofm_5y5y_forward("bc").data.astype(float).dropna()
    grouped = daily.groupby(pd.PeriodIndex(daily.index, freq="M"))
    counts, means = grouped.count(), grouped.mean()
    if len(counts) and counts.iloc[-1] < _COMPLETE_QUARTER * counts.median():
        means = means.iloc[:-1]
    return means


def _months(start: pd.Period, end: pd.Period | None = None) -> pd.PeriodIndex:
    """Monthly index from `start` to `end`, or to the last complete month."""
    last = pd.Period(pd.Timestamp.today(), freq="M") - 1
    stop = min(end, last) if end is not None else last
    return pd.period_range(start.asfreq("M", how="start"), stop, freq="M")


def _held(quarterly: pd.Series, months: pd.PeriodIndex) -> pd.Series:
    """Hold each quarterly value across its three months, to deflate a monthly series."""
    return pd.Series(quarterly.reindex(months.asfreq("Q")).to_numpy(), index=months)


def _cash_rate_monthly(months: pd.PeriodIndex) -> pd.Series:
    """Return the nominal cash rate, monthly, on `months`."""
    cash = get_cash_rate_monthly().data.astype(float)
    if not isinstance(cash.index, pd.PeriodIndex):
        cash.index = pd.PeriodIndex(cash.index, freq="M")
    return cash.reindex(months)


def _trend_growth_nominal(index: pd.PeriodIndex) -> pd.Series:
    """Return trend real per-capita GDP growth plus the target, on `index`.

    THE OTHER REFERENCE POINT FOR r*. The market's 5y5y forward is one; the
    growth rate of the economy is the other, and it comes from the Euler
    condition rather than from any asset price, so it is the one piece of
    evidence on these charts that no model here and no bond market produced.

    PER CAPITA, NOT AGGREGATE, and the distinction decides the answer rather
    than decorating it. The consumption-Euler link that makes r* track g is
    about growth per head; the version people quote in passing is aggregate.
    Australia's population growth sits between them and is worth about 1.2pp,
    which is larger than the entire spread across the r* models on these
    charts. Aggregate trend growth runs near 1.9, so aggregate-plus-target
    would put this line around 4.4, above every model; per capita puts it at
    3.24, among them. Switching the series would not shift the line, it would
    change what the chart says.

    NOMINAL ON INFLATION EXPECTATIONS, the same `to_nominal` every model line
    here goes through, so the proxy and the models are on one scale. Against a
    flat 2.5 target this lifts the line by 0.48pp on average over 1993-99 (up
    to 1.0pp, while expectations were still re-anchoring) and by under 0.1pp
    on average since 2000.
    """
    per_capita = get_gdp_per_capita().data.astype(float)
    if isinstance(per_capita.index, pd.DatetimeIndex):
        per_capita.index = per_capita.index.to_period("Q")
    yearly = (per_capita / per_capita.shift(4) - 1) * 100
    return to_nominal(yearly.rolling(_TREND_WINDOW).mean().reindex(index))


def plot_proxies(start: str | None = "1993Q1") -> None:
    """Chart the two proxies for nominal r*, against the cash rate.

    NO MODEL OUTPUT ON THIS CHART. Both proxies are things the world produced
    rather than things this repo estimated: the market's 5y5y forward, a price
    close to the expected average policy rate five to ten years out, and trend
    per-capita growth plus inflation expectations, which is the
    golden-rule statement of where a neutral nominal rate should sit. Neither is r*. They are the two
    standing reference points a neutral rate gets judged against, and they
    disagree with each other as readily as the models do.

    The cash rate is behind them because it is what both are a comparison for.

    The forward is also the observable BOTH r* models read, so this chart
    doubles as a look at how much of each model's answer was in the data
    before any estimation happened. See `_trend_growth_nominal` for why the
    growth line is per capita.

    MONTHLY where the data are: the forward is a monthly average of the daily
    series and the cash rate is drawn as the step it is. The growth proxy is
    quarterly, one point per quarter at its middle month.

    It is not a neutral rate. `get_aofm_5y5y_forward` says why: the forward
    still carries whatever the market believes about the cycle over years five
    to ten, plus whatever premium AOFM's model did not strip.
    """
    forward = _forward_monthly().rename(FORWARD_LABEL)
    months = _months(pd.Period(start, freq="Q") if start else forward.index.min().asfreq("Q"))
    cash = _cash_rate_monthly(months).rename("Cash rate")
    quarters = pd.period_range(months.min().asfreq("Q"), months.max().asfreq("Q"), freq="Q")
    growth = quarter_end_month(_trend_growth_nominal(quarters).to_frame(TREND_G_LABEL))

    spread = (forward.reindex(months) - cash).dropna()
    ax = mg.line_plot(cash, color="darkgrey", style="--", width=1.5, drawstyle="steps-post",
                      annotate=True, rounding=2)
    lines = pd.concat([forward.reindex(months), growth[TREND_G_LABEL].reindex(months)], axis=1)
    mg.line_plot(lines, ax=ax, style=["-", "-."], width=[2.0, 1.8], annotate=True, rounding=2)
    mg.finalise_plot(
        ax,
        title="Macroeconomic proxies for nominal r*",
        ylabel="Per cent, nominal",
        legend={"loc": "best", "fontsize": "small"},
        lheader=(
            f"Forward less cash rate: latest {spread.iloc[-1]:+.2f}, "
            f"mean {spread.mean():+.2f}pp"
        ),
        lfooter=f"Australia. Monthly averages; growth quarterly. Data to {lines.dropna(how='all').index.max()}. ",
        rfooter="AOFM risk-neutral curve (BC); RBA F1; ABS 5206.0; expectations",
        show=False,
    )


def plot_real_cash_rate(
    frame: pd.DataFrame,
    start: str | None = "1993Q1",
    scale: str = DEFAULT_SCALE,
) -> None:
    """Chart the real cash rate on two deflators, against the models' real r*.

    The nominal chart can be read as tightening while the real stance loosens,
    which is what happened across 2025: the cash rate returned to 4.35, the
    same level as 2024Q4, while trimmed mean inflation rose from 2.7 to 3.6,
    so the realised real rate fell from 1.15 to 0.75.

    TWO DEFLATORS BECAUSE THEY ANSWER DIFFERENT QUESTIONS, and over a period
    when inflation moves they part company. Inflation expectations is the
    package's own convention, the one every r* here is converted with, so the
    gap between that line and a model's real r* IS that model's stance.
    Realised trimmed mean is what a borrower actually paid, and is the series
    that erodes when inflation rises. A second chart carries the realised
    deflator alone.

    The models are plotted in real terms by the inverse of the conversion
    `sources.gather` applied, so nothing is deflated twice.
    """
    data = frame.loc[frame.index >= pd.Period(start, freq="Q")] if start else frame
    index = data.index
    if not isinstance(index, pd.PeriodIndex):
        index = pd.PeriodIndex(index, freq="Q")

    # The cash rate is monthly; both deflators are quarterly, so each is held
    # across its quarter's three months. The real cash rates therefore step at
    # every cash rate decision and at every quarter's new deflator.
    months = _months(index.min())
    quarters = pd.period_range(index.min(), months.max().asfreq("Q"), freq="Q")
    cash = _cash_rate_monthly(months)
    expected = _held(to_nominal(pd.Series(0.0, index=quarters), scale=scale), months)
    inflation = get_trimmed_mean_annual().data.astype(float)
    if isinstance(inflation.index, pd.DatetimeIndex):
        inflation.index = inflation.index.to_period("Q")
    realised = _held(inflation, months)

    expected_label = f"Cash rate less {scale_label(scale)}"
    realised_label = "Cash rate less realised trimmed mean"
    references = pd.DataFrame({
        expected_label: cash - expected,
        realised_label: cash - realised,
    })
    colors = {expected_label: "brown", realised_label: "darkgrey"}
    models = quarter_end_month(pd.DataFrame({
        f"{column}, real": to_real(data[column], scale=scale) for column in data.columns
    }))

    # The real cash rates are references, drawn as dashed steps; the model
    # lines take mgplot's own palette. One chart carries both deflators, the
    # other the realised one alone.
    variants = (
        (
            [expected_label, realised_label],
            "The real cash rate, and real r*",
            (
                "A rising nominal rate can be a falling real one: "
                "the two deflators diverge whenever inflation moves"
            ),
        ),
        (
            [realised_label],
            "The realised real cash rate, and real r*",
            "",
        ),
    )
    for columns, title, lheader in variants:
        ax = mg.line_plot(
            references[columns],
            color=[colors[c] for c in columns],
            style="--",
            width=1.0,
            drawstyle="steps-post",
            annotate=True,
            rounding=2,
        )
        mg.line_plot(models.reindex(months), ax=ax, width=2.0, annotate=True, rounding=2)
        mg.finalise_plot(
            ax,
            title=title,
            ylabel="Per cent, real",
            y0=True,
            legend={"loc": "best", "fontsize": "x-small"},
            lheader=lheader,
            axvline=model_data_end(data.dropna(how="all").index.max()),
            lfooter=f"Australia. Real r* is each model's own, deflated back. "
                    f"Data to {data.dropna(how='all').index.max()}. ",
            rfooter=_footer(data.columns, inflation=True),
            show=False,
        )



def _forward_header(labels: list[str]) -> str:
    """Say how many of the charted lines read the AOFM 5y5y forward."""
    reading = {s.label for s in SOURCES if s.reads_forward}
    count = sum(label in reading for label in labels)
    if count == len(labels):
        return f"All {count} lines read the same AOFM 5y5y forward"
    return f"{count} of {len(labels)} lines read the same AOFM 5y5y forward"


def _cash_rate(index: pd.PeriodIndex) -> pd.Series:
    """Return the nominal cash rate on the chart's index."""
    cash = get_cash_rate_qrtly().data.astype(float)
    if isinstance(cash.index, pd.DatetimeIndex):
        cash.index = cash.index.to_period("Q")
    return cash.reindex(index)


def plot_summary(
    frame: pd.DataFrame,
    notes: dict[str, str],
    start: str | None = "1993Q1",
    scale: str = DEFAULT_SCALE,
) -> None:
    """Plot every model's nominal r* together, with the cash rate behind them.

    `scale` names the convention in the header only: the frame arrives already
    nominal, converted by `sources.gather`, so this must be passed the same
    value that built it rather than deciding for itself.
    """
    data = frame.loc[frame.index >= pd.Period(start, freq="Q")] if start else frame
    index = data.index
    if not isinstance(index, pd.PeriodIndex):
        index = pd.PeriodIndex(index, freq="Q")

    # Monthly axis: the cash rate as the step it is, each model's quarterly r*
    # one point per quarter at its middle month.
    months = _months(index.min())
    ax = mg.line_plot(
        _cash_rate_monthly(months).rename("Nominal cash rate"),
        color=["darkgrey"], width=1.5, style="--", drawstyle="steps-post", annotate=False,
    )
    mg.line_plot(
        quarter_end_month(data).reindex(months),
        ax=ax,
        width=2.0,
        annotate=True,
        rounding=2,
    )
    # The lines that identify a level; the title and the footer's count both read it.
    identified = [
        label for label in data.columns if label not in _BY_LABEL or _BY_LABEL[label].identifies_level
    ]
    # NO rheader. It used to list every model's latest value, which ran into the
    # lheader once a fourth model joined, and it was redundant anyway: each line
    # is annotated with its own latest value at the right-hand end.
    mg.finalise_plot(
        ax,
        title=(
            "Australian nominal r*: the models that identify one"
            if len(identified) == len(data.columns)
            else "Australian nominal r*: the models that identify one, and one that does not"
        ),
        ylabel="Per cent, nominal",
        y0=True,
        legend={"loc": "best", "fontsize": "x-small"},
        lheader=f"All converted to nominal: real estimates plus {scale_label(scale)}",
        axvline=model_data_end(data.dropna(how="all").index.max()),
        rfooter=_footer(data.columns),
        # Counts only lines that identify a level: the no-forward line is the
        # bond model with one observable removed, not another assumption.
        lfooter=(
            f"Australia. Spread between lines is {len(identified)} structural "
            f"assumptions, not error. Data to {data.dropna(how='all').index.max()}. "
        ),
        show=False,
    )
    print("\nWhat each line is anchored to:")
    for label, note in notes.items():
        print(f"  {label:<40} {note}")


def plot_spread(frame: pd.DataFrame, start: str | None = "1993Q1") -> None:
    """Plot the range across models, which is the disagreement itself.

    A single number is only as good as the narrowest this gets. Where the band
    is wide the models are saying different things about the same quarter, and
    no amount of within-model precision closes it.
    """
    data = frame.loc[frame.index >= pd.Period(start, freq="Q")] if start else frame
    usable = data.dropna(how="any")
    if usable.empty or len(usable.columns) < MIN_MODELS_FOR_RANGE:
        print("  note: fewer than two models overlap; skipping the spread chart")
        return

    # Monthly axis: each quarter's band, edges and mean at its middle month, so
    # the monthly cash rate can run on past the last model quarter.
    band = pd.DataFrame({"lower": usable.min(axis=1), "upper": usable.max(axis=1)})
    ax = mg.fill_between_plot(quarter_end_month(band), color="darkblue", alpha=0.18, label="Range across models")
    # The band's edges as thin lines, so their latest values are annotated. The
    # leading underscore keeps them out of the legend.
    mg.line_plot(
        quarter_end_month(band.rename(columns={"upper": "_top", "lower": "_bottom"})[["_top", "_bottom"]]),
        ax=ax, color=["darkblue", "darkblue"], width=[0.25, 0.25], annotate=True, rounding=2,
    )
    # MEAN, not median. With an odd number of series the median is whichever
    # model happens to sit in the middle that quarter, so it switches identity
    # wherever the lines cross and picks up kinks that say nothing about r*. The
    # mean uses every model and moves smoothly.
    #
    # With so few models this line carries little the band does not already
    # show. It is kept because the chart's whole subject is the spread, and a
    # centre makes the spread readable. Do not read it as a consensus: every
    # model on the chart reads the AOFM 5y5y forward, so it averages lines that
    # share their level anchor.
    #
    # Neither is an estimate. An average across structural assumptions is a
    # value no model produces, which is the objection `rstar_hlw`'s notes make
    # to its own blended median. It describes where the models sit.
    mg.line_plot(
        quarter_end_month(usable.mean(axis=1).rename("Mean across models")),
        ax=ax, color=["darkblue"], width=2.5, annotate=True, rounding=2,
    )
    # The cash rate behind, as on the levels chart. Without it the band is a
    # picture of disagreement with nothing to judge it against: whether a
    # 1.07pp spread matters depends on where policy actually sat relative to it.
    index = usable.index
    if not isinstance(index, pd.PeriodIndex):
        index = pd.PeriodIndex(index, freq="Q")
    mg.line_plot(
        _cash_rate_monthly(_months(index.min())).rename("Nominal cash rate"),
        ax=ax, color=["darkgrey"], width=1.0, style="--", drawstyle="steps-post", annotate=False,
    )
    widest = (band["upper"] - band["lower"])
    mg.finalise_plot(
        ax,
        title="How much the models disagree about nominal r*",
        ylabel="Per cent, nominal",
        y0=True,
        legend={"loc": "best", "fontsize": "small"},
        # The shared observable is the thing a reader most needs to know: every
        # model here reads the AOFM 5y5y forward, so part of any agreement is
        # one series counted more than once. Said here rather than in a footer
        # because the footers are already full.
        lheader=_forward_header(list(usable.columns)),
        axvline=model_data_end(index.max()),
        rheader=f"Widest {widest.max():.2f}pp in {widest.idxmax()}; "
                f"latest {widest.iloc[-1]:.2f}pp",
        rfooter=_footer(data.columns),
        lfooter=f"Australia. The mean is a description of where the models sit, not an estimate. "
                f"Data to {usable.index.max()}. ",
        show=False,
    )


def run_analyse(
    frame: pd.DataFrame,
    notes: dict[str, str],
    chart_dir: Path | str | None = None,
    start: str | None = "1993Q1",
    scale: str = DEFAULT_SCALE,
) -> None:
    """Produce the summary charts."""
    directory = Path(chart_dir) if chart_dir else CHART_DIR
    mg.set_chart_dir(str(directory))
    mg.clear_chart_dir()

    plot_summary(frame, notes, start=start, scale=scale)
    plot_spread(frame, start=start)
    plot_stance(frame, start=start)
    plot_stance_against_inflation(frame, start=start)
    plot_proxies(start=start)
    plot_real_cash_rate(frame, start=start, scale=scale)
    print(f"\nCharts saved to: {directory}")


def _demand_gap(index: pd.PeriodIndex, target: float = 2.5) -> pd.Series:
    """Return the inflation gap with the supply contribution netted out.

    `inflation - target - supply`, where supply is the joint model's Phillips
    decomposition on a four-quarter basis, the same series and annualisation
    `rstar_bonds` uses for its Taylor rule.
    """
    inflation = get_trimmed_mean_annual().data.astype(float)
    inflation.index = pd.PeriodIndex(inflation.index, freq="Q")
    supply = load_results(prefix="ystar_ustar").inflation_decomposition()["supply"].rolling(4).sum()
    return (inflation - target - supply).reindex(index)


def _stances(frame: pd.DataFrame) -> pd.DataFrame:
    """Return each model's implied policy stance, on identical arithmetic.

    `nominal cash rate - nominal r*`, which is the same number as real cash less
    real r*. Every model gets the same subtraction rather than its own stance
    variable: both remaining models estimate one natively (`rstar_bonds.g` and
    `rstar_rba.stance`), and the native ones are better estimates of each
    model's own concept but worse for comparing across them. The removed
    `rstar_invert` also had one; `rstar_tvpvar` never did.
    """
    index = frame.index
    if not isinstance(index, pd.PeriodIndex):
        index = pd.PeriodIndex(index, freq="Q")
    cash = _cash_rate(index)
    return frame.apply(lambda column: cash - column)


def plot_stance(frame: pd.DataFrame, start: str | None = "1993Q1") -> None:
    """Plot how tight each model says policy was.

    What a neutral rate is FOR. A level nobody can pin down is still useful if
    the gap to the actual policy rate tracks what policy was doing.
    """
    data = frame.loc[frame.index >= pd.Period(start, freq="Q")] if start else frame
    stances = _stances(data).dropna(how="all")
    if stances.empty:
        return
    ax = mg.line_plot(
        stances,
        width=2.0,
        annotate=True,
        rounding=2,
    )
    mg.finalise_plot(
        ax,
        title="How tight was policy? Each model's answer",
        ylabel="Percentage points",
        y0=True,
        legend={"loc": "best", "fontsize": "x-small"},
        lheader="Cash rate less nominal r*, same arithmetic for every model. Positive = restrictive",
        rfooter=_footer(data.columns),
        lfooter=f"Australia. Spread between lines is structural assumptions, not error. "
                f"Data to {stances.index.max()}. ",
        show=False,
    )


def plot_stance_against_inflation(frame: pd.DataFrame, start: str | None = "1993Q1") -> None:
    """Plot each stance against the contemporaneous inflation gap.

    BUILT TO TEST SOMETHING ELSE AND REFUTED THE TEST. The idea was that tight
    policy should coincide with below-target inflation, so stance and gap should
    sit on opposite sides of zero. They do not: they move TOGETHER, in every
    model.

    That is the reaction function, not a failure. Tight policy lowers inflation
    LATER; contemporaneously, high inflation CAUSES tight policy. Reading the
    two at the same date measures the RBA responding, which is what
    `is_curve`'s notes warn about.

    Lagged, the relationship is absent. `corr(stance_t, gap_{t+h})` starts at
    +0.65 (bonds) and +0.55 (rba), decays monotonically, and only crosses zero
    near h=20, reaching -0.047 and -0.029. Transmission would need a NEGATIVE
    correlation at a lag of a year or two; there is none at any horizon.

    The removed `rstar_invert` alone reached -0.56 at h=8, and that was
    circular, since its stance was built from an asserted negative IS slope.

    Kept because the comovement is the clearest picture the package has of why a
    stance cannot be validated against inflation outcomes on Australian data.
    """
    data = frame.loc[frame.index >= pd.Period(start, freq="Q")] if start else frame
    stances = _stances(data).dropna(how="all")
    if stances.empty:
        return
    index = stances.index
    if not isinstance(index, pd.PeriodIndex):
        index = pd.PeriodIndex(index, freq="Q")
    try:
        gap = _demand_gap(index)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"  note: demand gap unavailable ({type(exc).__name__}); chart skipped")
        return
    if gap.dropna().empty:
        return

    ax = mg.line_plot(
        stances,
        width=1.8,
        annotate=True,
        rounding=2,
    )
    mg.line_plot(
        gap.rename("Trimmed mean inflation gap (TTY), supply netted out"),
        ax=ax, color=["black"], width=[2.6], style=[":"], annotate=True, rounding=2,
    )
    mg.finalise_plot(
        ax,
        title="Policy tightness stance vs the inflation gap",
        ylabel="Percentage points",
        y0=True,
        # Applies to the DOTTED line only: the stance lines share the axis but
        # are a different quantity, so the band says nothing about them.
        axhspan={
            "ymin": -0.5,
            "ymax": 0.5,
            "color": "green",
            "alpha": 0.10,
            "zorder": 0,
            "label": "Inflation gap within +/-0.5pp of policy target",
        },
        legend={"loc": "best", "fontsize": "x-small", "ncol": 2},
        # The legend names the MODELS, because `_stances` carries their labels
        # through, so without this nothing on the chart says the coloured lines
        # are a rate gap rather than a rate.
        lheader="The cash rate less each model's nominal r*",
        rfooter=_footer(data.columns, inflation=True, supply=True),
        # Kept SHORT: this chart's rfooter is the longest in the package, since
        # it credits four models plus two series, and a wordier left footer
        # runs straight into it.
        lfooter=f"Australia. Compare shape, not levels. Data to {stances.index.max()}. ",
        show=False,
    )
