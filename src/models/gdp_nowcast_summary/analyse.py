"""Charts for the GDP nowcast summary: each model's mixture density, Q/Q and annual.

A second set of charts pools every charted model with equal weight into one
density and marks its middle 50% and 90%.

Built with raw matplotlib rather than `mg.line_plot`, because the x axis is a
growth-rate grid and mgplot requires a PeriodIndex or RangeIndex. It still goes
through `mg.finalise_plot`, so styling, footers and filenames match every
other chart.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import mgplot as mg
import numpy as np
from mgplot.utilities import get_color_list
from scipy.optimize import brentq
from scipy.stats import norm

from src.models.common.nowcast_core import compute_tty
from src.models.gdp_nowcast_summary.sources import TOLERANCE, Gathered, Nowcast
from src.paths import CHARTS

CHART_DIR = CHARTS / "GDP-Nowcast-Summary"

# The grid runs this many spreads either side of the outermost nowcasts, far
# enough that every curve has fallen to nothing at the edges.
GRID_SPREADS = 4.0
GRID_POINTS = 801

# Opacity of the area under each curve below zero growth.
NEGATIVE_SHADE_ALPHA = 0.25

# The pooled density's central intervals, by coverage in per cent, widest first,
# each with the opacity of its band. The bands overlap, so the inner one reads darker.
POOLED_INTERVALS = {90: 0.2, 50: 0.3}

# Space above the highest density, as a multiple of its height, so a label at the
# peak sits inside the axes rather than in the title.
DENSITY_HEADROOM = 1.12
# How far, in points, each label sits from the point it marks. Interval ends are
# labelled outward (lower to the left, upper to the right), off the flank the
# curve climbs through. The median is labelled at the peak, beside the median
# line on the side away from zero, so neither vertical line runs through it.
LABEL_OFFSET_POINTS = 6


@dataclass(frozen=True)
class Curve:
    """One model's density on the Q/Q grid, with its summary statistics."""

    label: str
    colour: str
    density: np.ndarray        # on the Q/Q grid
    median_qoq: float
    p_negative: float          # probability of negative Q/Q growth
    p_per_capita_negative: float  # probability Q/Q growth falls short of population growth


@dataclass(frozen=True)
class Pooled:
    """Every charted model's mixture pooled with equal weight, in Q/Q growth."""

    members: list[str]
    means: np.ndarray
    sds: np.ndarray
    weights: np.ndarray        # each model's own weights times 1/N, so they sum to one
    median: float
    intervals: dict[int, tuple[float, float]]  # coverage % -> (lower, upper) Q/Q growth
    p_negative: float
    p_per_capita_negative: float

    def density(self, grid: np.ndarray) -> np.ndarray:
        """Return the pooled density on a Q/Q grid."""
        return norm.pdf(grid[:, None], self.means, self.sds) @ self.weights


def _mixture_arrays(n: Nowcast) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the means, sds and weights of a model's mixture components."""
    return (
        np.array([c.mean for c in n.components]),
        np.array([c.sd for c in n.components]),
        np.array([c.weight for c in n.components]),
    )


def _spread(n: Nowcast) -> float:
    """Return the standard deviation of a model's Q/Q mixture."""
    m, s, w = _mixture_arrays(n)
    variance = float(w @ (s**2 + m**2)) - float(w @ m) ** 2
    return float(np.sqrt(variance))


def _curve(n: Nowcast, colour: str, grid: np.ndarray, population_log: float) -> Curve:
    """Mixture density on the grid, its median, P(<0) and P(per capita < 0)."""
    m, s, w = _mixture_arrays(n)

    def cdf(x: float) -> float:
        return float(w @ norm.cdf(x, m, s))

    # Median by root-finding on the CDF, bracketed far into both tails.
    reach = GRID_SPREADS * _spread(n)
    centre = n.mixture_mean
    median = float(brentq(lambda x: cdf(x) - 0.5, centre - 2 * reach, centre + 2 * reach))
    return Curve(
        label=n.label,
        colour=colour,
        density=norm.pdf(grid[:, None], m, s) @ w,
        median_qoq=median,
        p_negative=cdf(0.0),
        p_per_capita_negative=cdf(population_log),
    )


def _pool(nowcasts: list[Nowcast], population_log: float) -> Pooled:
    """Pool the models with equal weight, f(x) = (1/N) Σ f_model(x), and find its quantiles.

    A linear pool: where the models disagree the pooled density is wider than any one of
    them, and can have more than one peak.
    """
    parts = [_mixture_arrays(n) for n in nowcasts]
    m = np.concatenate([p[0] for p in parts])
    s = np.concatenate([p[1] for p in parts])
    w = np.concatenate([p[2] for p in parts]) / len(nowcasts)

    def cdf(x: float) -> float:
        return float(w @ norm.cdf(x, m, s))

    # Bracketed far into both tails of the outermost models, as for each model's median.
    lo = min(n.mixture_mean - 2 * GRID_SPREADS * _spread(n) for n in nowcasts)
    hi = max(n.mixture_mean + 2 * GRID_SPREADS * _spread(n) for n in nowcasts)

    def quantile(p: float) -> float:
        return float(brentq(lambda x: cdf(x) - p, lo, hi))

    intervals = {}
    for coverage in POOLED_INTERVALS:
        tail = (100 - coverage) / 200
        intervals[coverage] = (quantile(tail), quantile(1 - tail))
    return Pooled(
        members=[n.label for n in nowcasts],
        means=m,
        sds=s,
        weights=w,
        median=quantile(0.5),
        intervals=intervals,
        p_negative=cdf(0.0),
        p_per_capita_negative=cdf(population_log),
    )


def _qoq_grid(nowcasts: list[Nowcast], thresholds: list[float]) -> np.ndarray:
    """Build a Q/Q grid wide enough for every curve, with each threshold on it exactly.

    The thresholds are zero, population growth and the pooled density's interval ends:
    on the grid, each shaded area ends exactly at its line.
    """
    lo = min(n.mixture_mean - GRID_SPREADS * _spread(n) for n in nowcasts)
    hi = max(n.mixture_mean + GRID_SPREADS * _spread(n) for n in nowcasts)
    grid = np.linspace(lo, hi, GRID_POINTS)
    return np.union1d(grid, [t for t in thresholds if lo < t < hi])


def _plot(
    x: np.ndarray,
    curves: list[Curve],
    densities: list[np.ndarray],
    medians: list[float],
    labels: list[str],
    *,
    shade_negative: bool,
    title: str,
    xlabel: str,
    lheader: str,
) -> None:
    """Draw each density with a dashed line at its median and a line at zero, then finalise."""
    _, ax = plt.subplots()
    for c, density, label in zip(curves, densities, labels, strict=True):
        ax.plot(x, density, color=c.colour, lw=2.0, label=label)
        if shade_negative:
            below = x <= 0.0
            ax.fill_between(x[below], density[below], color=c.colour, alpha=NEGATIVE_SHADE_ALPHA, lw=0)

    vlines: list[dict[str, object]] = [
        {"x": m, "color": c.colour, "linestyle": "--", "linewidth": 1.0}
        for c, m in zip(curves, medians, strict=True)
    ]
    vlines.append({"x": 0.0, "color": "black", "linewidth": 0.8})

    # Limits go through finalise_plot: it autoscales first, discarding any set on the axes.
    mg.finalise_plot(
        ax,
        xlim=(float(x[0]), float(x[-1])),
        ylim=(0.0, max(float(d.max()) for d in densities) * DENSITY_HEADROOM),
        title=title,
        xlabel=xlabel,
        ylabel="Density",
        axvline=vlines,
        legend={"loc": "best", "fontsize": "x-small"},
        lheader=lheader,
        rfooter="Built using: ABS",
        lfooter="Australia. Dashed lines are medians. ",
        show=False,
    )


def plot_qoq(x: np.ndarray, curves: list[Curve], target: str) -> None:
    """Q/Q growth: every model's density, with the area below zero shaded."""
    _plot(
        x,
        curves,
        [c.density for c in curves],
        [c.median_qoq for c in curves],
        [f"{c.label}: median {c.median_qoq:+.2f}, P(<0) {c.p_negative:.0%}" for c in curves],
        shade_negative=True,
        title=f"GDP nowcasts for {target}: quarterly growth",
        xlabel="Q/Q growth, per cent",
        lheader="Shaded: probability of negative growth",
    )


def plot_per_capita(x: np.ndarray, curves: list[Curve], g: Gathered, population_log: float) -> None:
    """Q/Q growth per capita: every density shifted down by population growth.

    Population growth is the compounded quarterly rate of the forward proxy for annual ERP
    growth, taken as known; in logs, like the nowcasts, per capita growth is the difference.
    """
    _plot(
        x - population_log,
        curves,
        [c.density for c in curves],
        [c.median_qoq - population_log for c in curves],
        [
            f"{c.label}: median {c.median_qoq - population_log:+.2f}, P(<0) {c.p_per_capita_negative:.0%}"
            for c in curves
        ],
        shade_negative=True,
        title=f"GDP per capita nowcasts for {g.target}: quarterly growth",
        xlabel="Q/Q growth per capita, per cent",
        lheader=f"Population growth {g.population_qoq:.2f}% (compounded quarterly rate)",
    )


def plot_annual(x_qoq: np.ndarray, curves: list[Curve], g: Gathered) -> None:
    """Annual growth: the same distributions carried through compute_tty.

    The map from Q/Q to annual growth is monotonic, so medians carry across
    directly and each density is rescaled by dq/d(annual) = 100 / (100 + annual).
    Earlier quarters are held at their published values: the curves carry no
    uncertainty from revisions to them.
    """
    x_tty = np.array([compute_tty(q, g.gdp, g.target) for q in x_qoq])
    jacobian = 100.0 / (100.0 + x_tty)
    medians = [compute_tty(c.median_qoq, g.gdp, g.target) for c in curves]
    _plot(
        x_tty,
        curves,
        [c.density * jacobian for c in curves],
        medians,
        [f"{c.label}: median {m:.2f}" for c, m in zip(curves, medians, strict=True)],
        shade_negative=False,
        title=f"GDP nowcasts for {g.target}: annual growth",
        xlabel="Through-the-year growth, per cent",
        lheader="Earlier quarters as published: excludes their revisions",
    )


def _plot_pooled(
    x: np.ndarray,
    density: np.ndarray,
    median: float,
    intervals: dict[int, tuple[float, float]],
    *,
    curve_label: str,
    title: str,
    xlabel: str,
    lheader: str,
) -> None:
    """Draw the pooled density with its intervals shaded and their ends labelled."""
    colour = get_color_list(1)[0]
    _, ax = plt.subplots()
    ax.plot(x, density, color=colour, lw=2.0, label=curve_label)
    for coverage, alpha in POOLED_INTERVALS.items():
        lower, upper = intervals[coverage]
        inside = (x >= lower) & (x <= upper)
        ax.fill_between(
            x[inside], density[inside], color=colour, alpha=alpha, lw=0,
            label=f"Middle {coverage}%: {lower:+.2f} to {upper:+.2f}",
        )
    side = 1 if median >= 0 else -1
    labels = [(median, (side * LABEL_OFFSET_POINTS, 0), "left" if side > 0 else "right", "bottom")]
    for lower, upper in intervals.values():
        labels.append((lower, (-LABEL_OFFSET_POINTS, 0), "right", "center"))
        labels.append((upper, (LABEL_OFFSET_POINTS, 0), "left", "center"))
    for point, offset, ha, va in labels:
        ax.annotate(
            f"{point:+.2f}", xy=(point, float(np.interp(point, x, density))), xytext=offset,
            textcoords="offset points", ha=ha, va=va, fontsize="x-small",
        )

    vlines: list[dict[str, object]] = [
        {"x": median, "color": colour, "linestyle": "--", "linewidth": 1.0},
        {"x": 0.0, "color": "black", "linewidth": 0.8},
    ]

    # Limits go through finalise_plot: it autoscales first, discarding any set on the axes.
    mg.finalise_plot(
        ax,
        xlim=(float(x[0]), float(x[-1])),
        ylim=(0.0, float(density.max()) * DENSITY_HEADROOM),
        title=title,
        xlabel=xlabel,
        ylabel="Density",
        axvline=vlines,
        legend={"loc": "best", "fontsize": "x-small"},
        lheader=lheader,
        rfooter="Built using: ABS",
        lfooter="Australia. Dashed line is the median. ",
        show=False,
    )


def plot_pooled(x_qoq: np.ndarray, pooled: Pooled, g: Gathered, population_log: float) -> None:
    """Chart the pooled density three ways: Q/Q, Q/Q per capita and annual.

    Each is a monotonic map of Q/Q growth, so the median and interval ends carry
    across directly. Per capita shifts by population growth in logs; annual goes
    through compute_tty with the density rescaled by 100 / (100 + annual).
    """
    density = pooled.density(x_qoq)
    lheader = f"Equal-weight pool of {', '.join(pooled.members)}"
    count = len(pooled.members)

    _plot_pooled(
        x_qoq, density, pooled.median, pooled.intervals,
        curve_label=f"Pooled ({count} models): median {pooled.median:+.2f}, P(<0) {pooled.p_negative:.0%}",
        title=f"Pooled GDP nowcast for {g.target}: quarterly growth",
        xlabel="Q/Q growth, per cent",
        lheader=lheader,
    )

    pc_median = pooled.median - population_log
    _plot_pooled(
        x_qoq - population_log, density, pc_median,
        {c: (lo - population_log, hi - population_log) for c, (lo, hi) in pooled.intervals.items()},
        curve_label=(
            f"Pooled ({count} models): median {pc_median:+.2f}, P(<0) {pooled.p_per_capita_negative:.0%}"
        ),
        title=f"Pooled GDP per capita nowcast for {g.target}: quarterly growth",
        xlabel="Q/Q growth per capita, per cent",
        lheader=lheader,
    )

    x_tty = np.array([compute_tty(q, g.gdp, g.target) for q in x_qoq])
    tty_median = compute_tty(pooled.median, g.gdp, g.target)
    _plot_pooled(
        x_tty, density * 100.0 / (100.0 + x_tty), tty_median,
        {
            c: (compute_tty(lo, g.gdp, g.target), compute_tty(hi, g.gdp, g.target))
            for c, (lo, hi) in pooled.intervals.items()
        },
        curve_label=f"Pooled ({count} models): median {tty_median:.2f}",
        title=f"Pooled GDP nowcast for {g.target}: annual growth",
        xlabel="Through-the-year growth, per cent",
        lheader=lheader,
    )


def run_analyse(g: Gathered) -> None:
    """Chart every usable nowcast, Q/Q and annual, and print the numbers."""
    mg.set_chart_dir(str(CHART_DIR))
    mg.clear_chart_dir()

    # The nowcasts' Q/Q growth is a log difference, so population growth goes into logs too.
    population_log = float(100 * np.log1p(g.population_qoq / 100))
    pooled = _pool(g.nowcasts, population_log)
    interval_ends = [end for pair in pooled.intervals.values() for end in pair]
    grid = _qoq_grid(g.nowcasts, [0.0, population_log, pooled.median, *interval_ends])
    colours = get_color_list(len(g.nowcasts))
    curves = [
        _curve(n, colour, grid, population_log) for n, colour in zip(g.nowcasts, colours, strict=True)
    ]
    for c, n in zip(curves, g.nowcasts, strict=True):
        if abs(c.median_qoq - n.point_qoq) > TOLERANCE:
            msg = f"{n.label}: charted median {c.median_qoq:.6f} is not the model's own {n.point_qoq:.6f}"
            raise ValueError(msg)

    plot_qoq(grid, curves, str(g.target))
    plot_per_capita(grid, curves, g, population_log)
    plot_annual(grid, curves, g)
    plot_pooled(grid, pooled, g, population_log)

    width = max(len(label) for label in [*(c.label for c in curves), *g.omitted, "Pooled"])
    print(f"\nGDP nowcast summary for {g.target}")
    print(f"  population growth: {g.population_qoq:.3f}% Q/Q (compounded), {g.population_annual:.3f}% annual")
    print(f"  {'model':<{width}} {'median Q/Q':>11} {'P(Q/Q<0)':>9} {'median TTY':>11}"
          f" {'pc Q/Q':>8} {'P(pc<0)':>8} {'pc TTY':>8}")
    for c in curves:
        tty = compute_tty(c.median_qoq, g.gdp, g.target)
        pc_tty = ((1 + tty / 100) / (1 + g.population_annual / 100) - 1) * 100
        print(f"  {c.label:<{width}} {c.median_qoq:>+10.2f}% {c.p_negative:>9.1%} {tty:>10.2f}%"
              f" {c.median_qoq - population_log:>+7.2f}% {c.p_per_capita_negative:>8.1%} {pc_tty:>+7.2f}%")
    for label, why in g.omitted.items():
        print(f"  {label:<{width}} not charted: {why}")

    tty = compute_tty(pooled.median, g.gdp, g.target)
    pc_tty = ((1 + tty / 100) / (1 + g.population_annual / 100) - 1) * 100
    print(f"  {'Pooled':<{width}} {pooled.median:>+10.2f}% {pooled.p_negative:>9.1%} {tty:>10.2f}%"
          f" {pooled.median - population_log:>+7.2f}% {pooled.p_per_capita_negative:>8.1%} {pc_tty:>+7.2f}%")
    print(f"  equal-weight pool of {', '.join(pooled.members)}")
    for coverage, (lo, hi) in pooled.intervals.items():
        print(f"  middle {coverage}%: Q/Q {lo:+.2f} to {hi:+.2f}%,"
              f" TTY {compute_tty(lo, g.gdp, g.target):.2f} to {compute_tty(hi, g.gdp, g.target):.2f}%,"
              f" per capita Q/Q {lo - population_log:+.2f} to {hi - population_log:+.2f}%")
    print(f"\nCharts in {CHART_DIR}")
