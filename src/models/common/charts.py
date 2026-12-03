"""Chart styling shared across models, so it cannot drift between them.

Only things that must look identical everywhere belong here. A chart that is
one model's own, drawing that model's own series with its own captions, stays
with that model even when another has a function of the same name.
"""

from typing import Any

import pandas as pd

# The pandemic window that several models exclude from their likelihoods.
#
# Deliberately plain: the shading marks quarters that carry no likelihood, so
# it should read as an absence rather than as a highlighted episode. Behind
# the lines and the credible-interval band.
#
# `label` puts it in the legend, which is where a reader looks to find out
# what a shaded band means. "excluded from fit" rather than "pandemic" alone:
# the claim is about the estimation, not the epidemiology, and a reader who
# sees only "pandemic" will take the shading for an episode marker.
#
# Gold rather than orange: several of these charts draw their headline series
# in darkorange, and an orange wash behind an orange line costs contrast where
# it is needed most. Gold at low alpha reads as a warm highlight against both
# the orange lines and the cornflower credible-interval band.
_EXCLUDED_SPAN: dict[str, Any] = {
    "color": "gold",
    "alpha": 0.20,
    "zorder": -1,
    "label": "Pandemic: excluded from fit",
}


def ustar_structure_note(constants: dict[str, Any]) -> str:
    """Describe the structure imposed on u*, for a chart footer.

    Built from the run's own recorded constants, so a chart cannot describe a
    structure the run did not use. The knot count is the thing a reader cannot
    infer from the fitted curve: one knot and three give very different
    freedom, and the charts were silent about which was in force.

    Empty for a trace saved before the structure was recorded, which is the
    right failure: better to say nothing than to state a default that may not
    be what produced the line.
    """
    law = constants.get("ustar_structure")
    if not isinstance(law, str):
        return ""
    if law == "taper":
        # "taper" is the flag value for both random walks; the stepped one
        # records where its large step ends. Under the slack split the walk is
        # on total slack, and u* is unemployment's share of it, not a walk.
        # Short, so the footer does not run into the source line.
        if constants.get("slack") == "both":
            return "u*: slack split. "
        return "u*: stepped walk. " if constants.get("stepped_walk_end") else "u*: tapered walk. "
    if law != "spline":
        return f"u*: {law}. "
    knots = [k for k in str(constants.get("spline_knots", "")).split(",") if k]
    if not knots:
        return "u*: spline. "
    count = f"{len(knots)} knot" + ("s" if len(knots) > 1 else "")
    return f"u*: spline, {count} ({', '.join(knots)}). "


def excluded_span_style() -> dict[str, Any]:
    """Return the styling for the excluded-window span.

    Shared because more than one model draws the same window on its own
    charts and the whole point is that it looks identical wherever it
    appears. A copy in each package is how it would drift.

    A fresh dict each call, since callers add `xmin`, `xmax` and their own
    label to it.
    """
    return dict(_EXCLUDED_SPAN)


def quarter_end_month[T: (pd.DataFrame, pd.Series)](data: T) -> T:
    """Put quarterly values at their quarter's last month, for a monthly chart.

    Nothing is invented inside the quarter: each quarterly value is one point,
    and the chart joins the points. The last month so a model line ends where
    its data ends, on the `model_data_end` line.
    """
    index = data.index
    if not isinstance(index, pd.PeriodIndex):
        index = pd.PeriodIndex(index, freq="Q")
    out = data.copy()
    out.index = index.asfreq("M", how="E")
    return out


def model_data_end(quarter: pd.Period) -> dict[str, Any]:
    """Return axvline kwargs marking the end of quarterly model data on a monthly chart.

    On the quarter's last month, where `quarter_end_month` puts its value, so
    model lines end on it and monthly prints to its right are ones the models
    have not seen.
    """
    return {
        "x": quarter.asfreq("M", how="end"),
        "color": "grey",
        "linestyle": ":",
        "linewidth": 1.5,
        "label": f"Model data end ({quarter})",
    }
