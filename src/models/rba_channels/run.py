"""Command-line entry point: build and validate the monetary policy shock."""

import argparse

import mgplot as mg
import pandas as pd

from src.models.rba_channels import CHART_DIR
from src.models.rba_channels.shocks import (
    beckers_published,
    forecast_meetings,
    load_beckers_monthly,
    load_public_monthly,
    shock_variants,
)

DECIMALS = 3

# Our replication of each Beckers series, and the published column it must match.
REPLICATION = {
    "BT": "Bishop-Tulip (BT)",
    "BT-CS": "BT-CS",
    "BT (unanticipated)": "BT (Unanticipated)",
    "BT-CS (unanticipated)": "BT-CS (Unanticipated)",
}

# The benchmark every shock built here is scored against.
BENCHMARK = "BT-CS (Unanticipated)"

# The candidate for extension beyond 2018: no RBA forecasts.
CANDIDATE = "realised-CS (unanticipated)"


def _quarterly(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex meeting months to quarters (one forecast meeting a quarter)."""
    out = df.copy()
    idx = out.index
    if not isinstance(idx, pd.PeriodIndex):
        msg = "shocks must have a PeriodIndex"
        raise TypeError(msg)
    out.index = idx.asfreq("Q")
    return out


def main() -> None:
    """Print the replication and the scorecard, and chart the candidate shock."""
    parser = argparse.ArgumentParser(description="Monetary policy shocks for Australia, after Beckers (2020)")
    parser.add_argument("--chart-dir", default=None, help="Override the chart directory")
    args = parser.parse_args()

    q = forecast_meetings(load_beckers_monthly())
    ours = shock_variants(q)
    published = beckers_published()
    print(f"Sample: {len(q)} forecast meetings, {q.index[0]:%Y-%m} to {q.index[-1]:%Y-%m}")

    print("\n=== Replication of Beckers' published shocks: max |ours - published| ===")
    for mine, theirs in REPLICATION.items():
        gap = (ours[mine] - published[theirs]).abs().max()
        print(f"  {mine:24s} {gap:.2e}")

    print(f"\n=== Correlation with Beckers {BENCHMARK} (the bar is the raw cash rate change) ===")
    scored = ours.join(published[BENCHMARK].rename("benchmark"))
    public = shock_variants(forecast_meetings(load_public_monthly()))
    public_scored = public.join(published[BENCHMARK].rename("benchmark"))
    table = pd.DataFrame(
        {
            "Beckers' inputs": scored.corr()["benchmark"],
            "public market inputs": public_scored.corr()["benchmark"],
        }
    ).drop("benchmark")
    print(table.round(DECIMALS).to_string())

    chart_dir = args.chart_dir or str(CHART_DIR)
    mg.set_chart_dir(chart_dir)
    mg.clear_chart_dir()
    chart = _quarterly(scored[["benchmark", CANDIDATE]].rename(columns={"benchmark": f"Beckers {BENCHMARK}"}))
    mg.line_plot_finalise(
        chart,
        title="Monetary policy shocks: with and without RBA forecasts",
        ylabel="Percentage points",
        legend={"loc": "best", "fontsize": "x-small"},
        annotate=False,
        y0=True,
        rfooter="Source: Beckers (RDP 2020-01), RBA, ABS, FRED",
        lfooter="Australia. One forecast meeting a quarter. ",
        show=False,
    )
    print(f"\nCharts written to: {chart_dir}")


if __name__ == "__main__":
    main()
