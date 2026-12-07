"""Command-line entry point: the twelve-month outlook under four cash rate paths."""

import argparse

import mgplot as mg
import numpy as np
import pandas as pd

from src.data.cash_rate import get_cash_rate_monthly
from src.models.rate_outlook import (
    CASH,
    CHART_DIR,
    GDP,
    HORIZON,
    INFLATION_TARGET,
    N_DRAWS,
    RATE_STEP,
    RBA_SHOCK,
    SEED,
    START,
    TARGET_BAND,
    TM,
    UR,
    VARIABLES,
)
from src.models.rate_outlook.bvar import Step, fit, simulate
from src.models.rate_outlook.data import build_panel
from src.models.rate_outlook.rba_effects import MODELS, load_rba_effects

QUARTERS_PER_YEAR = 4
BANDS = (0.05, 0.15, 0.5, 0.85, 0.95)  # 90% and 70% intervals and the median
CHART_FROM = pd.Period("2019Q1", "Q-DEC")

HOLD = "Hold"
HIKE = f"Hike {RATE_STEP * 100:.0f}bp"
CUT = f"Cut {RATE_STEP * 100:.0f}bp"
MODEL = "Model's own rate path"
SCENARIO_COLOURS = {MODEL: "gray", HOLD: "darkblue", HIKE: "darkorange", CUT: "cornflowerblue"}


def _year_ended(history_qq: pd.Series, sims_qq: np.ndarray) -> np.ndarray:
    """Year-ended per cent change along each simulated path, from quarterly per cent changes."""
    hist = history_qq.dropna().to_numpy(dtype=float)[-(QUARTERS_PER_YEAR - 1) :]
    full = np.concatenate([np.tile(hist, (sims_qq.shape[0], 1)), sims_qq], axis=1)
    growth = 1 + full / 100
    windows = np.lib.stride_tricks.sliding_window_view(growth, QUARTERS_PER_YEAR, axis=1)
    return (windows.prod(axis=2) - 1) * 100


def _history_year_ended(qq: pd.Series) -> pd.Series:
    """Year-ended per cent change of a quarterly per cent change series."""
    return ((1 + qq / 100).rolling(QUARTERS_PER_YEAR).apply(np.prod, raw=True) - 1) * 100


def _with_rba_effect(
    hold: dict[str, np.ndarray],
    effects: dict[str, pd.DataFrame],
    models: list[str],
    move: float,
    lead: int,
) -> dict[str, np.ndarray]:
    """Shift the hold forecast by the RBA models' average response to a cash rate move.

    The move is made in the first forecast quarter (after `lead` simulated
    quarters of published data), scaled from the RBA's RBA_SHOCK rise, and the
    cash rate then follows the models' average path. Unemployment is
    unchanged: no response is published with these.
    """
    n = hold[CASH].shape[1]
    scale = move / RBA_SHOCK

    def path(var: str) -> np.ndarray:
        """Return the average response by simulated quarter, zero before the move."""
        avg = effects[var][models].mean(axis=1)
        out = np.zeros(n + QUARTERS_PER_YEAR)
        for h in range(lead, n):
            out[QUARTERS_PER_YEAR + h] = scale * float(avg.loc[h - lead + 1])
        return out

    gdp_level = path("GDP level")
    gdp_year_ended = gdp_level[QUARTERS_PER_YEAR:] - gdp_level[:-QUARTERS_PER_YEAR]
    return {
        "Trimmed mean, year-ended": hold["Trimmed mean, year-ended"] + path("inflation")[QUARTERS_PER_YEAR:],
        "GDP growth, year-ended": hold["GDP growth, year-ended"] + gdp_year_ended,
        UR: hold[UR],
        CASH: hold[CASH] + path("cash rate")[QUARTERS_PER_YEAR:],
    }


def _print_rba_effects(
    hold: dict[str, np.ndarray],
    effects: dict[str, pd.DataFrame],
    lead: int,
    sim_index: pd.PeriodIndex,
    year_ahead: pd.Period,
) -> None:
    """Print each RBA model's effect of a hike against hold, and the average used."""
    print(f"\n=== Effect of a {RATE_STEP * 100:.0f}bp hike vs hold, by RBA model (pp) ===")
    by_model = {}
    for model in MODELS:
        one = _with_rba_effect(hold, effects, [model], RATE_STEP, lead)
        by_model[model] = {
            f"{q}: {var}": float(np.median(one[var][:, sim_index.get_loc(q)] - hold[var][:, sim_index.get_loc(q)]))
            for q in (year_ahead, sim_index[-1])
            for var in ("Trimmed mean, year-ended", "GDP growth, year-ended")
        }
    table = pd.DataFrame(by_model).T
    table.loc["Average (used)"] = table.mean()
    print(table.round(3).to_string())
    print(f"Unemployment: no RBA estimate published with these; held at the {HOLD} forecast.")


def _quantiles(paths: np.ndarray, index: pd.PeriodIndex) -> pd.DataFrame:
    """Quantiles across draws at each quarter."""
    return pd.DataFrame(np.quantile(paths, BANDS, axis=0).T, index=index, columns=list(BANDS))


def main() -> None:
    """Print the outlook tables and write the charts."""
    parser = argparse.ArgumentParser(description="Twelve-month outlook under alternative cash rate paths")
    parser.add_argument("--chart-dir", default=None, help="Override the chart directory")
    args = parser.parse_args()

    panel = build_panel()
    balanced = panel.dropna()
    t0 = balanced.index.max()
    last = panel.index.max()
    ragged = panel.loc[panel.index > t0]
    bvar = fit(balanced)
    print(f"Estimated on {bvar.n_obs} quarters, {START} to {t0}, lockdown quarters excluded")
    print(f"Last complete quarter {last}; still to be published there:", end=" ")
    print(", ".join(v for v in VARIABLES if pd.isna(panel.loc[last, v])) or "nothing")
    print("\nLatest data:")
    print(panel.tail(3).round(2).to_string())

    # Today's cash rate, which may include moves since the last complete quarter.
    current = float(get_cash_rate_monthly().data.dropna().iloc[-1])
    paths = {MODEL: None, HOLD: current, HIKE: current + RATE_STEP, CUT: current - RATE_STEP}
    observe = [Step(observed={v: float(x) for v, x in row.dropna().items()}) for _, row in ragged.iterrows()]
    sim_index = pd.period_range(t0 + 1, last + HORIZON, freq="Q-DEC")
    forecast_index = sim_index[len(observe) :]

    # The VAR forecasts the economy with the cash rate held, and on its own
    # rate path. Hike and cut are the hold forecast plus the RBA models'
    # response to a move: the VAR's own estimate of the rate effect is not
    # credible (its signs are wrong).
    results = {}
    for name in (MODEL, HOLD):
        steps = observe + [Step(cash=paths[name]) for _ in range(HORIZON)]
        sims = simulate(bvar, balanced, steps, N_DRAWS, SEED)
        col = {v: sims[:, :, VARIABLES.index(v)] for v in VARIABLES}
        results[name] = {
            "Trimmed mean, year-ended": _year_ended(balanced[TM], col[TM]),
            "GDP growth, year-ended": _year_ended(balanced[GDP], col[GDP]),
            UR: col[UR],
            CASH: col[CASH],
        }
    effects = load_rba_effects()
    lead = len(observe)  # simulated quarters before the move
    results[HIKE] = _with_rba_effect(results[HOLD], effects, MODELS, RATE_STEP, lead)
    results[CUT] = _with_rba_effect(results[HOLD], effects, MODELS, -RATE_STEP, lead)

    year_ahead = last + QUARTERS_PER_YEAR
    pos = sim_index.get_loc(year_ahead)
    rows = []
    for name, res in results.items():
        tm = res["Trimmed mean, year-ended"][:, pos]
        rows.append(
            {
                "scenario": name,
                "cash rate": np.median(res[CASH][:, pos]),
                "trimmed mean y/y": np.median(tm),
                "tm 70% low": np.quantile(tm, 0.15),
                "tm 70% high": np.quantile(tm, 0.85),
                f"P(tm > {TARGET_BAND[1]})": (tm > TARGET_BAND[1]).mean(),
                f"P(tm < {TARGET_BAND[0]})": (tm < TARGET_BAND[0]).mean(),
                "unemployment": np.median(res[UR][:, pos]),
                "GDP y/y": np.median(res["GDP growth, year-ended"][:, pos]),
            }
        )
    print(f"\n=== {year_ahead}: twelve months after the last complete quarter (medians) ===")
    print(pd.DataFrame(rows).set_index("scenario").round(2).to_string())

    _print_rba_effects(results[HOLD], effects, lead, sim_index, year_ahead)

    print(f"\n=== Model's own cash rate path (median, 70% interval), from {current:.2f} ===")
    print(_quantiles(results[MODEL][CASH][:, len(observe) :], forecast_index)[[0.15, 0.5, 0.85]].round(2).to_string())

    chart_dir = args.chart_dir or str(CHART_DIR)
    mg.set_chart_dir(chart_dir)
    mg.clear_chart_dir()
    history = {
        "Trimmed mean, year-ended": _history_year_ended(panel[TM]),
        "GDP growth, year-ended": _history_year_ended(panel[GDP]),
        UR: panel[UR],
        CASH: panel[CASH],
    }
    target_line = {"y": INFLATION_TARGET, "color": "gray", "linestyle": "--", "linewidth": 1}
    for var, hist in history.items():
        line = target_line if var == "Trimmed mean, year-ended" else None
        _fan_chart(
            var,
            hist=hist,
            sims=results[HOLD][var],
            index=sim_index,
            scenario=f"cash rate held at {current:.2f}",
            axhline=line,
        )
        _scenario_chart(var, hist=hist, sims={k: r[var] for k, r in results.items()}, index=sim_index, axhline=line)
    print(f"\nCharts written to: {chart_dir}")


def _fan_chart(
    var: str,
    *,
    hist: pd.Series,
    sims: np.ndarray,
    index: pd.PeriodIndex,
    scenario: str,
    axhline: dict[str, object] | None,
) -> None:
    """History and the forecast fan under one scenario."""
    q = _quantiles(sims, index)
    hist = hist.dropna()
    hist = hist[hist.index >= CHART_FROM]
    ax = mg.fill_between_plot(q[[0.05, 0.95]], color="cornflowerblue", alpha=0.2, label="90% interval")
    mg.fill_between_plot(q[[0.15, 0.85]], ax=ax, color="cornflowerblue", alpha=0.35, label="70% interval")
    mg.line_plot(
        pd.DataFrame({"Actual": hist, "Forecast median": q[0.5]}),
        ax=ax,
        color=["darkblue", "darkorange"],
        width=[2.0, 2.0],
        annotate=True,
        rounding=1,
    )
    mg.finalise_plot(
        ax,
        title=f"{var}: outlook",
        ylabel="Per cent",
        lfooter=f"Australia. Quarterly BVAR, {scenario}. Actuals to {hist.index.max()}. ",
        rfooter="Source: ABS, RBA",
        legend={"loc": "best", "fontsize": "x-small"},
        axhline=axhline,
        show=False,
    )


def _scenario_chart(
    var: str,
    *,
    hist: pd.Series,
    sims: dict[str, np.ndarray],
    index: pd.PeriodIndex,
    axhline: dict[str, object] | None,
) -> None:
    """History and each scenario's median."""
    hist = hist.dropna()
    hist = hist[hist.index >= CHART_FROM]
    lines = {"Actual": hist} | {name: pd.Series(np.median(s, axis=0), index=index) for name, s in sims.items()}
    mg.line_plot_finalise(
        pd.DataFrame(lines),
        title=f"{var}: cash rate scenarios",
        ylabel="Per cent",
        color=["black", *[SCENARIO_COLOURS[name] for name in sims]],
        width=[2.0] + [1.5] * len(sims),
        annotate=False,
        lfooter=f"Australia. Medians of quarterly BVAR forecasts. Actuals to {hist.index.max()}. ",
        rfooter="Source: ABS, RBA",
        legend={"loc": "best", "fontsize": "x-small"},
        axhline=axhline,
        show=False,
    )


if __name__ == "__main__":
    main()
