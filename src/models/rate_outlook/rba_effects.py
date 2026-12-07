"""The RBA's estimates of what a cash rate rise does, from its April 2025 Bulletin.

Each model's responses, by quarter after a RBA_SHOCK rise in the cash rate:
the cash rate path that follows (each model's own reaction afterwards), the
level of real GDP (per cent) and year-ended inflation (percentage points).
Quarter 1 is the quarter of the rise.
"""

import pandas as pd

from src.models.rate_outlook import RBA_EFFECTS_FILE

SHEET = "Monetary Policy Transmission"
GDP_GRAPH = 1
INFLATION_GRAPH = 2
CASH_RATE_GRAPH = 3
MODELS = ["MARTIN", "DINGO", "Beckers (2020)", "Murphy"]

GRAPH_ROW = 2  # row holding each graph's number, above its first column
HEADER_ROW = 6  # row holding "quarter" and the model names
FIRST_DATA_ROW = 7


def _graph(raw: pd.DataFrame, number: int) -> pd.DataFrame:
    """One graph's responses, indexed by quarter, one column per model."""
    starts = [c for c in raw.columns if raw.loc[GRAPH_ROW, c] == number]
    if len(starts) != 1:
        msg = f"graph {number} not found once in {RBA_EFFECTS_FILE.name}"
        raise ValueError(msg)
    start = raw.columns.get_loc(starts[0])
    if not isinstance(start, int):
        msg = "graph column must be unique"
        raise TypeError(msg)
    block = raw.iloc[FIRST_DATA_ROW:, start : start + 1 + len(MODELS)]
    block.columns = raw.iloc[HEADER_ROW, start : start + 1 + len(MODELS)].tolist()
    block = block.dropna(subset=["quarter"]).set_index("quarter")
    block.index = block.index.astype(int)
    return block[MODELS].astype(float)


def load_rba_effects() -> dict[str, pd.DataFrame]:
    """Return the cash rate, GDP and inflation responses, keyed by variable."""
    raw = pd.read_excel(RBA_EFFECTS_FILE, sheet_name=SHEET, header=None)
    return {
        "cash rate": _graph(raw, CASH_RATE_GRAPH),
        "GDP level": _graph(raw, GDP_GRAPH),
        "inflation": _graph(raw, INFLATION_GRAPH),
    }
