"""Capital stock data loading: the corporations' net capital stock, quarterly.

The ABS publishes the net capital stock annually, at end-June (5204.0, by
sector, chain volume measures). Within each financial year the quarterly path
is the opening stock plus cumulative corporate investment (5206.0: private
non-dwelling construction, machinery and equipment, intellectual property
products, and public corporations), less the year's depreciation spread evenly
over its quarters, so each June lands on the published stock. The year's
depreciation is derived, not assumed: opening stock plus the year's investment
less closing stock. After the last published June the path carries forward
that year's depreciation rate, until the next annual release.
"""

from functools import cache
from itertools import pairwise

import numpy as np
import pandas as pd

from src.data.abs_loader import load_series
from src.data.dataseries import DataSeries
from src.data.series_specs import CAPITAL_STOCK_FINANCIAL, CAPITAL_STOCK_NONFINANCIAL, CORPORATE_GFCF

QUARTERS_PER_YEAR = 4


@cache
def get_capital_stock_qrtly() -> DataSeries:
    """Get the corporations' net capital stock, quarterly, chain volume ($ millions).

    Non-financial plus financial corporations, as published at each end-June,
    with the quarters between carried by corporate investment (see the module
    docstring).

    Returns:
        DataSeries with quarterly capital stock

    """
    sectors = [load_series(spec) for spec in (CAPITAL_STOCK_NONFINANCIAL, CAPITAL_STOCK_FINANCIAL)]
    annual = pd.concat([s.data for s in sectors], axis=1).sum(axis=1, min_count=len(sectors)).dropna()
    years = annual.index
    if not isinstance(years, pd.PeriodIndex):
        msg = "capital stock must have a PeriodIndex"
        raise TypeError(msg)
    junes = years.asfreq("Q-DEC", how="E")

    flows = [load_series(spec).data for spec in CORPORATE_GFCF]
    investment = pd.concat(flows, axis=1).sum(axis=1, min_count=len(flows)).dropna()
    quarters = investment.index
    if not isinstance(quarters, pd.PeriodIndex):
        msg = "investment must have a PeriodIndex"
        raise TypeError(msg)
    investment.index = quarters.asfreq("Q-DEC")

    paths = [pd.Series(annual.to_numpy()[:1], index=junes[:1])]
    steps = np.arange(1, QUARTERS_PER_YEAR + 1) / QUARTERS_PER_YEAR
    depreciation_rate = 0.0
    for (opening, closing), (start, end) in zip(pairwise(junes), pairwise(annual.to_numpy()), strict=True):
        cumulative = investment.loc[opening + 1 : closing].cumsum()
        if len(cumulative) != QUARTERS_PER_YEAR:
            msg = f"corporate investment does not cover {opening + 1} to {closing}"
            raise ValueError(msg)
        depreciation = start + cumulative.iloc[-1] - end
        paths.append(start + cumulative - depreciation * steps)
        depreciation_rate = depreciation / start

    stock = pd.concat(paths)
    level, quarterly_rate = stock.iloc[-1], depreciation_rate / QUARTERS_PER_YEAR
    for quarter in investment.index[investment.index > stock.index[-1]]:
        level = level * (1 - quarterly_rate) + investment[quarter]
        stock[quarter] = level

    return DataSeries(
        data=stock,
        source="ABS",
        units=sectors[0].units,
        description="Corporations' net capital stock (5204.0 end-June, carried by 5206.0 investment)",
        table=f"{sectors[0].table}; {CORPORATE_GFCF[0].table}",
        cat="5204.0, 5206.0",
        stype="Seasonally Adjusted",
    )


def get_capital_growth_qrtly() -> DataSeries:
    """Get quarterly capital stock growth (log difference).

    Returns:
        DataSeries with capital growth (% per quarter)

    """
    capital = get_capital_stock_qrtly()
    log_capital = np.log(capital.data) * 100
    capital_growth = log_capital.diff(1)

    return DataSeries(
        data=capital_growth,
        source=capital.source,
        units="% per quarter",
        description="Capital stock growth (quarterly, log difference)",
        series_id=capital.series_id,
        table=capital.table,
        cat=capital.cat,
        stype=capital.stype,
    )
