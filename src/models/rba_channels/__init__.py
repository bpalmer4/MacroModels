"""Test whether the RBA's four channels of monetary policy transmission show in the data.

Exploratory, not a model. The channels are those of the RBA explainer "The
Transmission of Monetary Policy": saving and investment, cash flow, asset prices
and wealth, and the exchange rate. Each is traced in two links, the cash rate to
an intermediate variable and that variable to a component of demand.

The first job is a monetary policy shock: the part of each cash rate decision
that neither a policy rule nor the market predicted. The benchmark is Beckers
(RBA RDP 2020-01), whose series stops in 2018. This package replicates it, then
tests how much is lost without the RBA's internal forecasts, before rebuilding
it from public data to the present.
"""

import pandas as pd

from src.paths import CHARTS, INPUT_DATA

CHART_DIR = CHARTS / "rba-channels"

# Beckers' replication files, copied unchanged from the RDP 2020-01
# supplementary zip.
BECKERS_DIR = INPUT_DATA / "beckers_rdp2020_01"
BECKERS_DATA = BECKERS_DIR / "data_final.xlsx"
BECKERS_SHOCKS = BECKERS_DIR / "rr_shocks.xlsx"
BECKERS_SHOCKS_UNANT = BECKERS_DIR / "rr_shocks_unant.xlsx"

# Beckers' estimation sample, by board meeting date.
BECKERS_START = pd.Period("1994-01", "M")
BECKERS_END = pd.Period("2018-12", "M")
