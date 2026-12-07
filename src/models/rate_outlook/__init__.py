"""Twelve-month outlook for the Australian economy under alternative cash rate paths.

Exploratory, not a model. A small quarterly Bayesian VAR (Minnesota prior)
forecasts growth, unemployment, underlying inflation and wages five quarters
ahead. Each scenario fixes the cash rate path; the VAR's other variables then
respond as they have historically to the rate, identified recursively with the
cash rate ordered after the macro block (the economy does not respond to the
rate within the quarter) and before the exchange rate (which does).
"""

import pandas as pd

from src.paths import CHARTS, INPUT_DATA

CHART_DIR = CHARTS / "rate-outlook"

# Graph data from RBA Bulletin, April 2025, "Monetary Policy Transmission
# through the Lens of the RBA's Models": responses to a 100bp rise in the cash
# rate in four models, copied unchanged.
RBA_EFFECTS_FILE = INPUT_DATA / "rba_bulletin_2025_04" / "bulletin-2025-04--02.xlsx"
RBA_SHOCK = 1.0  # size of the cash rate rise behind those responses (pp)

# Variables in Cholesky order. Growth rates are quarterly per cent changes.
GDP = "GDP growth"
UR = "Unemployment rate"
TM = "Trimmed mean"
WPI = "WPI growth"
CASH = "Cash rate"
TWI = "TWI change"
VARIABLES = [GDP, UR, TM, WPI, CASH, TWI]

# Prior mean on the own first lag: 1 for levels (random walk), 0 for growth.
LEVELS = {UR, CASH}

# WPI starts in 1997Q3; one growth quarter and two lags put the first usable
# row here.
START = pd.Period("1998Q1", "Q-DEC")

# Lockdown quarters dropped from estimation (as the regressand or as a lag):
# their swings were not the economy's usual dynamics.
LOCKDOWN = (pd.Period("2020Q2", "Q-DEC"), pd.Period("2021Q3", "Q-DEC"))

N_LAGS = 2
LAMBDA_TIGHT = 0.2  # Minnesota overall tightness
LAMBDA_CROSS = 0.5  # relative tightness on other variables' lags
N_DRAWS = 4000
SEED = 20261202

HORIZON = 5  # quarters forecast beyond the last complete quarter
RATE_STEP = 0.25  # one cash rate move (pp)

INFLATION_TARGET = 2.5
TARGET_BAND = (2.0, 3.0)
