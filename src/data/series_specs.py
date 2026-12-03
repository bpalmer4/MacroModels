"""Common ABS series specifications.

Pre-defined ReqsTuple specifications for frequently used ABS data series.
These can be used directly with load_series() or get_abs_data().

Example:
    >>> from src.data.series_specs import UNEMPLOYMENT_RATE, CPI_TRIMMED_MEAN
    >>> from src.data.abs_loader import get_abs_data
    >>> data = get_abs_data({
    ...     "Unemployment": UNEMPLOYMENT_RATE,
    ...     "Inflation": CPI_TRIMMED_MEAN,
    ... })

"""

from src.data.abs_loader import ReqsTuple
from src.paths import INPUT_DATA

# --- Local data files ---
HISTORICAL_RATE_FILE = str(INPUT_DATA / "interbank_overnight_rate_historical.parquet")

# --- Labour Force (6202.0) ---

UNEMPLOYMENT_RATE = ReqsTuple(
    cat="6202.0",
    table="62020001",
    did="Unemployment rate ;  Persons ;",
    stype="SA",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

PARTICIPATION_RATE = ReqsTuple(
    cat="6202.0",
    table="62020001",
    did="Participation rate ;  Persons ;",
    stype="SA",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

PARTICIPATION_RATE_MALES = ReqsTuple(
    cat="6202.0",
    table="62020001",
    did="Participation rate ;  > Males ;",
    stype="SA",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

PARTICIPATION_RATE_FEMALES = ReqsTuple(
    cat="6202.0",
    table="62020001",
    did="Participation rate ;  > Females ;",
    stype="SA",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

# Published Original only — population carries no meaningful seasonality, and
# ABS back-revises the whole history on Census rebasing rather than stepping it,
# so the series has no benchmark breaks to patch.
CIVILIAN_POP_15 = ReqsTuple(
    cat="6202.0",
    table="62020001",
    did="Civilian population aged 15 years and over ;  Persons ;",
    stype="O",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

EMPLOYMENT_PERSONS = ReqsTuple(
    cat="6202.0",
    table="62020001",
    did="Employed total ;  Persons ;",
    stype="SA",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

LABOUR_FORCE_TOTAL = ReqsTuple(
    cat="6202.0",
    table="62020001",
    did="Labour force total ;  Persons ;",
    stype="SA",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

UNEMPLOYED_TOTAL = ReqsTuple(
    cat="6202.0",
    table="62020001",
    did="Unemployed total ;  Persons ;",
    stype="SA",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

HOURS_WORKED = ReqsTuple(
    cat="6202.0",
    table="62020017",  # hours worked moved from table 19 to 17 in ABS 8-digit renumber
    did="Monthly hours worked in all jobs ;  Persons ;",
    stype="SA",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

# --- Consumer Price Index (6401.0) ---
# Quarterly series from Appendix 1a (legacy quarterly measures)

CPI_ALL_GROUPS = ReqsTuple(
    cat="6401.0",
    table="64010Appendix1a",
    did="All groups CPI, seasonally adjusted ;  Australia ;",
    stype="SA",
    unit="Index Numbers",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

CPI_HEADLINE_ANNUAL = ReqsTuple(
    cat="6401.0",
    table="64010Appendix1a",
    did="All groups CPI, seasonally adjusted ;  Australia ;",
    stype="SA",
    unit="",
    seek_yr_growth=True,
    calc_growth=False,
    zip_file="",
)

# Quarterly headline (seasonally adjusted) - percentage change from previous period
CPI_HEADLINE_QUARTERLY = ReqsTuple(
    cat="6401.0",
    table="64010Appendix1a",
    did="Percentage Change from Previous Period ;  All groups CPI, seasonally adjusted ;  Australia ;",
    stype="S",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

# Quarterly trimmed mean - percentage change from previous period
CPI_TRIMMED_MEAN_QUARTERLY = ReqsTuple(
    cat="6401.0",
    table="64010Appendix1a",
    did="Percentage Change from Previous Period ;  Trimmed Mean ;  Australia ;",
    stype="S",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

# Annual trimmed mean - percentage change from corresponding quarter previous year
# The index the quarterly rate above is published from, rounded to one decimal.
# Its own percentage change is the same rate unrounded.
CPI_TRIMMED_MEAN_INDEX = ReqsTuple(
    cat="6401.0",
    table="64010Appendix1a",
    did="Index Numbers ;  Trimmed Mean ;  Australia ;",
    stype="S",
    unit="Index Numbers",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

CPI_TRIMMED_MEAN_ANNUAL = ReqsTuple(
    cat="6401.0",
    table="64010Appendix1a",
    did="Percentage Change from Corresponding Quarter of Previous Year ;  Trimmed Mean ;  Australia ;",
    stype="S",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

# Legacy alias (returns annual via seek_yr_growth - deprecated)
CPI_TRIMMED_MEAN = ReqsTuple(
    cat="6401.0",
    table="64010Appendix1a",
    did="Trimmed Mean ;  Australia ;",
    stype="SA",
    unit="",
    seek_yr_growth=True,
    calc_growth=False,
    zip_file="",
)

CPI_WEIGHTED_MEDIAN = ReqsTuple(
    cat="6401.0",
    table="64010Appendix1a",
    did="Weighted Median ;  Australia ;",
    stype="SA",
    unit="",
    seek_yr_growth=True,
    calc_growth=False,
    zip_file="",
)

# Quarterly weighted median - percentage change from previous period
CPI_WEIGHTED_MEDIAN_QUARTERLY = ReqsTuple(
    cat="6401.0",
    table="64010Appendix1a",
    did="Percentage Change from Previous Period ;  Weighted Median ;  Australia ;",
    stype="S",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

# The index the quarterly rate above is published from, rounded to one decimal.
# Its own percentage change is the same rate unrounded.
CPI_WEIGHTED_MEDIAN_INDEX = ReqsTuple(
    cat="6401.0",
    table="64010Appendix1a",
    did="Index Numbers ;  Weighted Median ;  Australia ;",
    stype="S",
    unit="Index Numbers",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

# --- National Accounts (5206.0) ---

GDP_CVM = ReqsTuple(
    cat="5206.0",
    table="5206001_Key_Aggregates",
    did="Gross domestic product: Chain volume measures ;",
    stype="SA",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

HOURS_WORKED_INDEX = ReqsTuple(
    cat="5206.0",
    table="5206001_Key_Aggregates",
    did="Hours worked: Index ;",
    stype="SA",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

GDP_CURRENT_PRICES = ReqsTuple(
    cat="5206.0",
    table="5206001_Key_Aggregates",
    did="Gross domestic product: Current prices ;",
    stype="SA",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

COMPENSATION_OF_EMPLOYEES = ReqsTuple(
    cat="5206.0",
    table="5206020_Household_Income",
    did="Compensation of employees ;",
    stype="SA",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

# Gross Operating Surplus (for capital share calculation)
# From Income from GDP table - total corporations
GROSS_OPERATING_SURPLUS = ReqsTuple(
    cat="5206.0",
    table="5206007_Income_From_GDP",
    did="Total corporations ;  Gross operating surplus ;",
    stype="SA",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

# Domestic Final Demand implicit price deflator (quarterly, seasonally adjusted)
DFD_DEFLATOR = ReqsTuple(
    cat="5206.0",
    table="5206005_Expenditure_Implicit_Price_Deflators",
    did="Domestic final demand ;",
    stype="SA",
    unit="Index Numbers",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

# Domestic Final Demand at current prices (quarterly, seasonally adjusted)
DFD_CURRENT_PRICE = ReqsTuple(
    cat="5206.0",
    table="5206003_Expenditure_Current_Price",
    did="Domestic final demand ;",
    stype="SA",
    unit="$ Millions",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

# --- Corporations' net capital stock ---
# The end-June stock (5204.0, annual, chain volume) of the two corporate sectors,
# and the corporate investment (5206.0, quarterly, chain volume, SA) that carries
# it between Junes. See `capital.py`.

CAPITAL_STOCK_NONFINANCIAL = ReqsTuple(
    cat="5204.0",
    table="5204057_Capital_Stock_By_Sector",
    did="Non-financial corporations ;  End-year net capital stock: Chain volume measures ;",
    stype="O",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

CAPITAL_STOCK_FINANCIAL = ReqsTuple(
    cat="5204.0",
    table="5204057_Capital_Stock_By_Sector",
    did="Financial corporations ;  End-year net capital stock: Chain volume measures ;",
    stype="O",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

# Each runs from 1959Q3; private business investment as a total starts only in 1985Q3.
CORPORATE_GFCF = tuple(
    ReqsTuple(
        cat="5206.0",
        table="5206002_Expenditure_Volume_Measures",
        did=did,
        stype="SA",
        unit="",
        seek_yr_growth=False,
        calc_growth=False,
        zip_file="",
    )
    for did in (
        "Private ;  Gross fixed capital formation - Non-dwelling construction - Total ;",
        "Private ;  Gross fixed capital formation - Machinery and equipment - Total ;",
        "Private ;  Gross fixed capital formation - Intellectual property products ;",
        "Public corporations ;  Gross fixed capital formation ;",
    )
)


# --- Trade (6457.0) ---

IMPORT_PRICE_INDEX = ReqsTuple(
    cat="6457.0",
    table="64570016",
    did="All groups, Imports ;",
    stype="O",
    unit="Index Numbers",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

# --- Productivity (5204.0) ---

MFP_HOURS_WORKED = ReqsTuple(
    cat="5204.0",
    table="5204013_Productivity",
    did="Multifactor productivity - Hours worked: Percentage changes ;",
    stype="O",
    unit="",
    seek_yr_growth=False,  # Already percentage changes
    calc_growth=False,
    zip_file="",
)

# --- Job Vacancies (6354.0) ---

# Surveyed in the middle month of each quarter, so published on Q-NOV quarters.
# The survey was suspended from August 2008 to August 2009.
JOB_VACANCIES = ReqsTuple(
    cat="6354.0",
    table="6354001",
    did="Job Vacancies ;  Australia ;",
    stype="SA",
    unit="",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

# --- Average Weekly Earnings (6302.0) ---

AWE_FULL_TIME_ADULTS = ReqsTuple(
    cat="6302.0",
    table="6302001",
    did="Earnings; Persons; Full Time; Adult; Ordinary time earnings ;",
    stype="Trend",
    unit="$",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

# --- Wages (6345.0) ---

WPI_TOTAL = ReqsTuple(
    cat="6345.0",
    table="634501",
    did=(
        "Quarterly Index ;  Total hourly rates of pay excluding bonuses ;  "
        "Australia ;  Private and Public ;  All industries ;"
    ),
    stype="O",
    unit="Index Numbers",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)

WPI_TOTAL_GROWTH = ReqsTuple(
    cat="6345.0",
    table="634501",
    did="Total hourly rates of pay excluding bonuses ;  Australia ;  Private and Public ;  All industries ;",
    stype="O",
    unit="",
    seek_yr_growth=True,
    calc_growth=False,
    zip_file="",
)


# Private sector only. Public sector wages are set by governments and
# tribunals rather than by the labour market, and over 1998Q1-2026Q2 the
# public index correlates -0.127 with the unemployment rate against the
# private index's -0.430. Blending the two drags the headline to -0.378, so
# about a fifth of the all-sectors index is pure attenuation for any model
# using wages as a tightness signal. Used by `ustar_wage`.
WPI_PRIVATE = ReqsTuple(
    cat="6345.0",
    table="634501",
    did=(
        "Quarterly Index ;  Total hourly rates of pay excluding bonuses ;  "
        "Australia ;  Private ;  All industries ;"
    ),
    stype="O",
    unit="Index Numbers",
    seek_yr_growth=False,
    calc_growth=False,
    zip_file="",
)


# --- Collections for common use cases ---

NAIRU_MODEL_SERIES = {
    "Unemployment Rate": UNEMPLOYMENT_RATE,
    "CPI Trimmed Mean": CPI_TRIMMED_MEAN,
}

OUTPUT_GAP_MODEL_SERIES = {
    "GDP (CVM)": GDP_CVM,
    "Hours Worked": HOURS_WORKED,
}


# --- Testing ---

if __name__ == "__main__":
    from src.data.abs_loader import load_series

    print("Testing series specifications...\n")

    print("Unemployment Rate:")
    ur = load_series(UNEMPLOYMENT_RATE)
    print(f"{ur}")
    print(ur.data.tail())

    print("\nGDP (CVM):")
    gdp = load_series(GDP_CVM)
    print(f"{gdp}")
    print(gdp.data.tail())
