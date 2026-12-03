"""Labour force data loading.

Provides unemployment rate, labour force, and hours worked from ABS data.
Persons measures come from the monthly Labour Force Survey (6202.0, civilian
only), averaged over the quarters whose three months are all published. Job
vacancies come from 6354.0.
"""

from functools import cache

import numpy as np
import pandas as pd
import readabs as ra

from src.data.abs_loader import load_series
from src.data.dataseries import DataSeries
from src.data.series_specs import (
    CIVILIAN_POP_15,
    EMPLOYMENT_PERSONS,
    HOURS_WORKED,
    HOURS_WORKED_INDEX,
    JOB_VACANCIES,
    LABOUR_FORCE_TOTAL,
    PARTICIPATION_RATE,
    UNEMPLOYED_TOTAL,
)


def get_labour_force_qrtly() -> DataSeries:
    """Get total labour force, quarterly mean of the monthly LFS ('000).

    Returns:
        DataSeries with quarterly labour force

    """
    monthly = load_series(LABOUR_FORCE_TOTAL)
    return DataSeries(
        data=ra.monthly_to_qtly(monthly.data, q_ending="DEC", f="mean"),
        source=monthly.source,
        units=monthly.units,
        description="Labour force (quarterly mean from monthly LFS, cat 6202.0)",
        cat=monthly.cat,
        table=monthly.table,
    )


def get_unemployed_qrtly() -> DataSeries:
    """Get total unemployed, quarterly mean of the monthly LFS ('000).

    Returns:
        DataSeries with quarterly unemployed count

    """
    monthly = load_series(UNEMPLOYED_TOTAL)
    return DataSeries(
        data=ra.monthly_to_qtly(monthly.data, q_ending="DEC", f="mean"),
        source=monthly.source,
        units=monthly.units,
        description="Unemployed (quarterly mean from monthly LFS, cat 6202.0)",
        cat=monthly.cat,
        table=monthly.table,
    )


def get_unemployment_rate_qrtly() -> DataSeries:
    """Calculate unemployment rate from labour force and unemployed (quarterly).

    Unemployment rate = (unemployed / labour_force) * 100, from the quarterly
    means, so the rate is consistent with the two counts.

    Returns:
        DataSeries with unemployment rate (%)

    """
    lf = get_labour_force_qrtly()
    unemp = get_unemployed_qrtly()
    U = (unemp.data / lf.data) * 100

    return DataSeries(
        data=U,
        source=lf.source,
        units="%",
        description="Unemployment rate (quarterly, from monthly LFS, cat 6202.0)",
        cat=lf.cat,
        table=lf.table,
    )


def get_unemployment_rate_monthly() -> DataSeries:
    """Calculate the unemployment rate from the monthly LFS counts.

    Unemployment rate = (unemployed / labour_force) * 100, month by month, from
    the same two series the quarterly rate averages. Runs to the latest
    release, past the last complete quarter.

    Returns:
        DataSeries with monthly unemployment rate (%), on a monthly PeriodIndex

    """
    lf = load_series(LABOUR_FORCE_TOTAL)
    unemp = load_series(UNEMPLOYED_TOTAL)
    U = ((unemp.data / lf.data) * 100).dropna()
    if not isinstance(U.index, pd.PeriodIndex):
        U.index = pd.PeriodIndex(U.index, freq="M")

    return DataSeries(
        data=U,
        source=lf.source,
        units="%",
        description="Unemployment rate (monthly LFS, cat 6202.0)",
        cat=lf.cat,
        table=lf.table,
    )


def get_unemployment_change_qrtly() -> DataSeries:
    """Get quarterly change in unemployment rate.

    Returns:
        DataSeries with ΔU (percentage points)

    """
    U = get_unemployment_rate_qrtly()
    delta_U = U.data.diff(1)

    return DataSeries(
        data=delta_U,
        source=U.source,
        units="pp",
        description="Change in unemployment rate (quarterly)",
        cat=U.cat,
        table=U.table,
    )


def get_unemployment_rate_lagged_qrtly() -> DataSeries:
    """Get lagged unemployment rate (U_{t-1}).

    Returns:
        DataSeries with lagged unemployment rate (%)

    """
    U = get_unemployment_rate_qrtly()
    U_1 = U.data.shift(1)

    return DataSeries(
        data=U_1,
        source=U.source,
        units="%",
        description="Unemployment rate lagged one quarter",
        cat=U.cat,
        table=U.table,
    )


def get_unemployment_speed_limit_qrtly() -> DataSeries:
    """Get unemployment speed limit term for wage equations.

    Speed limit = ΔU_{t-1} / U_t

    This captures the rate of change in unemployment relative to its level,
    used in wage Phillips curves to capture labour market momentum effects.

    Returns:
        DataSeries with speed limit term (ratio)

    """
    U = get_unemployment_rate_qrtly()
    delta_U = U.data.diff(1)
    speed_limit = delta_U.shift(1) / U.data

    return DataSeries(
        data=speed_limit,
        source=U.source,
        units="ratio",
        description="Unemployment speed limit (ΔU_{t-1}/U_t)",
        cat=U.cat,
        table=U.table,
    )


def get_hours_worked_monthly() -> DataSeries:
    """Get hours worked from ABS Labour Force survey (monthly).

    Returns:
        DataSeries with monthly hours worked

    """
    return load_series(HOURS_WORKED)


def get_hours_worked_qrtly() -> DataSeries:
    """Get hours worked from ABS Labour Force survey (quarterly sum).

    Converts monthly hours to quarterly by summing 3 months.

    Returns:
        DataSeries with quarterly hours worked

    """
    hours = load_series(HOURS_WORKED)
    hours_q = ra.monthly_to_qtly(hours.data, q_ending="DEC", f="sum")

    return DataSeries(
        data=hours_q,
        source=hours.source,
        units=hours.units,
        description=f"{hours.description} (quarterly sum)",
        series_id=hours.series_id,
        table=hours.table,
        cat=hours.cat,
        stype=hours.stype,
    )


def get_labour_force_growth_qrtly() -> DataSeries:
    """Get quarterly labour force growth (log difference).

    Returns:
        DataSeries with labour force growth (% per quarter)

    """
    lf = get_labour_force_qrtly()
    log_lf = np.log(lf.data) * 100
    lf_growth = log_lf.diff(1)

    return DataSeries(
        data=lf_growth,
        source=lf.source,
        units="% per quarter",
        description="Labour force growth (quarterly, log difference)",
        cat=lf.cat,
        table=lf.table,
    )


def get_civilian_population_qrtly() -> DataSeries:
    """Get civilian population aged 15+ from the LFS (quarterly mean).

    Cat 6202.0 table 62020001, published Original only — population carries no
    meaningful seasonality. Aggregated by quarterly mean (a stock).

    Returns:
        DataSeries with quarterly civilian population 15+ ('000)

    """
    monthly = load_series(CIVILIAN_POP_15)
    quarterly = ra.monthly_to_qtly(monthly.data, q_ending="DEC", f="mean")

    return DataSeries(
        data=quarterly,
        source=monthly.source,
        units=monthly.units,
        description="Civilian population aged 15+ (quarterly mean from monthly LFS, cat 6202.0)",
        series_id=monthly.series_id,
        table=monthly.table,
        cat=monthly.cat,
        stype=monthly.stype,
    )


def get_participation_rate_monthly() -> DataSeries:
    """Get participation rate from ABS Labour Force survey (monthly).

    Participation rate = Labour Force / Civilian Population 15+ (%)

    Returns:
        DataSeries with monthly participation rate (%)

    """
    return load_series(PARTICIPATION_RATE)


def get_participation_rate_qrtly() -> DataSeries:
    """Get participation rate (quarterly average).

    Returns:
        DataSeries with quarterly participation rate (%)

    """
    monthly = get_participation_rate_monthly()
    quarterly = ra.monthly_to_qtly(monthly.data, q_ending="DEC", f="mean")

    return DataSeries(
        data=quarterly,
        source=monthly.source,
        units="%",
        description="Participation rate (quarterly average)",
        cat=monthly.cat,
        table=monthly.table,
    )


def get_participation_rate_change_qrtly() -> DataSeries:
    """Get quarterly change in participation rate.

    Returns:
        DataSeries with Δpr (percentage points)

    """
    pr = get_participation_rate_qrtly()
    delta_pr = pr.data.diff(1)

    return DataSeries(
        data=delta_pr,
        source=pr.source,
        units="pp",
        description="Change in participation rate (quarterly)",
        cat=pr.cat,
        table=pr.table,
    )


def get_employed_qrtly() -> DataSeries:
    """Get total employed, quarterly mean of the monthly LFS ('000).

    Employment is a stock, so the quarter is the average level. Available
    ~3 weeks after quarter-end, well ahead of the National Accounts (5206.0)
    version, which only releases alongside GDP itself.

    Returns:
        DataSeries with quarterly employment (mean of 3 months, '000)

    """
    monthly = load_series(EMPLOYMENT_PERSONS)
    return DataSeries(
        data=ra.monthly_to_qtly(monthly.data, q_ending="DEC", f="mean"),
        source=monthly.source,
        units=monthly.units,
        description="Total employed (quarterly mean from monthly LFS, cat 6202.0)",
        cat=monthly.cat,
        table=monthly.table,
    )


def get_employment_growth_qrtly() -> DataSeries:
    """Get quarterly employment growth (log difference).

    Returns:
        DataSeries with employment growth (% per quarter)

    """
    emp = get_employed_qrtly()
    log_emp = np.log(emp.data) * 100
    emp_growth = log_emp.diff(1)

    return DataSeries(
        data=emp_growth,
        source=emp.source,
        units="% per quarter",
        description="Employment growth (quarterly, log difference)",
        cat=emp.cat,
        table=emp.table,
    )


def get_employment_growth_lagged_qrtly() -> DataSeries:
    """Get lagged quarterly employment growth.

    Returns:
        DataSeries with employment growth lagged one quarter (% per quarter)

    """
    emp_growth = get_employment_growth_qrtly()
    emp_growth_1 = emp_growth.data.shift(1)

    return DataSeries(
        data=emp_growth_1,
        source=emp_growth.source,
        units="% per quarter",
        description="Employment growth lagged one quarter",
        cat=emp_growth.cat,
        table=emp_growth.table,
    )


def get_hours_growth_qrtly() -> DataSeries:
    """Get quarterly hours worked growth (log difference).

    Uses hours worked index from Labour Force survey.

    Returns:
        DataSeries with hours growth (% per quarter)

    """
    hours_index = load_series(HOURS_WORKED_INDEX)
    log_hours = np.log(hours_index.data) * 100
    hours_growth = log_hours.diff(1)

    return DataSeries(
        data=hours_growth,
        source=hours_index.source,
        units="% per quarter",
        description="Hours worked growth (quarterly, log difference)",
        cat=hours_index.cat,
        table=hours_index.table,
    )


def get_hours_growth_qrtly_lfs() -> DataSeries:
    """Quarterly hours-worked growth (log diff) from monthly LFS.

    Drop-in replacement for `get_hours_growth_qrtly()` that sources from
    the monthly LFS hours-worked series (cat 6202.0, aggregated by
    quarterly sum — hours is a flow) rather than the National Accounts
    hours-worked index (cat 5206.0, which only releases with GDP itself).

    Returns:
        DataSeries with hours growth (% per quarter)

    """
    hours_q = get_hours_worked_qrtly()
    log_hours = np.log(hours_q.data) * 100
    hours_growth = log_hours.diff(1)

    return DataSeries(
        data=hours_growth,
        source=hours_q.source,
        units="% per quarter",
        description="Hours worked growth (quarterly log diff, monthly LFS source)",
        cat=hours_q.cat,
        table=hours_q.table,
    )


# Underemployment and underutilisation are in the Labour Force Survey's table of
# underutilised persons. Selected by exact description, since the same text with an
# age range appended names each age breakdown in the same table.
_UNDERUTILISED_CAT = "6202.0"
_UNDERUTILISED_TABLE = "62020X29"


@cache
def _underutilised_qrtly(did: str, description: str) -> DataSeries:
    """Return one persons, seasonally adjusted rate from the underutilised table, as a quarterly mean."""
    found, _meta = ra.read_abs_by_desc(
        {did: {
            "did": did,
            "cat": _UNDERUTILISED_CAT,
            "table": _UNDERUTILISED_TABLE,
            "single_excel_only": _UNDERUTILISED_TABLE,
            "stype": "Seasonally Adjusted",
            "exact_match": True,
        }},
        verbose=False,
    )
    quarterly = ra.monthly_to_qtly(found[did], q_ending="DEC", f="mean")

    return DataSeries(
        data=quarterly,
        source="ABS",
        units="%",
        description=description,
        cat=_UNDERUTILISED_CAT,
        table=_UNDERUTILISED_TABLE,
    )


def get_underutilisation_rate_qrtly() -> DataSeries:
    """Get the underutilisation rate, unemployed plus underemployed as a share of the labour force (quarterly).

    Returns:
        DataSeries with the quarterly mean underutilisation rate (%)

    """
    return _underutilised_qrtly("Underutilisation rate ;  Persons ;", "Underutilisation rate (quarterly average)")


def get_underemployment_rate_qrtly() -> DataSeries:
    """Get the underemployment rate as a share of the labour force (quarterly).

    Returns:
        DataSeries with the quarterly mean underemployment rate (%)

    """
    return _underutilised_qrtly(
        "Underemployment rate (proportion of labour force) ;  Persons ;",
        "Underemployment rate (quarterly average)",
    )


def get_job_vacancies_qrtly() -> DataSeries:
    """Get job vacancies on calendar quarters, with the 2008-09 suspension as NaN.

    The survey runs in the middle month (Feb, May, Aug, Nov), so the ABS
    publishes on Q-NOV quarters; each is mapped to the calendar quarter holding
    its survey month. The suspended surveys are absent rows in the source, and
    are put back as NaN so a later window cannot silently span them.

    Returns:
        DataSeries with job vacancies ('000, seasonally adjusted)

    """
    vacancies = load_series(JOB_VACANCIES)
    data = vacancies.data.copy()
    if not isinstance(data.index, pd.PeriodIndex):
        raise TypeError("job vacancies should carry a PeriodIndex")
    data.index = data.index.to_timestamp(how="end").to_period("Q")
    data = data.reindex(pd.period_range(data.index[0], data.index[-1], freq="Q"))

    return DataSeries(
        data=data,
        source=vacancies.source,
        units=vacancies.units,
        description=f"{vacancies.description} (calendar quarters)",
        series_id=vacancies.series_id,
        table=vacancies.table,
        cat=vacancies.cat,
        stype=vacancies.stype,
    )


def get_log_vu_ratio_qrtly() -> DataSeries:
    """Get the log ratio of job vacancies to unemployed persons (quarterly).

    A measure of labour-market tightness that needs no trend or u*. Both series
    are in thousands. NaN through the 2008-09 vacancy suspension.

    Returns:
        DataSeries with log(V/U)

    """
    vacancies = get_job_vacancies_qrtly().data
    unemployed = get_unemployed_qrtly().data
    log_vu = np.log(vacancies / unemployed.reindex(vacancies.index))
    if not isinstance(log_vu, pd.Series):
        raise TypeError("log(V/U) should be a Series")

    return DataSeries(
        data=log_vu,
        source="Derived",
        units="log ratio",
        description="Log of job vacancies to unemployed persons",
        cat="Derived from ABS 6354.0 and 6202.0",
    )
