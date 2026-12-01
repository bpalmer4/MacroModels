"""Government finance statistics data loading.

Provides quarterly government spending from ABS Government Finance Statistics,
Australia (formerly 5519.0). Published 1 day before GDP, covering government
final consumption expenditure and gross fixed capital formation.

The ABS publishes GFS as a data cube (not standard time series format), so this
module parses the Excel workbook directly rather than using readabs metadata search.
"""

import logging
import re
import time
from functools import cache
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import openpyxl
import pandas as pd
import requests

from src.data.dataseries import DataSeries
from src.data.gov_spending import get_gov_growth_qrtly

logger = logging.getLogger(__name__)

GFS_URL = (
    "https://www.abs.gov.au/statistics/economy/government/"
    "government-finance-statistics-australia/latest-release"
)
_CACHE_DIR = Path(".readabs_cache")
_CACHE_FILE = _CACHE_DIR / "gfs_quarterly.xlsx"

# Re-download the workbook if the cached copy is older than this. GFS is
# released quarterly, so a same-business-day window keeps release-day runs
# fresh without re-fetching on every call. Lower this (or delete the file) if
# you need to pick up an intra-day re-issue.
_CACHE_MAX_AGE_SECONDS = 6 * 3600

# Table 15 layout (0-indexed rows; Excel row = index + 1). The section header
# above the expenditure rows must name both terms, and each series row must
# carry its label, once trailing ABS footnote markers like " (c)" are removed.
_SECTION_ROW = 7
_SECTION_TERMS = ("seasonally adjusted", "chain volume")
_SERIES_ROWS = {
    "gfce": (9, "General government final consumption expenditure"),
    "gg_gfcf": (10, "General government gross fixed capital formation"),
    "pub_gfcf": (11, "Total public gross fixed capital formation"),
}
_FOOTNOTE = re.compile(r"(\s*\([a-z]\))+\s*$")

# Quarter name → pd.Period mapping
_QTR_MAP = {"Mar": 3, "Jun": 6, "Sep": 9, "Dec": 12}


def _cache_is_fresh() -> bool:
    """Return True if the cached workbook exists and is younger than _CACHE_MAX_AGE_SECONDS."""
    if not _CACHE_FILE.exists():
        return False
    age = time.time() - _CACHE_FILE.stat().st_mtime
    return age < _CACHE_MAX_AGE_SECONDS


def _parse_quarter(label: str) -> pd.Period:
    """Parse 'Dec Qtr 2025' → pd.Period('2025Q4', 'Q-DEC')."""
    match = re.match(r"(Mar|Jun|Sep|Dec)\s+Qtr\s+(\d{4})", label)
    if not match:
        msg = f"Cannot parse quarter label: {label!r}"
        raise ValueError(msg)
    month, year = match.group(1), int(match.group(2))
    quarter = {3: 1, 6: 2, 9: 3, 12: 4}[_QTR_MAP[month]]
    return pd.Period(year=year, quarter=quarter, freq="Q-DEC")


def _download_gfs_workbook() -> Path:
    """Download the GFS workbook, caching locally."""
    _CACHE_DIR.mkdir(exist_ok=True)

    # Fetch landing page to find the Excel link
    resp = requests.get(GFS_URL, timeout=30)
    resp.raise_for_status()

    # Find xlsx link in the page
    xlsx_match = re.search(r'href="([^"]+\.xlsx)"', resp.text)
    if xlsx_match is None:
        msg = "Could not find GFS Excel link on landing page"
        raise RuntimeError(msg)

    xlsx_url = xlsx_match.group(1)
    if not xlsx_url.startswith("http"):
        # Relative URL — construct absolute
        xlsx_url = urljoin(GFS_URL, xlsx_url)

    # Download workbook
    wb_resp = requests.get(xlsx_url, timeout=60)
    wb_resp.raise_for_status()
    _CACHE_FILE.write_bytes(wb_resp.content)
    return _CACHE_FILE


@cache
def _load_gfs_table15() -> dict[str, pd.Series]:
    """Parse Table 15 (Key Measures and Fiscal Aggregates) from GFS workbook.

    Returns dict of {series_name: pd.Series} with quarterly PeriodIndex.
    """
    if not _cache_is_fresh():
        _download_gfs_workbook()

    wb = openpyxl.load_workbook(_CACHE_FILE, read_only=True)
    ws = wb["Table 15"]

    rows = list(ws.iter_rows(values_only=True))

    # Row 6 has quarter labels (1-indexed in Excel, 0-indexed here → index 5)
    quarter_labels = [v for v in rows[5] if isinstance(v, str) and v != ""]
    periods = [_parse_quarter(q) for q in quarter_labels]
    idx = pd.PeriodIndex(periods, freq="Q-DEC")

    # The rows are read by position, so confirm they are still the real,
    # seasonally adjusted block: the sheet also holds original-terms fiscal
    # aggregates further down, which a shifted layout would read silently.
    section = rows[_SECTION_ROW][0]
    if not isinstance(section, str) or not all(t in section.lower() for t in _SECTION_TERMS):
        raise ValueError(f"GFS Table 15 row {_SECTION_ROW + 1}: expected a section header containing "
                         f"{_SECTION_TERMS}, got {section!r}")

    result = {}
    for name, (row_idx, expected) in _SERIES_ROWS.items():
        label = rows[row_idx][0]
        if not isinstance(label, str) or _FOOTNOTE.sub("", label).strip() != expected:
            raise ValueError(f"GFS Table 15 row {row_idx + 1}: expected {expected!r}, got {label!r}")
        values: list[float] = []
        for v in rows[row_idx][1 : len(periods) + 1]:
            if v is None:
                values.append(np.nan)
            elif isinstance(v, (int, float)):
                values.append(float(v))
            else:
                raise TypeError(f"GFS Table 15 {name}: expected a number, got {v!r}")
        s = pd.Series(values, index=idx, name=name)
        result[name] = s

    wb.close()
    return result


def get_gov_consumption_gfs_qrtly() -> DataSeries:
    """Get general government final consumption expenditure (quarterly, SA, CVM).

    From GFS Table 15. This is a direct GDP expenditure component.

    Returns:
        DataSeries with quarterly GFCE ($m)

    """
    data = _load_gfs_table15()
    return DataSeries(
        data=data["gfce"],
        source="ABS",
        units="$m",
        description="General government final consumption expenditure (SA, CVM)",
        cat="5519.0",
        table="Table 15",
    )


def get_gov_consumption_gfs_growth_qrtly() -> DataSeries:
    """Get quarterly GFCE growth (log difference).

    Returns:
        DataSeries with GFCE growth (% per quarter)

    """
    gfce = get_gov_consumption_gfs_qrtly()
    log_g = np.log(gfce.data) * 100
    growth = log_g.diff(1)

    return DataSeries(
        data=growth,
        source=gfce.source,
        units="% per quarter",
        description="GFCE growth (quarterly, log difference, from GFS)",
        cat=gfce.cat,
        table=gfce.table,
    )


def get_gov_consumption_spliced_growth_qrtly() -> DataSeries:
    """Get GFCE growth spliced from 5206.0 history + GFS early release.

    Uses 5206.0 (national accounts) for long bridge estimation history, extended
    with GFS Table 15 for quarters not yet in 5206.0. This provides the full
    historical series for OLS estimation plus the early GFS read for the target
    quarter (1 day before GDP publication).

    The two sources produce identical growth rates on revised data, so no
    scaling is needed — GFS quarters beyond 5206.0 are simply appended.

    Returns:
        DataSeries with quarterly GFCE growth (% per quarter)

    """
    na_growth = get_gov_growth_qrtly().data  # 5206.0 — long history
    gfs_growth = get_gov_consumption_gfs_growth_qrtly().data  # GFS — early release

    # Append GFS quarters that extend beyond the national accounts
    na_last = na_growth.dropna().index[-1]
    gfs_extension = gfs_growth[gfs_growth.index > na_last].dropna()

    spliced = pd.concat([na_growth, gfs_extension]) if len(gfs_extension) > 0 else na_growth

    return DataSeries(
        data=spliced,
        source="ABS",
        units="% per quarter",
        description="GFCE growth (5206.0 history + GFS early release)",
        cat="5206.0 + GFS",
        table="spliced",
    )


def get_public_investment_gfs_qrtly() -> DataSeries:
    """Get total public gross fixed capital formation (quarterly, SA, CVM).

    From GFS Table 15. Includes general government + public corporations.

    Returns:
        DataSeries with quarterly public GFCF ($m)

    """
    data = _load_gfs_table15()
    return DataSeries(
        data=data["pub_gfcf"],
        source="ABS",
        units="$m",
        description="Total public gross fixed capital formation (SA, CVM)",
        cat="5519.0",
        table="Table 15",
    )


def get_public_investment_gfs_growth_qrtly() -> DataSeries:
    """Get quarterly public GFCF growth (log difference).

    Returns:
        DataSeries with public GFCF growth (% per quarter)

    """
    gfcf = get_public_investment_gfs_qrtly()
    log_g = np.log(gfcf.data) * 100
    growth = log_g.diff(1)

    return DataSeries(
        data=growth,
        source=gfcf.source,
        units="% per quarter",
        description="Public GFCF growth (quarterly, log difference, from GFS)",
        cat=gfcf.cat,
        table=gfcf.table,
    )
