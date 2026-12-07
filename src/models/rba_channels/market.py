"""The market inputs to the monetary policy shock, rebuilt from public sources.

Monthly, end-of-month values, in Beckers' (RDP 2020-01) definitions and names
so the two can be compared input by input:

- cr: the cash rate target set at the month's meeting (see LATE_MOVE_DAY).
- cr_chg: its change on the previous month.
- sprd_yc_ois3: the cash rate change the market expected over the next three
  months, 3-month OIS less the cash rate. The RBA publishes OIS from July
  2001 to November 2022; outside that, its analytical zero-coupon curve
  stands in. Before, Beckers' choice: the 3-month forward rate less the
  0-year yield. After, the 3-month yield less the 0-year yield, since OIS is
  itself an average over the three months.
- sprd_ir_bab_ois3: 3-month bank bills less 3-month OIS, with the same
  zero-coupon stand-ins.
- sprd_ir_lbiz_bab3: the large business variable lending rate on credit
  outstanding less 3-month bank bills.
- sprd_ir_us_cbb_gb10: Moody's BAA less the 10-year Treasury.
"""

import pandas as pd
import readabs as ra

from src.data.fred_loader import get_fred_series

# RBA tables (readabs catalogue keys) and series IDs.
MONEY_MARKET_MONTHLY = "F1.1"  # monthly averages: used only for the last closed month
MONEY_MARKET_DAILY_ARCHIVE = "Z:F1-Daily-2010"  # to December 2010
MONEY_MARKET_DAILY = "F1"  # January 2011 on
ZERO_COUPON_ARCHIVE = "Z:F17-2008"  # daily, July 1992 to May 2013
ZERO_COUPON_CURRENT = "F17"  # daily, January 2017 on
INDICATOR_LENDING = "F5"
BUSINESS_LENDING = "F7"

CASH_RATE_TARGET = "FIRMMCRTD"
CASH_RATE_CHANGE = "FIRMMCCRT"  # the change, on its effective date
BAB3 = "FIRMMBAB90D"
OIS3 = "FIRMMOIS3D"
ZC_YIELD_0 = "FZCY0D"
ZC_YIELD_3M = "FZCY25D"
ZC_FORWARD_3M = "FZCF25D"
LARGE_BUSINESS_OLD = "FILRLBWAV"  # F5, discontinued September 2019
LARGE_BUSINESS_NEW = "FLRBFOLBV"  # F7, from July 2019

US_BAA_SPREAD = "BAA10Y"  # FRED, daily

# The months the RBA publishes OIS; outside them the zero-coupon curve stands in.
OIS_START = pd.Period("2001-07", "M")
OIS_END = pd.Period("2022-11", "M")

# The large business rate switches from the old collection to the new one
# here, the first month after the overlap.
LARGE_BUSINESS_SWITCH = pd.Period("2019-10", "M")

# An approximation to Beckers' dating of cash rate moves: before scheduled
# announcements, a move effective late in a month counts as the next month's
# decision. His rule works from meeting dates that are not public, and no day
# threshold reproduces it: he moves 30 July 1993, 31 July 1996, 23 May 1997
# and 30 July 1997, but keeps 23 March 1993 and 24 October 1994, which this
# rule moves. Neither is a forecast meeting in his 1994-2018 sample, where the
# two series agree at every meeting. From 2008 the board announces at
# scheduled meetings, which since 2024 fall mid-month, so the rule stops.
LATE_MOVE_DAY = 20
LATE_MOVE_UNTIL = pd.Period("2008-01", "M")

# Months a lending rate reading is carried forward: the rest of its quarter.
MONTHS_CARRIED = 2


def _rba(table: str) -> pd.DataFrame:
    """Return an RBA table as a float frame indexed by period."""
    data, _meta = ra.read_rba_table(table)
    if not isinstance(data.index, pd.PeriodIndex):
        msg = f"RBA {table} did not come with a PeriodIndex"
        raise TypeError(msg)
    return data.apply(pd.to_numeric, errors="coerce")


def _month_end(daily: pd.Series) -> pd.Series:
    """Return the last observation in each month."""
    s = daily.dropna()
    idx = s.index
    if isinstance(idx, pd.PeriodIndex):
        months = idx.asfreq("M")
    elif isinstance(idx, pd.DatetimeIndex):
        months = idx.to_period("M")
    else:
        msg = "daily series must have a PeriodIndex or DatetimeIndex"
        raise TypeError(msg)
    return s.groupby(months).last()


def build_market_inputs() -> pd.DataFrame:
    """Return the monthly market inputs, indexed by month."""
    last_closed = _rba(MONEY_MARKET_MONTHLY).index.max()
    daily = pd.concat([_rba(MONEY_MARKET_DAILY_ARCHIVE), _rba(MONEY_MARKET_DAILY)])
    zc_old = _rba(ZERO_COUPON_ARCHIVE)
    zc_new = _rba(ZERO_COUPON_CURRENT)

    # The target at month end (F1.1's is a monthly average, which splits a move
    # across two months), less any late move that belongs to next month's
    # meeting. Everything is cut at the last month F1.1 has closed: a month-end
    # of daily data in the current month would be a partial month.
    target = _month_end(daily[CASH_RATE_TARGET])
    moves = daily[CASH_RATE_CHANGE].dropna()
    days = moves.index
    if not isinstance(days, pd.PeriodIndex):
        msg = "daily money market table must have a PeriodIndex"
        raise TypeError(msg)
    is_late = (days.day >= LATE_MOVE_DAY) & (days < LATE_MOVE_UNTIL.asfreq("D", how="start"))
    late_by_month = moves[is_late].groupby(days[is_late].asfreq("M")).sum()
    cr = target.sub(late_by_month, fill_value=0)
    cr = cr[cr.index <= last_closed]
    bab3 = _month_end(daily[BAB3])
    bab3 = bab3[bab3.index <= last_closed]
    ois3 = _month_end(daily[OIS3])
    zcf3_old = _month_end(zc_old[ZC_FORWARD_3M])
    zcy0_old = _month_end(zc_old[ZC_YIELD_0])
    zcy3_new = _month_end(zc_new[ZC_YIELD_3M])
    zcy0_new = _month_end(zc_new[ZC_YIELD_0])

    idx = bab3.index
    if not isinstance(idx, pd.PeriodIndex):
        msg = "money market table must have a PeriodIndex"
        raise TypeError(msg)
    pre, post = idx < OIS_START, idx > OIS_END
    expected = (ois3 - cr).reindex(idx)
    expected[pre] = (zcf3_old - zcy0_old).reindex(idx)[pre]
    expected[post] = (zcy3_new - zcy0_new).reindex(idx)[post]
    bab_ois = (bab3 - ois3).reindex(idx)
    bab_ois[pre] = (bab3 - zcf3_old).reindex(idx)[pre]
    bab_ois[post] = (bab3 - zcy3_new).reindex(idx)[post]

    old = _rba(INDICATOR_LENDING)[LARGE_BUSINESS_OLD]
    new = _rba(BUSINESS_LENDING)[LARGE_BUSINESS_NEW]
    # Quarterly until about 2010, and published after the money market data:
    # each value carried forward while it was the latest reading.
    large_business = (
        pd.concat([old[old.index < LARGE_BUSINESS_SWITCH], new[new.index >= LARGE_BUSINESS_SWITCH]])
        .reindex(bab3.index)
        .ffill(limit=MONTHS_CARRIED)
    )

    d = pd.DataFrame(
        {
            "cr": cr,
            "cr_chg": cr.diff(),
            "sprd_yc_ois3": expected,
            "sprd_ir_bab_ois3": bab_ois,
            "sprd_ir_lbiz_bab3": large_business - bab3,
            "sprd_ir_us_cbb_gb10": _month_end(get_fred_series(US_BAA_SPREAD).data),
        }
    ).sort_index()
    if not isinstance(d.index, pd.PeriodIndex):
        msg = "market inputs must have a PeriodIndex"
        raise TypeError(msg)
    return d
