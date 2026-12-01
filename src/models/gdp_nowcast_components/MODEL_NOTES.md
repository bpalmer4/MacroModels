# GDP Nowcast: Components (Expenditure Identity)

A **T-0 nowcast**: run the day before the Quarterly National Accounts (5206.0)
are published, it reconstructs quarter-on-quarter GDP growth as the sum of
expenditure components' **contributions to growth**, each read from its own
source release that lands a day (or weeks) ahead of GDP. T-0 here matches the
sibling nowcast models' month-indexed publication cycle (T-3m … T-0): it is the
run timing, the complete information set the day before GDP. It is distinct from
the quarter index `T` used in the contribution formula below, where `T` is the
*target quarter* and `T-1` its predecessor.

```
GDP growth (ppt) =  Household consumption  +  Government consumption
                 +  Private investment  +  Public investment
                 +  Inventories  +  Net exports   [ + statistical discrepancy ]
```

Private and public GFCF are kept as **separate** stack segments (not merged into
the ABS-style single GFCF bar) because their T-0 reliability is opposite: public
investment is accounting-exact from GFS while private investment is the bridged,
AI-capex-driven, import-offset-prone piece and one of the largest errors. Splitting
keeps that difference legible.

This is a structural accounting build-up: complementary to, not a competitor of,
the statistical nowcasts (`gdp_nowcast_bridge`, `_dfm`, `_bvar`), which regress
GDP growth on indicator panels. Its edge: at T-0 net exports and government are
**measured, not forecast**, and inventories, the other volatile contributor, is
anchored on a measured prior-quarter flow. Its output is interpretable, a
stacked-ppt decomposition telling you
*where* growth comes from, not just a headline number.

## Contribution formula

Each component's contribution to q/q growth, in chain volume measures (CVM):

```
contribution_T (ppt) = Δ(component_T) / GDP_{T-1} × 100
```

`GDP_{T-1}` is the last *published* real GDP (the denominator is lagged by index,
so the T-quarter source, out a day early, divides by the last published GDP).
Inventories enter GDP as a flow, so their contribution is a difference *of
flows*: `(flow_T − flow_{T-1}) / GDP_{T-1} × 100`. Only `flow_T` needs a proxy.
`flow_{T-1}` is the NA changes-in-inventories published with last quarter's
accounts, so it is read from 5206 rather than differenced out of the 5676 stock:
proxying it too injected the 5676 coverage gap (farm and public excluded) a
second time with the opposite sign, so one bad stock reading cost two quarters.
`flow_T` is the 5676 stock change put on the NA basis by an OLS fitted strictly
before `T` (the two series measure different aggregates, so the raw stock change
is not commensurate with `flow_{T-1}`).

## Components and sources (at T-0)

| Component | Source @ T-0 | Method |
|---|---|---|
| Household consumption | 5682.0 t.5682015 CVM index (~5 wk) | **growth bridge → level** |
| Government consumption | GFS Table 15 CVM $m (~1 day) | accounting-exact |
| Private GFCF | 5625.0 capex + 8755.0 construction (~1–3 wk) | **contribution bridge** |
| Public GFCF | GFS Table 15 CVM $m (~1 day) | accounting-exact |
| Inventories | 5676.0 t.5676001 CVM $m level (~1 day) + 5206 NA flow @ T-1 | **flow bridge, NA-anchored** |
| Net exports | 5302.0 t.530205 CVM $m (~1 day) | accounting-exact |

The backtest prints each component's error against its published contribution.

- **Accounting-exact**: real $m CVM levels that map straight onto the GDP
  identity. Government consumption tracks the published NA contribution almost
  perfectly, confirming GFS Table 15 is CVM and needs no deflator.
- **Inventories (flow bridge, NA-anchored)**: the 5676 private non-farm stock is
  the only T-0 source, but it is a partial-coverage proxy (farm and public
  excluded), and the contribution differences two flows. Anchoring the T-1 flow
  on the published NA number is what does the work: it cuts the component's error
  substantially, and rescaling the T flow onto the NA basis adds a little more.
  Bridging *without* anchoring achieves nothing, which is what identifies the T-1
  term rather than the proxy's scale as the fault.
- **Household consumption (growth bridge → level)**: the HSI is a CVM *index*
  covering only the volatile, transaction-based ~⅔ of consumption (it maps to
  HFCE at a slope well below 1, see `diagnostics.plot_source_vs_na`). It is
  handled the same way as the exact components: fit HFCE *growth* on HSI growth
  over the **ex-COVID** history before the target quarter (COVID broke the
  relationship), predict
  the target-quarter HFCE growth, roll the last HFCE level forward by it, and take
  `ΔHFCE / GDP_{t-1} × 100`. This uses the *actual* current consumption share via
  real levels: no embedded average share, no rounding, so consumption is no
  longer a special case. It remains an inference with moderate, irreducible error:
  no T-0 source *is* household consumption.
- **Private GFCF (contribution bridge)**: capex + construction miss IP products
  and some industries, so the published private-GFCF contribution is regressed on
  their growth (expanding window, no look-ahead). The weakest leg: capex is only a
  loose fit to GFCF.
- **Statistical discrepancy**: the residual that makes the five stacked
  components sum to headline GDP (GDP is the average of the I/E/P measures). It
  is **zero in the central nowcast**. The uncertainty band, sized on the
  backtest's headline error, carries it alongside the bridge error.

## Two hard-won data gotchas (ported from the ~/ABS notebooks)

1. **Re-referencing guard** (`data.reref_factor`, live only). ABS CVM are
   re-referenced annually at the September accounts. The source releases drop a
   day *before* the accounts, so in that straddle the source is on the new
   reference year while the last published GDP is still on the old one. A CVM
   level is a clean scalar under re-referencing, so the source is down-weighted
   onto the GDP vintage's basis using the median ratio of the current series to
   the vintage that was current when GDP last printed (`history=` fetch). Applied
   to inventories and to exports/imports separately (net exports is a small,
   heavily-leveraged balance of two large aggregates). Outside the straddle the
   factor is ~1.0 and the extra fetch is skipped.

2. **Quarterly household spending retrieval** (`data.household_spending_cvm_level`).
   The quarterly CVM table 5682015 only ships with the monthly 5682.0 release
   that lands on a quarter-end month. Because the target quarter is known up
   front, fetch that snapshot directly via `history=<quarter-end month of T>`
   rather than the download-then-check-then-fallback dance: if the quarter isn't
   in it, it isn't there. Anchored to the target quarter, not to `today`.

   **The diagnostics need a fallback that the model itself does not.** Gotcha 2 means the
   loader returns an *empty* series for a quarter whose snapshot has not shipped. The model
   treats that as "pending release" and a `nan` nowcast, which is right for T-0 early in a
   quarter. The diagnostic charts are historical fits that never need the target quarter, so
   `diagnostics._hh_target_month` steps back to the most recent quarter whose snapshot exists
   (at most `_HH_SNAPSHOT_LOOKBACK` quarters) rather than fit on an empty frame, and caches the
   resolved tag because the loader is not itself cached and each call is a snapshot fetch.

## Architecture

One as-of-parameterised contribution path (`model._contribute`) is shared by the
live run and the backtest, so a component becomes a number in exactly one place.

- `data.py`: component sources, published contributions, household trick,
  re-referencing guard. Everything is a `Q-DEC` quarterly `pd.Series`.
- `model.py`: `AsOf` information set, `_contribute` (the shared math), the two
  OLS bridges, `NowcastResult`, text summary, the stacked contributions chart,
  and the live CLI (`run_nowcast`).
- `backtest.py`: replays the nowcast, reports headline + per-component error.

```bash
./run-gdp-nowcast-components.sh                                    # live (T-0)
uv run python -m src.models.gdp_nowcast_components.backtest        # backtest
```

Output (`charts/GDP-Nowcast-Components/`): a per-component text table reporting
both the Q/Q nowcast and its annual (TTY) re-expression, plus the
component-specific **Contributions to Quarterly GDP Growth** stacked chart
(matching the ABS 5206 chart with the unpublished quarter appended as the final
bar) and the per-component history charts. It also emits the three **standard
nowcast charts** shared with the sibling models (`Q/Q fan`, `TTY fan`, and the
combined annual-line + quarterly-bars chart) via
`src/models/common/nowcast_charts.py` (`plot_nowcast_charts`) and
`src/models/common/nowcast_core.py` (`compute_tty`), the same shared helpers the
bridge/DFM/BVAR models use, with a goldenrod CI fan.
The Q/Q band is ±Z·σ, where σ is the backtest's headline RMSE (summed nowcast vs
published GDP growth) from 2020Q1 on, COVID quarters excluded. That error carries
both the bridged components' misses and the statistical discrepancy. Earlier
quarters are left out because the bridges were then fitted on too little history.
The live run reads the saved backtest, so **run the backtest before the live
nowcast**; it stops if the backtest file is missing or too short. The annual band
is the Q/Q band rolled through the same Q/Q→annual conversion. Backtest artefacts
land in `model_outputs/gdp_nowcast_components/`.

## Backtest (2015Q1–latest, pseudo real-time)

The backtest prints headline error (summed nowcast vs published GDP growth: MAE,
RMSE, bias, over all quarters and ex-COVID) and each component's error against its
published contribution, and saves both to `model_outputs/gdp_nowcast_components/`.

- The **accounting-exact** pieces (government, public GFCF, net exports) are tight.
- **Household consumption**, **private GFCF** and **inventories** are the inferred
  pieces and carry nearly all the error. The NA-anchored inventories bridge
  removes most of what was once the headline bias, because the old formula's
  error was serially correlated by construction.
- Read the headline over the **whole** 2015Q1 window with care: the early years
  fit the private-GFCF bridge on a handful of quarters (it needs only
  `len(names) + 5`), so they reflect an expanding window starting cold, not
  current accuracy. That is why the uncertainty band starts in 2020. Comparisons
  against the sibling nowcasts must use a common window *and* a common vintage.

### Caveats

- **Pseudo real-time**: inputs and evaluation use latest-vintage data truncated
  to the as-of set, so the September re-referencing straddle (a live-only effect)
  is not exercised and live Sep-quarter uncertainty is slightly understated.
- **GFS history**: the GFS workbook's Table 15 covers only the last few years,
  which would otherwise cap the full-identity backtest at a short window. Government is
  accounting-exact, so the backtest substitutes the published NA government
  contribution before GFS reaches (`gov_fallback=True`, flagged per quarter),
  unlocking the long household / GFCF / inventories window. Live runs always use
  GFS.

## Open improvement avenues

1. **Inventories**: what is left is a small under-prediction, which is the farm
   and public coverage gap being carried by the bridge's intercept rather than measured.
   A farm-inventories proxy (ABS crop estimates) is the only obvious lead on it.
2. **Household consumption**: the growth-bridge→level path (ex-COVID) is about as
   far as the HSI can be pushed: it sees only ~⅔ of consumption, so the leg is an
   irreducible moderate-error inference. Per-category
   decomposition was considered and rejected: it can't reach the ~⅓ the HSI never
   covers (rent, electricity, comms, education, financial), which the aggregate
   intercept already approximates.
3. **Private GFCF**: capex + construction under-cover (IP products); add an
   IP-products trend or a fitted coverage scale-up.
4. **Headline debias**: if the backtest shows a persistent headline bias, a small
   intercept correction would remove it, at the usual cost to turning-point
   tracking (see the DFM notes).
