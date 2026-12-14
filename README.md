# What 24/7 Markets Reveal About Weekend Prices — replication

Replication package for the Coinbase Institute December 2026 white-paper "What 24/7 Markets Reveal About Weekend Prices". Exhibit numbers follow the December draft. The pipeline rebuilds the five figures and four numbered tables from packaged inputs.

## Run

From this folder, using Python 3.14:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B script/run_all.py
```

After dependencies are installed, the run is offline: no API keys, data downloads, or parent-project files are needed. `script/verify.py` reruns the numerical checks on existing outputs. To rerun from scratch in a copy, retain `data/raw/` and remove the generated `data/interim/`, `data/processed/` and `output/figures/` and `output/tables/` contents; the driver recreates those directories.

| Directory | Contents |
|---|---|
| `data/raw/` | Fixed source deliveries and caches: CDE front-month BIT hourly export; CME/Databento minute bars; Hyperliquid one-minute price and liquidation caches; and a CSV of the 20 historical weekday reference values transcribed programmatically from the original Figure 2 source. “Raw” means the earliest **available packaged** input, not individual market trades. |
| `data/interim/` | UTC-normalized, consolidated market inputs; `input_manifest.csv` records each raw input’s size and SHA-256. |
| `data/processed/` | Plot data, BIT calibration, half-hour volatility/liquidation samples, Sunday event paths, exclusions, and regression/statistical diagnostics. |
| `script/` | Entry point, input normalization, exhibit construction and numerical verification. |
| `output/` | Five PNGs under `figures/`, four table CSVs plus the Figure 2 projection inputs under `tables/`, and the [checks against the draft](output/replication_checks.md). |

The snapshots are local research data.

## Exhibit map and conventions

| Exhibit | What is reproduced |
|---|---|
| Figure 1 | BIT (dated nano Bitcoin futures, **not BIP**), Aug 1, 2025–Nov 5, 2026 UTC. Heatmap of hourly averages, expressed as contracts per minute. The BIT night/day comparisons are available in `bit_four_time_buckets.csv`. Hourly bars containing the 09:30 cash open go into the 09:00–16:00 ET bucket. |
| Figure 2 | Mean observed CME daily notional on 322 trade dates, Aug 4, 2025–Oct 30, 2026, using minute close × number of contracts × contract size. Apply BIT’s weekend/CME-scheduled weekday hourly ratio (about 9.9%) and multiply by 24/23 to convert a 23-hour base to a 24-hour estimate. This is the December paper’s full-day calibration. |
| Figure 3 and Table 1 | Standard deviation of minute log returns within each half-hour. Average across half-hours; use Fri 17:00–Sun 18:00 ET for the weekend. Each commodity uses its available January (March for WTI)–October 2026 price coverage. |
| Table 2 | Ratios of median liquidation notional in **occupied 30-minute slots** (conditional on a liquidation occurring), which reproduce the draft’s four values. A separate simple calendar-day check uses Sat/Sun versus Mon–Fri and zero-fills days without liquidations; it is not the paper’s estimator. |
| Figure 4 and Table 3 | Median absolute close-to-previous-close log moves at and around Sunday 18:00 ET, in basis points. The benchmark move at the reopen generally spans the closure; it is not CME’s 18:00 open-to-close return. The Natural Gas Hyperliquid cell does not exactly match the draft. |
| Figure 5 and Table 4 | Paired direction counts, weekend move versus CME gap, and Hyperliquid first-minute response versus the signed CME gap. The gap uses the first Sunday trade and the last same-contract Friday close within 16:55–16:59 ET. Inference uses OLS with HC3 standard errors; inference is descriptive and not a test of zero overreaction in all markets. |

The four-commodity order in output tables is Gold, Silver, WTI, Natural Gas. The [checks](output/replication_checks.md) preserve quoted paper values alongside conflicting computed values rather than hard-coding agreement. No pre-rendered chart or final result CSV is used as input. The historical market comparison points are the sole published numeric inputs.
