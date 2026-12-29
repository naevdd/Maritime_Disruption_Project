# Red Sea Maritime Disruption: Empirical Analysis, Risk Score & Mitigation Console

Complete, reproducible final-year Industrial Engineering project analyzing the Red Sea / Suez Canal shipping disruption on Indian automotive-component imports (HS 8708) from Europe, integrating IMF PortWatch daily chokepoint data (2019–2026), purged walk-forward forecasting, a descriptive Composite Predictive Risk Score (0–100), and a closed-form mitigation break-even engine inside an interactive Streamlit application.

## Quick Start (Run the Interactive App)

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app uses Plotly `Scattergeo` (offline Natural Earth basemap — **no Mapbox or Carto API keys required**).

## Full Reproducibility Pipeline

Run from the project root in order:

```bash
python code/build_portwatch_indicators.py   # -> data/processed/portwatch_daily_indicators.csv
python code/its_analysis.py                 # -> outputs/tables/its_*.csv & its_figure.png
python code/forecast_benchmark.py           # -> outputs/tables/forecast_*.csv & forecast_benchmark.png
python code/predictive_risk_score.py        # -> outputs/tables/predictive_risk_scores.csv, weight sensitivity & PNG
python code/scenario_module.py              # -> outputs/tables/scenario_*.csv, breakeven_summary.csv & PNGs
```

## Key Architecture & Files

- `app.py` — 5-tab Streamlit console (`Overview & Corridor Map`, `Predictive Risk Score`, `Break-Even & Mitigation`, `Walk-Forward Forecasts`, `Phase 1 ITS & Data Audit`).
- `code/breakeven_core.py` — Single source of truth for annual cost curves & closed-form break-even formulas imported by both `scenario_module.py` and `app.py`.
- `code/predictive_risk_score.py` — Builds the tunable 0–100 Composite Predictive Risk Score (default `55%` forecasted shortfall `Ŝ(t+7)`, `20%` 7-day deterioration momentum, `25%` Cape diversion pressure) and Predictive EU-Weighted Exposure Score (`0–25.58`). **Note: descriptive scores, NOT probabilities.**
- `code/forecast_benchmark.py` — Purged expanding-window walk-forward benchmark (`Ridge(alpha=10)` and `RandomForest(d=6)` vs `Persistence`) for both total vessels and container ships.
- `code/build_portwatch_indicators.py` — Processes PortWatch raw JSON feeds into daily `R(t)` ratios, `S(t)` shortfall scores, and EU-weighted exposure score.
- `code/its_analysis.py` — Interrupted Time Series analysis, empirical placebo ranks (`n=21`), transient Jan–Mar 2024 check, same-season comparison, and 6-spec sensitivity tests.
- `docs/Final_Year_Project_Abstract.docx` — Project abstract.

## Headline Verified Numbers

- **2023 HS 8708 Europe Import Base:** `$1,511.49M` (`25.58%` of `$5,908.30M` World; monthly `CV = 0.1603`).
- **Walk-Forward Forecast (`h=7`):** `Ridge(alpha=10)` beats Persistence on **Suez total (`+2.69%`)**, **Bab el-Mandeb total (`+6.68%`)**, **Suez container (`+7.93%`)**, and **Bab el-Mandeb container (`+0.36%`; `+6.92%` at `h=14`)**. Persistence leads on Cape of Good Hope and 14-day total series.
- **Latest Snapshot (`2026-12-20`):** Real-time Score `41.19/100`, Predictive Score (`t→t+7`) `40.97/100` (`Elevated / Watch`), Realized EU Exposure `12.26/25.58`, Predicted (`t+7`) `12.07/25.58`.
- **Closed-Form Break-Even (`C` vs. `B`, default 4% freight share, 5% switching cost, +12d, 22% holding, `z=1.645`):** **`p* = +105.54%`** (`$75.57M/yr`). Sustained `+32.5%` favors **Strategy B (`$31.4M/yr` vs `$44.7M/yr`)**; Peak `+339%` favors **Strategy C (`$174.4M/yr` vs `$216.7M/yr`)**.

## Compatibility

Built for Streamlit `>= 1.50` (`width="stretch"` replacing deprecated `use_container_width`) and Plotly `5.x–7.x` (uses `go.Scattergeo`, avoiding removed `scatter_mapbox`).
