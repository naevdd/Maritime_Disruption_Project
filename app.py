#!/usr/bin/env python3
"""Red Sea Maritime Disruption Early-Warning & Mitigation Console (Streamlit App).

Run from the project root:
    pip install -r requirements.txt
    streamlit run app.py

All figures are computed directly from project CSV outputs and `code/breakeven_core.py`.
Zero external map API keys required (uses offline Plotly Scattergeo).
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from breakeven_core import (
    MitigationParams,
    breakeven_freight_premium,
    breakeven_grid_2d,
    breakeven_switching_cost,
    cost_curve,
    evaluate_costs,
    load_hs8708_2023_baseline,
)
from predictive_risk_score import assign_tier

# -----------------------------------------------------------------------------
# Page setup & lightweight theme-safe styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Red Sea Disruption Early-Warning & Mitigation Console",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .disclaimer-bar {
        padding: 0.65rem 0.9rem;
        border-radius: 0.5rem;
        border-left: 4px solid #d97706;
        background-color: rgba(245, 158, 11, 0.12);
        font-size: 0.88rem;
        margin-bottom: 0.9rem;
    }
    .tier-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        color: #ffffff;
    }
    .decision-box {
        padding: 0.85rem 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1d4ed8;
        background-color: rgba(59, 130, 246, 0.08);
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def tier_color(tier: str) -> str:
    return {
        "Normal / Low": "#15803d",
        "Elevated / Watch": "#b45309",
        "High Stress": "#c2410c",
        "Severe / Acute Shock": "#b91c1c",
    }.get(tier, "#475569")


def shortfall_to_color(val: float) -> str:
    """Color chokepoint marker from green (low stress) to crimson (severe)."""
    if pd.isna(val):
        return "#64748b"
    if val < 20:
        return "#16a34a"
    if val < 45:
        return "#ca8a04"
    if val < 70:
        return "#ea580c"
    return "#dc2626"


# -----------------------------------------------------------------------------
# Cached data loading
# -----------------------------------------------------------------------------
@st.cache_data
def load_all_data():
    data_dir = ROOT / "data" / "processed"
    tab_dir = ROOT / "outputs" / "tables"

    pw = pd.read_csv(data_dir / "portwatch_daily_indicators.csv")
    pw["date"] = pd.to_datetime(pw["date"])
    pw = pw.sort_values("date").reset_index(drop=True)

    scores = pd.read_csv(tab_dir / "predictive_risk_scores.csv")
    scores["date"] = pd.to_datetime(scores["date"])
    scores = scores.sort_values("date").reset_index(drop=True)

    mls = pd.read_csv(data_dir / "monthly_line_series.csv")
    mls["month"] = pd.to_datetime(mls["month"])

    pred_wf = pd.read_csv(tab_dir / "forecast_predictions_walkforward.csv")
    pred_wf["date"] = pd.to_datetime(pred_wf["date"])
    pred_wf["target_date"] = pd.to_datetime(pred_wf["target_date"])

    live_fc = pd.read_csv(tab_dir / "forecast_live_latest.csv")
    bm_tot = pd.read_csv(tab_dir / "forecast_benchmark_results.csv")
    bm_cnt = pd.read_csv(tab_dir / "forecast_benchmark_container_results.csv")

    its_res = pd.read_csv(tab_dir / "its_results.csv")
    its_trans = pd.read_csv(tab_dir / "its_transient_window.csv")
    its_ss = pd.read_csv(tab_dir / "its_same_season.csv")
    its_sens = pd.read_csv(tab_dir / "its_sensitivity.csv")

    wci_tl_path = tab_dir / "wci_breakeven_timeline.csv"
    wci_tl = pd.read_csv(wci_tl_path) if wci_tl_path.exists() else pd.DataFrame()
    if not wci_tl.empty:
        wci_tl["date"] = pd.to_datetime(wci_tl["date"])
        wci_tl = wci_tl.sort_values("date").reset_index(drop=True)

    be_sum_path = tab_dir / "breakeven_summary.csv"
    be_summary = pd.read_csv(be_sum_path) if be_sum_path.exists() else pd.DataFrame()

    eu_usd, world_usd, eu_share, cv_23 = load_hs8708_2023_baseline(
        data_dir / "monthly_line_series.csv"
    )
    return {
        "pw": pw,
        "scores": scores,
        "mls": mls,
        "pred_wf": pred_wf,
        "live_fc": live_fc,
        "bm_tot": bm_tot,
        "bm_cnt": bm_cnt,
        "its_res": its_res,
        "its_trans": its_trans,
        "its_ss": its_ss,
        "its_sens": its_sens,
        "wci_tl": wci_tl,
        "be_summary": be_summary,
        "eu_usd_23": eu_usd,
        "world_usd_23": world_usd,
        "eu_share_23": eu_share,
        "cv_23": cv_23,
    }


def recompute_composite(
    scores_df: pd.DataFrame,
    pred_wf: pd.DataFrame,
    live_fc: pd.DataFrame,
    series: str,
    w_shortfall: float,
    w_momentum: float,
    w_cape: float,
) -> pd.DataFrame:
    """Recompute composite monitoring & predictive risk scores live for user weights."""
    w_sum = w_shortfall + w_momentum + w_cape
    if w_sum <= 0:
        ws, wm, wc = 0.55, 0.20, 0.25
    else:
        ws, wm, wc = w_shortfall / w_sum, w_momentum / w_sum, w_cape / w_sum

    suf = "total" if series == "total" else "cont"
    cape_span = 1.0 if series == "total" else 1.5

    df = scores_df.copy()
    suez_r = df[f"suez_R_fixed_{suf}"]
    bem_r = df[f"bem_R_fixed_{suf}"]
    cape_r = df[f"cape_R_fixed_{suf}"]

    df["dyn_comp_sf_now"] = 0.5 * (
        np.clip((1.0 - suez_r) * 100.0, 0.0, 100.0)
        + np.clip((1.0 - bem_r) * 100.0, 0.0, 100.0)
    )
    delta_r7 = 0.5 * ((suez_r - suez_r.shift(7)) + (bem_r - bem_r.shift(7)))
    df["dyn_delta_r7"] = delta_r7
    df["dyn_comp_mom"] = np.clip((-delta_r7 / 0.25) * 100.0, 0.0, 100.0)
    df["dyn_comp_cape"] = np.clip(((cape_r - 1.0) / cape_span) * 100.0, 0.0, 100.0)

    df["dyn_score_now"] = (
        ws * df["dyn_comp_sf_now"]
        + wm * df["dyn_comp_mom"]
        + wc * df["dyn_comp_cape"]
    )
    df["dyn_tier_now"] = df["dyn_score_now"].apply(assign_tier)

    if series == "total":
        sf_pred7 = df["comp_shortfall_pred7"]
        suez_p7 = df["suez_R_pred7_total"]
        bem_p7 = df["bem_R_pred7_total"]
    else:
        # Container h=7 predictions already merged in predictive_risk_scores.csv
        sf_pred7 = df["redsea_S_cont_pred7"]
        suez_p7 = df["suez_cont_R_pred7"]
        bem_p7 = df["bem_cont_R_pred7"]

    df["dyn_comp_sf_pred7"] = sf_pred7
    df["dyn_suez_p7"] = suez_p7
    df["dyn_bem_p7"] = bem_p7
    df["dyn_score_pred7"] = (
        ws * df["dyn_comp_sf_pred7"]
        + wm * df["dyn_comp_mom"]
        + wc * df["dyn_comp_cape"]
    )
    df["dyn_tier_pred7"] = df["dyn_score_pred7"].apply(assign_tier)
    df["ws_eff"], df["wm_eff"], df["wc_eff"] = ws, wm, wc
    return df


# -----------------------------------------------------------------------------
# Offline Plotly Scattergeo Corridor Map
# -----------------------------------------------------------------------------
def build_corridor_map(row: pd.Series, series: str) -> go.Figure:
    suf = "total" if series == "total" else "cont"
    suez_s = float(row[f"suez_S_{suf}"])
    bem_s = float(row[f"bem_S_{suf}"])
    suez_r = float(row[f"suez_R_fixed_{suf}"])
    bem_r = float(row[f"bem_R_fixed_{suf}"])
    cape_r = float(row[f"cape_R_fixed_{suf}"])
    cape_pressure = float(np.clip(((cape_r - 1.0) / (1.0 if suf == "total" else 1.5)) * 100.0, 0.0, 100.0))

    # Ocean waypoints so routes stay over water cleanly
    suez_route_lat = [51.92, 50.0, 44.0, 36.14, 36.0, 34.0, 31.3, 30.58, 28.0, 20.0, 12.60, 12.5, 15.0, 18.95]
    suez_route_lon = [4.48, -3.5, -10.0, -5.35, 5.0, 18.0, 32.3, 32.34, 33.8, 38.5, 43.33, 50.0, 62.0, 72.95]

    cape_route_lat = [51.92, 49.5, 38.0, 22.0, 5.0, -15.0, -34.36, -34.5, -20.0, -2.0, 10.0, 18.95]
    cape_route_lon = [4.48, -5.5, -12.5, -18.5, -15.0, 4.0, 18.47, 26.0, 42.0, 52.0, 64.0, 72.95]

    red_sea_stressed = 0.5 * (suez_s + bem_s) >= 25.0

    fig = go.Figure()

    # Suez / Red Sea Route
    fig.add_trace(
        go.Scattergeo(
            lat=suez_route_lat,
            lon=suez_route_lon,
            mode="lines",
            name="Red Sea / Suez Route (Baseline)",
            line=dict(
                width=2.6 if not red_sea_stressed else 1.8,
                color="#dc2626" if red_sea_stressed else "#2563eb",
                dash="dash" if red_sea_stressed else "solid",
            ),
            hoverinfo="skip",
        )
    )

    # Cape of Good Hope Detour Route
    fig.add_trace(
        go.Scattergeo(
            lat=cape_route_lat,
            lon=cape_route_lon,
            mode="lines",
            name="Cape of Good Hope Detour (+12 days)",
            line=dict(
                width=3.2 if red_sea_stressed else 1.5,
                color="#0f766e" if red_sea_stressed else "#64748b",
                dash="solid" if red_sea_stressed else "dot",
            ),
            hoverinfo="skip",
        )
    )

    # Origin / Destination Ports
    fig.add_trace(
        go.Scattergeo(
            lat=[51.92, 18.95],
            lon=[4.48, 72.95],
            mode="markers+text",
            text=["Rotterdam (EU)", "JNPT / Mumbai (IN)"],
            textposition=["top right", "middle right"],
            textfont=dict(size=11, color="#0f172a"),
            marker=dict(size=11, color="#1e293b", symbol="square"),
            name="Corridor Endpoints",
            hovertemplate="<b>%{text}</b><extra></extra>",
        )
    )

    # Chokepoint markers colored by stress / diversion pressure
    cp_lats = [30.58, 12.60, -34.36]
    cp_lons = [32.34, 43.33, 18.47]
    cp_names = ["Suez Canal", "Bab el-Mandeb", "Cape of Good Hope"]
    cp_sizes = [
        18 + 0.22 * suez_s,
        18 + 0.22 * bem_s,
        18 + 0.22 * cape_pressure,
    ]
    cp_colors = [
        shortfall_to_color(suez_s),
        shortfall_to_color(bem_s),
        "#0f766e" if cape_r >= 1.25 else "#2563eb",
    ]
    cp_texts = [
        f"Suez<br>R={suez_r:.2f} | S={suez_s:.0f}",
        f"Bab el-Mandeb<br>R={bem_r:.2f} | S={bem_s:.0f}",
        f"Cape<br>R={cape_r:.2f}",
    ]
    n_col_key = "total" if suf == "total" else "container"
    cp_hover = [
        f"<b>Suez Canal</b><br>Activity Ratio R(t): {suez_r:.3f}<br>Shortfall S(t): {suez_s:.1f}/100<br>Daily calls: {int(row[f'suez_n_{n_col_key}'])}<extra></extra>",
        f"<b>Bab el-Mandeb</b><br>Activity Ratio R(t): {bem_r:.3f}<br>Shortfall S(t): {bem_s:.1f}/100<br>Daily calls: {int(row[f'bem_n_{n_col_key}'])}<extra></extra>",
        f"<b>Cape of Good Hope</b><br>Activity Ratio R(t): {cape_r:.3f}<br>Diversion Pressure: {cape_pressure:.1f}/100<br>Daily calls: {int(row[f'cape_n_{n_col_key}'])}<extra></extra>",
    ]
    fig.add_trace(
        go.Scattergeo(
            lat=cp_lats,
            lon=cp_lons,
            mode="markers+text",
            text=cp_texts,
            textposition=["top left", "bottom right", "bottom center"],
            textfont=dict(size=10, color="#0f172a"),
            marker=dict(size=cp_sizes, color=cp_colors, line=dict(width=1.8, color="white"), opacity=0.92),
            name="Chokepoints",
            hovertemplate=cp_hover,
        )
    )

    fig.update_geos(
        projection_type="natural earth",
        lataxis_range=[-42, 60],
        lonaxis_range=[-25, 88],
        showland=True,
        landcolor="#f1f5f9",
        showocean=True,
        oceancolor="#e0f2fe",
        showcountries=True,
        countrycolor="#cbd5e1",
        showcoastlines=True,
        coastlinecolor="#94a3b8",
        showframe=False,
    )
    fig.update_layout(
        height=470,
        margin=dict(l=0, r=0, t=30, b=0),
        title=dict(
            text=f"Europe–India Maritime Corridor — {row['date'].strftime('%Y-%m-%d')} ({'Total Vessels' if suf == 'total' else 'Container Ships'})",
            font=dict(size=14),
            x=0.01,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.05, xanchor="left", x=0.0),
    )
    return fig


# -----------------------------------------------------------------------------
# Main App
# -----------------------------------------------------------------------------
def main():
    try:
        D = load_all_data()
    except FileNotFoundError as exc:
        st.error(
            f"Required project data file not found: {exc}. "
            "Run the pipeline scripts from the project root (`python code/build_portwatch_indicators.py`, "
            "`forecast_benchmark.py`, `predictive_risk_score.py`, `scenario_module.py`)."
        )
        st.stop()

    pw = D["pw"]
    scores_base = D["scores"]
    pred_wf = D["pred_wf"]
    live_fc = D["live_fc"]
    eu_share = D["eu_share_23"]
    max_exp = eu_share * 100.0

    min_dt = scores_base["date"].min().date()
    max_dt = scores_base["date"].max().date()

    # Initialize replay date in session state safely
    if "replay_date" not in st.session_state:
        st.session_state["replay_date"] = max_dt

    def set_replay_date(d: date):
        st.session_state["replay_date"] = max(min(d, max_dt), min_dt)

    # -------------------------------------------------------------------------
    # Sidebar Controls
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("Control Panel")
        series_choice = st.radio(
            "Vessel Series",
            options=["total", "container"],
            format_func=lambda x: "Total Vessels (Benchmark Primary)" if x == "total" else "Container Ships (EU HS 8708 Proxy)",
            key="series_choice",
        )

        st.subheader("Replay Date")
        st.caption("Jump to key historical regimes:")
        c1, c2 = st.columns(2)
        c1.button("Pre-Crisis", on_click=set_replay_date, args=(date(2023, 10, 15),), width="stretch", key="btn_pre")
        c2.button("Onset Dip", on_click=set_replay_date, args=(date(2024, 1, 15),), width="stretch", key="btn_onset")
        c3, c4 = st.columns(2)
        c3.button("Peak Shock", on_click=set_replay_date, args=(date(2024, 7, 1),), width="stretch", key="btn_peak")
        c4.button("Latest", on_click=set_replay_date, args=(max_dt,), width="stretch", key="btn_latest")

        selected_dt = st.slider(
            "Select Date",
            min_value=min_dt,
            max_value=max_dt,
            key="replay_date",
            format="YYYY-MM-DD",
        )

        st.divider()
        st.subheader("Risk Score Weights")
        st.caption("Weights auto-normalize to 100%. Default: 55 / 20 / 25.")
        w_sf = st.slider("Forecasted Shortfall Ŝ(t+7)", 0.0, 1.0, 0.55, 0.05, key="w_sf")
        w_mom = st.slider("7-Day Deterioration Momentum", 0.0, 1.0, 0.20, 0.05, key="w_mom")
        w_cap = st.slider("Cape Diversion Pressure", 0.0, 1.0, 0.25, 0.05, key="w_cap")

        st.divider()
        st.info(
            "**Important Scope Note:**\n"
            "All risk and exposure values are **descriptive scores (0–100 or 0–25.58)**, "
            "**not** calibrated probabilities of disruption. Only ~2–3 independent disruption "
            "onsets appear in 2019–2026 PortWatch data."
        )

    # Recompute composite scores with active sidebar weights & vessel series
    scores_dyn = recompute_composite(scores_base, pred_wf, live_fc, series_choice, w_sf, w_mom, w_cap)
    row_idx = (scores_dyn["date"].dt.date - selected_dt).abs().idxmin()
    cur = scores_dyn.loc[row_idx]
    suf = "total" if series_choice == "total" else "cont"

    # Compute default baseline mitigation params once for decision brief cross-reference
    default_p = MitigationParams(annual_eu_usd_mn=D["eu_usd_23"], daily_cv=D["cv_23"])
    default_be = breakeven_freight_premium(default_p)

    # -------------------------------------------------------------------------
    # Header
    # -------------------------------------------------------------------------
    st.title("Red Sea Disruption Early-Warning & Mitigation Console")
    st.caption(
        "Empirical trade impact (DGCIS HS 8708, 2019–2026) · IMF PortWatch chokepoint tracking "
        f"(2019-01-01 to {max_dt.strftime('%Y-%m-%d')}) · Walk-forward Ridge forecasting · "
        "Closed-form IE break-even analysis"
    )
    st.markdown(
        '<div class="disclaimer-bar">'
        '<strong>Methodology Notice:</strong> Composite Risk Score (0–100) and EU-Weighted Exposure Score '
        f'(0–{max_exp:.2f}) are <em>operational scores, NOT disruption probabilities</em>. '
        'Phase 1 ITS estimates reflect descriptive monthly market-share shifts and do not identify a causal '
        'percentage trade loss independently of broader bilateral supply/demand shifts.'
        '</div>',
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Overview & Corridor Map",
        "2. Predictive Risk Score",
        "3. Break-Even & Mitigation",
        "4. Walk-Forward Forecasts",
        "5. Phase 1 ITS & Data Audit",
    ])

    # =========================================================================
    # TAB 1: Overview & Corridor Map
    # =========================================================================
    with tab1:
        pred_sc = cur["dyn_score_pred7"]
        now_sc = cur["dyn_score_now"]
        active_sc = pred_sc if pd.notna(pred_sc) else now_sc
        active_tier = cur["dyn_tier_pred7"] if pd.notna(pred_sc) else cur["dyn_tier_now"]
        t_col = tier_color(active_tier)

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(
            "Composite Score (t→t+7)" if pd.notna(pred_sc) else "Real-Time Score (t)",
            f"{active_sc:.1f} / 100",
            delta=f"{active_sc - now_sc:+.1f} vs now" if pd.notna(pred_sc) else "pre-2021 history",
            delta_color="inverse",
        )
        with k2:
            st.markdown("**Decision Tier**")
            st.markdown(
                f'<span class="tier-badge" style="background-color:{t_col};">{active_tier}</span>',
                unsafe_allow_html=True,
            )
            st.caption(
                "Live tail projection" if bool(cur.get("is_live_tail_proj", False))
                else ("Out-of-sample Ridge" if pd.notna(pred_sc) else "Monitoring only")
            )
        k3.metric("Suez Canal R(t)", f"{cur[f'suez_R_fixed_{suf}']:.2f}", f"Shortfall S={cur[f'suez_S_{suf}']:.1f}")
        k4.metric("Bab el-Mandeb R(t)", f"{cur[f'bem_R_fixed_{suf}']:.2f}", f"Shortfall S={cur[f'bem_S_{suf}']:.1f}")
        k5.metric(
            f"EU Exposure Score (/{max_exp:.1f})",
            f"{cur['exposure_score_eu_weighted']:.2f}",
            delta=(
                f"t+7 Ridge: {cur['pred_eu_exposure_7d']:.2f}"
                if pd.notna(cur["pred_eu_exposure_7d"]) else "pre-2021"
            ),
            delta_color="off",
        )

        # Map + Decision Brief
        mcol, bcol = st.columns([2.2, 1.0])
        with mcol:
            fig_map = build_corridor_map(cur, series_choice)
            st.plotly_chart(fig_map, width="stretch")

        with bcol:
            st.subheader(f"Decision Brief ({cur['date'].strftime('%Y-%m-%d')})")
            if active_tier == "Normal / Low":
                rec = "Maintain standard Suez routing and baseline safety stock. Monitor carrier advisories."
            elif active_tier == "Elevated / Watch":
                rec = (
                    "Heightened monitoring: check 7-day momentum and Bab el-Mandeb container transit counts. "
                    f"Pre-stage Cape routing options; diversify only if freight premiums cross **+{default_be['p_star_C_vs_B_pct']:.1f}%** "
                    "(at base 4% freight share, 5% switching cost)."
                )
            elif active_tier == "High Stress":
                rec = (
                    "Operate **Strategy B (Cape Reroute + 95% Safety Stock)** as default under sustained freight premiums "
                    f"below **+{default_be['p_star_C_vs_B_pct']:.1f}%**. Escalate to **Strategy C (Hybrid Diversify)** if spot "
                    "rates spike above break-even."
                )
            else:
                rec = (
                    "Acute shock tier: evaluate immediate **Strategy C (30% East Asia Diversification)** alongside Cape "
                    f"rerouting if Europe freight premiums exceed **+{default_be['p_star_C_vs_B_pct']:.1f}%**."
                )

            st.markdown(f'<div class="decision-box">{rec}</div>', unsafe_allow_html=True)
            st.markdown("")
            st.markdown("**Effective Score Weights**")
            st.write(
                f"- Forecasted Shortfall: **{cur['ws_eff']*100:.0f}%**\n"
                f"- 7-Day Momentum: **{cur['wm_eff']*100:.0f}%**\n"
                f"- Cape Diversion: **{cur['wc_eff']*100:.0f}%**"
            )
            latest_row = scores_base.iloc[-1]
            st.caption(
                f"**Latest operational context ({latest_row['date'].strftime('%b %d, %Y')}):** "
                f"Suez container ratio (`{latest_row['suez_R_fixed_cont']:.2f}`) partially recovered "
                "relative to 2024–2025 lows while Bab el-Mandeb container calls "
                f"(`{latest_row['bem_R_fixed_cont']:.2f}`) stayed depressed and Cape container calls "
                f"(`{latest_row['cape_R_fixed_cont']:.2f}`) remained elevated. "
                "Check Tab 3 to adjust freight-premium and switching-cost assumptions."
            )

        # Time-series overview
        st.subheader("Daily Chokepoint Activity Ratios vs. Jan 2022–Oct 2023 Baseline (7-Day Moving Average)")
        ts_df = scores_dyn[scores_dyn["date"] >= "2022-01-01"]
        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(x=ts_df["date"], y=ts_df[f"suez_R_fixed_{suf}"], name="Suez Canal", line=dict(color="#1d4ed8", width=1.6)))
        fig_ts.add_trace(go.Scatter(x=ts_df["date"], y=ts_df[f"bem_R_fixed_{suf}"], name="Bab el-Mandeb", line=dict(color="#dc2626", width=1.6)))
        fig_ts.add_trace(go.Scatter(x=ts_df["date"], y=ts_df[f"cape_R_fixed_{suf}"], name="Cape of Good Hope", line=dict(color="#0f766e", width=1.5)))
        fig_ts.add_hline(y=1.0, line_dash="dot", line_color="#64748b", annotation_text="Pre-crisis baseline (1.0)")
        fig_ts.add_vline(x=pd.Timestamp("2023-12-18").timestamp() * 1000, line_dash="dash", line_color="#b91c1c", annotation_text="Dec 18, 2023 onset", annotation_position="top left")
        fig_ts.add_vline(x=cur["date"].timestamp() * 1000, line_dash="solid", line_color="#0f172a", line_width=1.4, annotation_text="Selected", annotation_position="bottom right")

        # Overlay latest live Ridge forward projection diamonds
        l_sub = live_fc[(live_fc["series"] == series_choice) & (live_fc["origin_date"] == max_dt.strftime("%Y-%m-%d"))]
        if not l_sub.empty:
            for cp, col_hex in [("suez", "#1d4ed8"), ("bem", "#dc2626"), ("cape", "#0f766e")]:
                p_cp = l_sub[l_sub["chokepoint"] == cp].sort_values("horizon_days")
                fig_ts.add_trace(
                    go.Scatter(
                        x=pd.to_datetime(p_cp["target_date"]),
                        y=p_cp["pred_ridge"],
                        mode="markers",
                        marker=dict(symbol="diamond", size=9, color=col_hex, line=dict(color="white", width=1)),
                        name=f"{cp.upper()} Ridge Forecast (t+7/t+14)",
                        showlegend=True,
                        hovertemplate=f"{cp.upper()} live forecast<br>Target: %{{x|%Y-%m-%d}}<br>R̂: %{{y:.3f}}<extra></extra>",
                    )
                )

        fig_ts.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="Activity Ratio R(t)", hovermode="x unified")
        st.plotly_chart(fig_ts, width="stretch")

    # =========================================================================
    # TAB 2: Predictive Risk Score
    # =========================================================================
    with tab2:
        st.subheader("Composite Predictive Red Sea Risk Score (0–100 — Descriptive Score, NOT Probability)")
        st.markdown(
            "Combines three normalized operational components using tunable sidebar weights "
            f"(currently **{cur['ws_eff']*100:.0f}%** forecasted shortfall / **{cur['wm_eff']*100:.0f}%** momentum / **{cur['wc_eff']*100:.0f}%** Cape diversion):"
        )
        st.latex(
            r"\text{RiskScore}_{t \to t+7} = w_S \cdot \hat{S}_{\text{RedSea}}(t+7) + w_M \cdot \operatorname{clip}\!\left(\frac{-\Delta R_7(t)}{0.25}\times 100,\,0,\,100\right) + w_D \cdot \operatorname{clip}\!\left(\frac{R_{\text{Cape}}(t)-1}{\text{span}}\times 100,\,0,\,100\right)"
        )

        # Component KPIs at selected date
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("1. Forecasted Shortfall Ŝ(t+7)", f"{cur['dyn_comp_sf_pred7']:.1f}/100" if pd.notna(cur["dyn_comp_sf_pred7"]) else "N/A", f"Weight: {cur['ws_eff']*100:.0f}%")
        c2.metric("2. 7-Day Momentum M(t)", f"{cur['dyn_comp_mom']:.1f}/100" if pd.notna(cur["dyn_comp_mom"]) else "N/A", f"ΔR7={cur['dyn_delta_r7']:+.3f}" if pd.notna(cur["dyn_delta_r7"]) else "")
        c3.metric("3. Cape Diversion D(t)", f"{cur['dyn_comp_cape']:.1f}/100", f"R_cape={cur[f'cape_R_fixed_{suf}']:.2f}")
        c4.metric(
            "Composite Score (t→t+7)",
            f"{cur['dyn_score_pred7']:.1f}/100" if pd.notna(cur["dyn_score_pred7"]) else f"{cur['dyn_score_now']:.1f}/100",
            cur["dyn_tier_pred7"] if pd.notna(cur["dyn_score_pred7"]) else cur["dyn_tier_now"],
            delta_color="off",
        )

        sc_plot = scores_dyn[scores_dyn["date"] >= "2022-01-01"].dropna(subset=["dyn_score_pred7"])
        fig_sc = go.Figure()
        for y0, y1, bg, lbl in [
            (0, 25, "rgba(22,163,74,0.10)", "Normal"),
            (25, 50, "rgba(202,138,4,0.11)", "Elevated"),
            (50, 75, "rgba(234,88,12,0.12)", "High Stress"),
            (75, 100, "rgba(220,38,38,0.14)", "Severe"),
        ]:
            fig_sc.add_hrect(y0=y0, y1=y1, fillcolor=bg, line_width=0, annotation_text=lbl, annotation_position="top left")
        fig_sc.add_trace(go.Scatter(x=sc_plot["date"], y=sc_plot["dyn_score_now"], name="Real-Time Score(t)", line=dict(color="#64748b", width=1.1)))
        fig_sc.add_trace(go.Scatter(x=sc_plot["date"], y=sc_plot["dyn_score_pred7"], name="Predictive Score(t→t+7, Ridge)", line=dict(color="#0f172a", width=1.9)))
        fig_sc.add_vline(x=cur["date"].timestamp() * 1000, line_dash="dash", line_color="#1d4ed8")
        fig_sc.update_layout(height=360, yaxis_range=[0, 100], yaxis_title="Risk Score (0–100)", margin=dict(l=10, r=10, t=20, b=10), hovermode="x unified")
        st.plotly_chart(fig_sc, width="stretch")

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("**Weighted Component Stackplot**")
            fig_st = go.Figure()
            fig_st.add_trace(go.Scatter(x=sc_plot["date"], y=cur["ws_eff"] * sc_plot["dyn_comp_sf_pred7"], stackgroup="one", name="Shortfall Ŝ(t+7)", line=dict(color="#2563eb")))
            fig_st.add_trace(go.Scatter(x=sc_plot["date"], y=cur["wm_eff"] * sc_plot["dyn_comp_mom"], stackgroup="one", name="7-Day Momentum", line=dict(color="#ea580c")))
            fig_st.add_trace(go.Scatter(x=sc_plot["date"], y=cur["wc_eff"] * sc_plot["dyn_comp_cape"], stackgroup="one", name="Cape Diversion", line=dict(color="#15803d")))
            fig_st.update_layout(height=320, yaxis_range=[0, 100], yaxis_title="Weighted Points", margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified")
            st.plotly_chart(fig_st, width="stretch")

        with col_r:
            st.markdown(f"**EU-Weighted HS 8708 Exposure Score (0–{max_exp:.2f}, Container × 25.58%)**")
            exp_df = scores_dyn[scores_dyn["date"] >= "2022-01-01"]
            fig_ex = go.Figure()
            fig_ex.add_trace(go.Scatter(x=exp_df["date"], y=exp_df["exposure_score_eu_weighted"], name="Realized Exposure(t)", line=dict(color="#0f172a", width=1.4)))
            fig_ex.add_trace(go.Scatter(x=exp_df["date"] + pd.Timedelta(days=7), y=exp_df["pred_eu_exposure_7d"], name="Predicted t+7 (at target date)", line=dict(color="#dc2626", width=1.3, dash="dash")))
            fig_ex.add_hline(y=max_exp, line_dash="dot", line_color="#64748b", annotation_text=f"Max {max_exp:.2f}")
            fig_ex.update_layout(height=320, yaxis_range=[0, max_exp + 2], yaxis_title="Exposure Score", margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified")
            st.plotly_chart(fig_ex, width="stretch")

        st.markdown("**Weight-Sensitivity Check Across 4 Market Regimes (Live Weights Included)**")
        sens_p = ROOT / "outputs" / "tables" / "risk_score_weight_sensitivity.csv"
        live_w_label = f"Live ({cur['ws_eff']*100:.0f}/{cur['wm_eff']*100:.0f}/{cur['wc_eff']*100:.0f})"
        regimes_live = [
            ("Pre-Crisis (2022–Oct 2023)", "2022-01-01", "2023-10-31"),
            ("Onset Shock (Dec 2023–Mar 2024)", "2023-12-01", "2024-03-31"),
            ("Sustained Diversion (Apr 2024–Dec 2025)", "2024-04-01", "2025-12-31"),
            (f"Late 2026 (Jul–{max_dt.strftime('%b %Y')})", "2026-07-01", max_dt.strftime("%Y-%m-%d")),
        ]
        live_rows = []
        sc_live = scores_dyn["dyn_score_pred7"]
        for rlabel, d0, d1 in regimes_live:
            m = (scores_dyn["date"] >= d0) & (scores_dyn["date"] <= d1) & sc_live.notna()
            if m.any():
                live_rows.append({
                    "weighting_scheme": live_w_label,
                    "regime": rlabel,
                    "mean_score": round(float(sc_live[m].mean()), 2),
                    "max_score": round(float(sc_live[m].max()), 2),
                    "pct_days_high_or_severe": round(float((sc_live[m] >= 50.0).mean() * 100.0), 1),
                })
        live_df = pd.DataFrame(live_rows)
        if sens_p.exists():
            sens_df = pd.read_csv(sens_p)
            sens_combined = pd.concat([live_df, sens_df], ignore_index=True)
            st.dataframe(sens_combined, width="stretch", hide_index=True)
        elif not live_df.empty:
            st.dataframe(live_df, width="stretch", hide_index=True)

        export_cols = [
            "date", f"suez_R_fixed_{suf}", f"bem_R_fixed_{suf}", f"cape_R_fixed_{suf}",
            "dyn_comp_sf_pred7", "dyn_comp_mom", "dyn_comp_cape",
            "dyn_score_now", "dyn_score_pred7", "dyn_tier_pred7",
            "exposure_score_eu_weighted", "pred_eu_exposure_7d", "is_live_tail_proj",
        ]
        st.download_button(
            "Download Custom Risk Score Series (CSV)",
            data=scores_dyn[export_cols].to_csv(index=False).encode("utf-8"),
            file_name="predictive_risk_scores_custom.csv",
            mime="text/csv",
            key="dl_scores",
        )

    # =========================================================================
    # TAB 3: Break-Even & Mitigation
    # =========================================================================
    with tab3:
        st.subheader("Mitigation Cost Scenarios & Closed-Form Break-Even Engine")

        with st.expander("Adjust Industrial Engineering Cost & Routing Parameters", expanded=True):
            pc1, pc2, pc3, pc4 = st.columns(4)
            v_eu = pc1.number_input("Annual EU Import Base (USD Mn)", 100.0, 10000.0, float(round(D["eu_usd_23"], 3)), 50.0, key="be_v")
            cv_val = pc1.number_input("Monthly Demand CV", 0.05, 0.80, float(round(D["cv_23"], 4)), 0.01, format="%.4f", key="be_cv")
            f0_pct = pc2.slider("Base Ocean Freight Share (% of cargo)", 1.0, 12.0, 4.0, 0.5, key="be_f0")
            d_days = pc2.slider("Added Cape Transit Days", 4, 24, 12, 1, key="be_d")
            h_pct = pc3.slider("Annual Holding Cost Rate (%)", 10.0, 35.0, 22.0, 1.0, key="be_h")
            z_opt = pc3.selectbox("Cycle Service Level (z)", [("90% (z=1.28)", 1.28), ("95% (z=1.645)", 1.645), ("99% (z=2.33)", 2.33)], index=1, format_func=lambda x: x[0], key="be_z")[1]
            alpha_pct = pc4.slider("Diversify Shift Fraction α (%)", 5.0, 80.0, 30.0, 5.0, key="be_alpha")
            s_pct = pc4.slider("Switching / Unit Cost Delta s (%)", 1.0, 15.0, 5.0, 0.25, key="be_s")

            sc1, sc2, sc3 = st.columns(3)
            wr_pct = sc1.slider("Red Sea War-Risk Insurance (% of value)", 0.1, 3.0, 0.75, 0.05, key="be_wr")
            ea_spill_pct = sc2.slider("Optional East Asia Freight Spillover (%)", 0.0, 100.0, 0.0, 5.0, key="be_ea", help="Default 0% matches baseline report. Non-zero values test what happens when East Asia ocean rates also rise.")
            active_prem_pct = sc3.slider("Inspect Scenario Freight Premium (%)", 0.0, 350.0, 32.5, 2.5, key="be_prem")

        p_obj = MitigationParams(
            annual_eu_usd_mn=v_eu,
            daily_cv=cv_val,
            base_freight_share=f0_pct / 100.0,
            holding_rate_annual=h_pct / 100.0,
            z_service=z_opt,
            added_days=float(d_days),
            diversify_shift_frac=alpha_pct / 100.0,
            switching_cost_pct=s_pct / 100.0,
            war_risk_pct=wr_pct / 100.0,
            ea_freight_spillover_pct=ea_spill_pct / 100.0,
        )
        be = breakeven_freight_premium(p_obj)
        cur_eval = evaluate_costs(active_prem_pct / 100.0, p_obj)
        s_star_pct = breakeven_switching_cost(active_prem_pct / 100.0, p_obj) * 100.0

        # Break-Even KPI Strip
        bk1, bk2, bk3, bk4 = st.columns(4)
        bk1.metric("Break-Even p* (C vs. B)", f"+{be['p_star_C_vs_B_pct']:.1f}%", f"${be['cost_at_C_vs_B_be_mn']:.1f}M/yr at crossover")
        bk2.metric("Break-Even p* (C vs. A)", f"+{be['p_star_C_vs_A_pct']:.1f}%", "vs. reroute-only (no buffer)")
        bk3.metric(f"Max Viable s* at +{active_prem_pct:.1f}%", f"{s_star_pct:.2f}%", f"vs. current s={s_pct:.2f}%")
        bk4.metric(
            f"Cheaper Resilient Option (+{active_prem_pct:.1f}%)",
            "B: Buffer" if cur_eval["B_buffer_total_mn"] <= cur_eval["C_diversify_total_mn"] else "C: Diversify",
            f"Saves ${abs(cur_eval['savings_C_over_B_mn']):.1f}M/yr",
        )

        # Crossover Curve + 2D Heatmap
        curve_df = cost_curve(p_obj, 0.0, 350.0, 351)
        p_star = be["p_star_C_vs_B_pct"]
        c_star = be["cost_at_C_vs_B_be_mn"]

        g1, g2 = st.columns([1.35, 1.0])
        with g1:
            fig_be = go.Figure()
            if 0 < p_star < 350:
                fig_be.add_vrect(x0=0, x1=p_star, fillcolor="rgba(254,243,199,0.45)", line_width=0, annotation_text="Buffer Zone (B)", annotation_position="top left")
                fig_be.add_vrect(x0=p_star, x1=350, fillcolor="rgba(220,252,231,0.45)", line_width=0, annotation_text="Diversify Zone (C)", annotation_position="top right")
            elif p_star <= 0:
                fig_be.add_vrect(x0=0, x1=350, fillcolor="rgba(220,252,231,0.45)", line_width=0)
            else:
                fig_be.add_vrect(x0=0, x1=350, fillcolor="rgba(254,243,199,0.45)", line_width=0)

            fig_be.add_trace(go.Scatter(x=curve_df["freight_prem_pct"], y=curve_df["suez_warrisk_usd_mn"], name=f"Suez + War-Risk ({wr_pct:.2f}%)", line=dict(color="#64748b", dash="dot", width=1.8)))
            fig_be.add_trace(go.Scatter(x=curve_df["freight_prem_pct"], y=curve_df["A_reroute_total_mn"], name="A. Cape Reroute Only", line=dict(color="#2563eb", dash="dash", width=1.8)))
            fig_be.add_trace(go.Scatter(x=curve_df["freight_prem_pct"], y=curve_df["B_buffer_total_mn"], name="B. Cape + Safety Stock", line=dict(color="#ea580c", width=2.6)))
            fig_be.add_trace(go.Scatter(x=curve_df["freight_prem_pct"], y=curve_df["C_diversify_total_mn"], name=f"C. {alpha_pct:.0f}% East Asia + {100-alpha_pct:.0f}% B", line=dict(color="#15803d", width=2.6)))

            if 0 <= p_star <= 350:
                fig_be.add_trace(
                    go.Scatter(
                        x=[p_star], y=[c_star], mode="markers+text",
                        marker=dict(size=12, color="#0f172a", line=dict(color="white", width=1.5)),
                        text=[f"p* = +{p_star:.1f}%<br>(${c_star:.1f}M)"],
                        textposition="bottom right",
                        name="Break-Even Crossover",
                    )
                )
            fig_be.add_vline(x=32.5, line_dash="dashdot", line_color="#475569", annotation_text="Sustained +32.5%", annotation_position="bottom right")
            fig_be.add_vline(x=339.0, line_dash="dashdot", line_color="#991b1b", annotation_text="Peak +339%", annotation_position="bottom left")
            fig_be.add_vline(x=active_prem_pct, line_color="#1d4ed8", line_width=2.0, annotation_text=f"Selected +{active_prem_pct:.1f}%", annotation_position="top left")
            fig_be.update_layout(
                height=420,
                xaxis_title="Europe-Route Freight-Rate Premium (%)",
                yaxis_title="Annual Incremental Cost (USD Mn)",
                margin=dict(l=10, r=10, t=25, b=10),
                hovermode="x unified",
            )
            st.plotly_chart(fig_be, width="stretch")

        with g2:
            grid2d = breakeven_grid_2d(p_obj)
            fig_hm = go.Figure(
                data=go.Heatmap(
                    z=grid2d.values,
                    x=list(grid2d.columns),
                    y=list(grid2d.index),
                    colorscale="YlGnBu",
                    text=[[f"{v:.0f}%" for v in row_v] for row_v in grid2d.values],
                    texttemplate="%{text}",
                    colorbar=dict(title="p* (%)"),
                    hovertemplate="Freight Share: %{x}<br>Switch Cost s: %{y}<br>Break-Even p*: %{z:.1f}%<extra></extra>",
                )
            )
            fig_hm.update_layout(
                height=420,
                title=dict(text="Break-Even p* (%) Matrix: Switch Cost vs. Freight Share", font=dict(size=13)),
                xaxis_title="Base Freight Share (% of Cargo Value)",
                yaxis_title="Annualized Switching Cost s (%)",
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_hm, width="stretch")

        # Closed-Form Formula Explanation
        st.latex(
            r"p^*_{\text{C vs. B}} = \frac{1}{f_0}\left(s + f_{\text{EA}} p_{\text{EA}} - \frac{d \cdot h}{365} - \frac{z \cdot \mathrm{CV} \cdot \sqrt{d} \cdot h}{365}\right)"
        )
        st.caption(
            "**Analytical insight:** Under constant per-dollar switching cost *s*, both annual import value *V* and shift "
            "fraction *α* cancel algebraically from *p\\** — shifting 1% or 50% crosses over at the exact same freight premium, "
            "while *α* linearly scales the total USD Mn savings or penalty past *p\\**. "
            "*(Conservative caveat: monthly CV proxies daily demand SD and East Asia lead-time risk is omitted unless tested via spillover slider.)*"
        )

        # Headline table for Selected + Sustained + Peak
        rows_tbl = []
        for lbl, fp in [(f"Selected (+{active_prem_pct:.1f}%)", active_prem_pct / 100.0), ("Sustained (+32.5%)", 0.325), ("Peak (+339%)", 3.39)]:
            ev = evaluate_costs(fp, p_obj)
            rows_tbl.append({
                "Regime": lbl,
                "Suez + War-Risk ($M)": round(ev["suez_warrisk_usd_mn"], 2),
                "A. Cape Reroute ($M)": round(ev["A_reroute_total_mn"], 2),
                "B. Cape + Buffer ($M)": round(ev["B_buffer_total_mn"], 2),
                "C. Hybrid Diversify ($M)": round(ev["C_diversify_total_mn"], 2),
                "Savings C vs B ($M)": round(ev["savings_C_over_B_mn"], 2),
                "Better Resilient Option": ev["best_resilient_strategy"],
            })
        st.dataframe(pd.DataFrame(rows_tbl), width="stretch", hide_index=True)

        st.download_button(
            "Download Cost Curve CSV (+0% to +350%)",
            data=curve_df.to_csv(index=False).encode("utf-8"),
            file_name="breakeven_cost_curve.csv",
            mime="text/csv",
            key="dl_be",
        )

        # Historical Drewry WCI Validation (dynamic against live p*)
        st.divider()
        st.markdown("### Historical Drewry WCI Validation (Dec 2023 – Dec 2026)")
        wci_tl = D["wci_tl"]
        if wci_tl.empty:
            st.warning(
                "Historical WCI timeline (`outputs/tables/wci_breakeven_timeline.csv`) not found. "
                "Run `python code/wci_breakeven_history.py` to generate it."
            )
        else:
            p_star_dec = be["p_star_C_vs_B_dec"]
            p_star_pct = be["p_star_C_vs_B_pct"]

            # Null-safe denominators: exclude missing weekly quotes rather than counting NaN as False
            wci_valid_mask = wci_tl["p_wci"].notna()
            rtm_valid_mask = wci_tl["p_sha_rtm"].notna()
            n_wci = int(wci_valid_mask.sum())
            n_rtm = int(rtm_valid_mask.sum())
            above_wci_mask = wci_valid_mask & (wci_tl["p_wci"] >= p_star_dec)
            above_rtm_mask = rtm_valid_mask & (wci_tl["p_sha_rtm"] >= p_star_dec)
            k_wci = int(above_wci_mask.sum())
            k_rtm = int(above_rtm_mask.sum())
            pct_wci_win = (k_wci / n_wci * 100.0) if n_wci > 0 else float("nan")
            pct_rtm_win = (k_rtm / n_rtm * 100.0) if n_rtm > 0 else float("nan")

            wci_prems_pct = wci_tl.loc[wci_valid_mask, "p_wci"] * 100.0
            rtm_prems_pct = wci_tl.loc[rtm_valid_mask, "p_sha_rtm"] * 100.0

            wk1, wk2, wk3, wk4 = st.columns(4)
            wk1.metric(
                "WCI Composite: Diversification (C) Wins",
                f"{pct_wci_win:.1f}%",
                f"{k_wci} / {n_wci} valid weeks",
                delta_color="off",
            )
            wk2.metric(
                "Shanghai–Rotterdam: Diversification (C) Wins",
                f"{pct_rtm_win:.1f}%",
                f"{k_rtm} / {n_rtm} valid weeks",
                delta_color="off",
            )
            wk3.metric(
                "WCI Composite Median / P75 / Peak",
                f"{wci_prems_pct.median():+.1f}%",
                f"P75 {wci_prems_pct.quantile(0.75):+.1f}% · Peak {wci_prems_pct.max():+.1f}%",
                delta_color="off",
            )
            wk4.metric(
                "Shanghai–Rotterdam Median / P75 / Peak",
                f"{rtm_prems_pct.median():+.1f}%",
                f"P75 {rtm_prems_pct.quantile(0.75):+.1f}% · Peak {rtm_prems_pct.max():+.1f}%",
                delta_color="off",
            )

            # Live timeline chart with clean hrect shading above p*
            y_max = max(
                float(wci_prems_pct.max()),
                float(rtm_prems_pct.max()),
                float(p_star_pct),
            ) * 1.08
            y_min = min(float(wci_prems_pct.min()), float(rtm_prems_pct.min()), 0.0) - 10.0

            fig_wci = go.Figure()
            if p_star_pct < y_max:
                fig_wci.add_hrect(
                    y0=p_star_pct,
                    y1=y_max,
                    fillcolor="rgba(22,163,74,0.12)",
                    line_width=0,
                    annotation_text="Diversification Zone (p(t) ≥ p*)",
                    annotation_position="top right",
                )
            fig_wci.add_trace(
                go.Scatter(
                    x=wci_tl["date"],
                    y=wci_tl["p_wci"] * 100.0,
                    name="WCI Composite Premium (% vs. Jan–Oct 2023)",
                    line=dict(color="#1d4ed8", width=1.9),
                    connectgaps=False,
                    hovertemplate="WCI Composite<br>%{x|%Y-%m-%d}: %{y:+.1f}%<extra></extra>",
                )
            )
            fig_wci.add_trace(
                go.Scatter(
                    x=wci_tl["date"],
                    y=wci_tl["p_sha_rtm"] * 100.0,
                    name="Shanghai–Rotterdam Premium (% vs. Jan–Oct 2023)",
                    line=dict(color="#dc2626", width=1.9),
                    connectgaps=False,
                    hovertemplate="Shanghai–Rotterdam<br>%{x|%Y-%m-%d}: %{y:+.1f}%<extra></extra>",
                )
            )
            fig_wci.add_hline(
                y=p_star_pct,
                line_dash="dash",
                line_color="#0f172a",
                line_width=2.0,
                annotation_text=f"Live Break-Even p* = +{p_star_pct:.1f}%",
                annotation_position="top left",
            )
            fig_wci.add_hline(
                y=32.5,
                line_dash="dot",
                line_color="#64748b",
                line_width=1.0,
                annotation_text="Ref: +32.5%",
                annotation_position="bottom right",
            )
            fig_wci.add_hline(
                y=339.0,
                line_dash="dot",
                line_color="#991b1b",
                line_width=1.0,
                annotation_text="Ref: +339%",
                annotation_position="bottom left",
            )
            fig_wci.update_layout(
                height=390,
                yaxis_range=[y_min, y_max],
                xaxis_title="Week",
                yaxis_title="Freight-Rate Premium vs. Jan–Oct 2023 Mean (%)",
                margin=dict(l=10, r=10, t=25, b=10),
                hovermode="x unified",
            )
            st.plotly_chart(fig_wci, width="stretch")

            st.caption(
                "*Proxy note:* Drewry World Container Index (WCI) Composite and Shanghai–Rotterdam spot rates "
                "are used as container spot-rate proxies for Suez-routed Europe–India lanes. "
                "Baseline = Jan–Oct 2023 mean; missing weekly quotes are excluded from denominators. "
                "Any ex-post minimum cost across weeks (`min(C_B, C_C)`) represents an **ex-post lower bound**, "
                "because real supply chains cannot switch back and forth costlessly every week."
            )

    # =========================================================================
    # TAB 4: Walk-Forward Forecast Benchmark
    # =========================================================================
    with tab4:
        st.subheader("Purged Walk-Forward Forecast Benchmark (2021–2026 Out-of-Sample)")
        st.caption(
            "Expanding-window quarterly refits with purge gap = horizon *h* days (prevents target-overlap leakage). "
            "Supervised binary onset classification is deliberately excluded because only ~2–3 independent disruption episodes exist."
        )

        fc1, fc2, fc3 = st.columns(3)
        bm_series = fc1.selectbox("Series", ["total", "container"], format_func=lambda x: "Total Vessels" if x == "total" else "Container Ships", key="bm_ser")
        bm_cp = fc2.selectbox("Chokepoint", ["suez", "bem", "cape"], format_func=lambda x: {"suez": "Suez Canal", "bem": "Bab el-Mandeb", "cape": "Cape of Good Hope"}[x], key="bm_cp")
        bm_h = fc3.selectbox("Horizon (Days Ahead)", [7, 14], key="bm_h")

        sub_p = pred_wf[(pred_wf["series"] == bm_series) & (pred_wf["chokepoint"] == bm_cp) & (pred_wf["horizon_days"] == bm_h)].sort_values("date")
        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(x=sub_p["date"], y=sub_p["y_actual"], name=f"Actual R(t+{bm_h})", line=dict(color="#0f172a", width=1.6)))
        fig_fc.add_trace(go.Scatter(x=sub_p["date"], y=sub_p["y_pred_persist"], name="Persistence Baseline", line=dict(color="#64748b", width=1.1, dash="dash")))
        fig_fc.add_trace(go.Scatter(x=sub_p["date"], y=sub_p["y_pred_ridge"], name="Ridge (alpha=10)", line=dict(color="#2563eb", width=1.3)))
        if bm_series == "total" and sub_p["y_pred_rf"].notna().any():
            fig_fc.add_trace(go.Scatter(x=sub_p["date"], y=sub_p["y_pred_rf"], name="RandomForest (d=6)", line=dict(color="#ea580c", width=1.0), opacity=0.75))
        fig_fc.update_layout(
            height=400,
            xaxis_range=["2023-06-01", max_dt.strftime("%Y-%m-%d")],
            yaxis_title=f"Activity Ratio R(t+{bm_h})",
            margin=dict(l=10, r=10, t=20, b=10),
            hovermode="x unified",
        )
        st.plotly_chart(fig_fc, width="stretch")

        mcol1, mcol2 = st.columns(2)
        with mcol1:
            st.markdown("**Total Vessels Benchmark Metrics (All Chokepoints)**")
            st.dataframe(D["bm_tot"], width="stretch", hide_index=True)
        with mcol2:
            st.markdown("**Container Ships Benchmark Metrics (EU Exposure Input)**")
            st.dataframe(D["bm_cnt"], width="stretch", hide_index=True)

        st.markdown(f"**Live Forward Projections from {max_dt.strftime('%Y-%m-%d')} (Trained on Realized Data ≤ {max_dt.strftime('%Y-%m-%d')})**")
        live_latest_only = live_fc[live_fc["origin_date"] == max_dt.strftime("%Y-%m-%d")].sort_values(["series", "chokepoint", "horizon_days"])
        st.dataframe(live_latest_only, width="stretch", hide_index=True)

    # =========================================================================
    # TAB 5: Phase 1 Trade Impact (ITS) & Data Audit
    # =========================================================================
    with tab5:
        st.subheader("Phase 1 Trade Impact — Interrupted Time Series (DGCIS HS 8708, 2019–2026)")
        mls = D["mls"]
        hs_codes = ["ALL_HS8708"] + [str(c) for c in sorted(mls["hs8"].unique())]

        ic1, ic2 = st.columns(2)
        sel_hs = ic1.selectbox("HS-8 Line Series", hs_codes, key="its_hs")
        sel_metric = ic2.selectbox("Metric", ["europe_share_usd_pct", "europe_share_qty_pct", "log_germany_china_qty", "europe_usd_mn"], key="its_met")

        if sel_hs == "ALL_HS8708":
            hs_all = mls[mls["hs8"].between(87080000, 87089999)]
            sub_u = hs_all.groupby(["month", "group"], as_index=False)[["usd_mn"]].sum()
            # Exclude 87082100 from qty aggregate to match code/its_analysis.py (Apr 2021 unit-basis break)
            sub_q = hs_all[hs_all["hs8"] != 87082100].groupby(["month", "group"], as_index=False)[["qty"]].sum()
            sub_m = sub_u.merge(sub_q, on=["month", "group"], how="left")
            if sel_metric in ("europe_share_qty_pct", "log_germany_china_qty"):
                st.caption("Quantity-based `ALL_HS8708` excludes `87082100` (Apr 2021 unit-basis break) to match `code/its_analysis.py`.")
        else:
            if sel_hs == "87082100":
                st.warning("**Data Audit Flag (`87082100`):** Quantity unit basis broke around April 2021 (NOS vs kg jump). Use value-based metrics only.")
            elif sel_hs == "84099941":
                st.warning("**Data Audit Flag (`84099941`):** Excluded from core HS 8708 aggregate; China sourcing jumped ~2.7x in Aug 2023 (pre-Red Sea).")
            sub_m = mls[mls["hs8"] == int(sel_hs)].groupby(["month", "group"], as_index=False)[["usd_mn", "qty"]].sum()

        piv_u = sub_m.pivot(index="month", columns="group", values="usd_mn").sort_index()
        piv_q = sub_m.pivot(index="month", columns="group", values="qty").sort_index()

        if sel_metric == "europe_share_usd_pct":
            y_ser = piv_u["Europe"] / piv_u["World"] * 100.0
            y_lbl = "Europe Share of World Imports (% USD)"
        elif sel_metric == "europe_share_qty_pct":
            y_ser = piv_q["Europe"] / piv_q["World"] * 100.0
            y_lbl = "Europe Share of World Imports (% Qty)"
        elif sel_metric == "log_germany_china_qty":
            y_ser = np.log(piv_q["Germany"].replace(0, np.nan) / piv_q["China"].replace(0, np.nan))
            y_lbl = "log(Germany / China Quantity)"
        else:
            y_ser = piv_u["Europe"]
            y_lbl = "Europe Monthly Imports (USD Mn)"

        fig_its = go.Figure()
        fig_its.add_trace(go.Scatter(x=y_ser.index, y=y_ser.values, mode="lines+markers", marker=dict(size=4), line=dict(color="#1d4ed8", width=1.8), name=sel_hs))
        fig_its.add_vline(x=pd.Timestamp("2024-01-01").timestamp() * 1000, line_dash="dash", line_color="#dc2626", annotation_text="Jan 2024 Break", annotation_position="top left")
        fig_its.update_layout(height=360, yaxis_title=y_lbl, margin=dict(l=10, r=10, t=20, b=10), hovermode="x unified")
        st.plotly_chart(fig_its, width="stretch")

        st.markdown("**Primary & Secondary ITS Results (with Empirical Placebo Ranks, n=21)**")
        st.dataframe(D["its_res"], width="stretch", hide_index=True)

        t1, t2 = st.columns(2)
        with t1:
            st.markdown("**Transient Shock Window (Jan–Mar 2024)**")
            st.dataframe(D["its_trans"], width="stretch", hide_index=True)
            st.markdown("**Same-Season January Comparison (2020–2026)**")
            st.dataframe(D["its_ss"], width="stretch", hide_index=True)
        with t2:
            st.markdown("**6-Specification Sensitivity Table**")
            st.dataframe(D["its_sens"], width="stretch", hide_index=True)

        st.markdown(
            "**Data-Quality Audit Log**\n"
            "- **Japan Jan 2024 (`87085000`):** 54× volume spike (`~1,226t` vs `23t` median) distorted global denominator; Europe vs. World excluding Japan handled in sensitivity checks.\n"
            "- **`87082100` (Apr 2021):** Reporting unit-basis discontinuity in DGCIS quantity column.\n"
            "- **`84099941` (Aug 2023):** China sourcing step (~2.7× jump) preceded Red Sea attacks; treated as non-core control check.\n"
            "- **IMF PortWatch `capacity_*`:** Measured in metric tonnes (MT), **not** TEUs; used alongside vessel counts.\n"
            "- **Late-2026 Market Context (Dec 2026):** Select major carriers resumed partial Suez transits in late 2026 (first-half Dec 2026 canal transits up YoY), causing short-term European port bunching even as Bab el-Mandeb container counts in PortWatch remained below pre-crisis norms as of Dec 20, 2026."
        )


if __name__ == "__main__":
    main()
