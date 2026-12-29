#!/usr/bin/env python3
"""Build the Composite Predictive Risk Score (0-100) and Predictive EU Exposure Score.

IMPORTANT FRAMING:
All outputs are descriptive composite SCORES (0-100 or 0-25.58), NOT calibrated
probabilities of disruption onset. Because only ~2-3 independent disruption onsets
exist in the 2019-2026 PortWatch record, supervised onset probabilities cannot be
validly trained or evaluated.

Formula (tunable weights; default 55% / 20% / 25%):
  1. Forecasted Red Sea Shortfall (55%): 0.5 * (S_hat_suez(t+7) + S_hat_bem(t+7))
     using out-of-sample purged walk-forward Ridge(alpha=10) predictions.
  2. Deterioration Momentum (20%): clip((-Delta_R7_mean / 0.25) * 100, 0, 100),
     flagging rapid 7-day drops before levels fully collapse (e.g., Dec 2023).
  3. Cape Diversion Pressure (25%): clip((R_cape(t) - 1.0) * 100, 0, 100),
     confirming active physical rerouting around Southern Africa.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_W_SHORTFALL = 0.55
DEFAULT_W_MOMENTUM = 0.20
DEFAULT_W_CAPE = 0.25


def assign_tier(score: float) -> str:
    if pd.isna(score):
        return "Insufficient History"
    if score < 25.0:
        return "Normal / Low"
    if score < 50.0:
        return "Elevated / Watch"
    if score < 75.0:
        return "High Stress"
    return "Severe / Acute Shock"


def compute_scores(
    pw: pd.DataFrame,
    pred_wf: pd.DataFrame,
    eu_share_2023: float,
    w_shortfall: float = DEFAULT_W_SHORTFALL,
    w_momentum: float = DEFAULT_W_MOMENTUM,
    w_cape: float = DEFAULT_W_CAPE,
    series: str = "total",
) -> pd.DataFrame:
    """Compute both monitoring (real-time t) and predictive (t->t+7) composite scores."""
    total_w = w_shortfall + w_momentum + w_cape
    ws, wm, wc = w_shortfall / total_w, w_momentum / total_w, w_cape / total_w

    df = pw.sort_values("date").reset_index(drop=True).copy()
    suf = "total" if series == "total" else "cont"

    # Real-time monitoring components
    suez_r = df[f"suez_R_fixed_{suf}"]
    bem_r = df[f"bem_R_fixed_{suf}"]
    cape_r = df[f"cape_R_fixed_{suf}"]

    df["comp_shortfall_now"] = 0.5 * (
        np.clip((1.0 - suez_r) * 100.0, 0.0, 100.0)
        + np.clip((1.0 - bem_r) * 100.0, 0.0, 100.0)
    )
    delta_r7_mean = 0.5 * ((suez_r - suez_r.shift(7)) + (bem_r - bem_r.shift(7)))
    df["delta_r7_redsea_mean"] = delta_r7_mean
    df["comp_momentum_7d"] = np.clip((-delta_r7_mean / 0.25) * 100.0, 0.0, 100.0)
    # Normalize Cape diversion: 1.0 -> 0, 2.0 (doubled) -> 100 (for container, 2.5 -> 100 so scale doesn't pin early)
    cape_span = 1.0 if series == "total" else 1.5
    df["comp_cape_diversion"] = np.clip(((cape_r - 1.0) / cape_span) * 100.0, 0.0, 100.0)

    df["risk_score_now"] = (
        ws * df["comp_shortfall_now"]
        + wm * df["comp_momentum_7d"]
        + wc * df["comp_cape_diversion"]
    )
    df["tier_now"] = df["risk_score_now"].apply(assign_tier)

    # Merge out-of-sample walk-forward Ridge h=7 predictions (for t >= 2021-01-01)
    p7 = pred_wf[(pred_wf["series"] == series) & (pred_wf["horizon_days"] == 7)]
    s_pred = p7[p7["chokepoint"] == "suez"][["date", "y_pred_ridge"]].rename(
        columns={"y_pred_ridge": f"suez_R_pred7_{suf}"}
    )
    b_pred = p7[p7["chokepoint"] == "bem"][["date", "y_pred_ridge"]].rename(
        columns={"y_pred_ridge": f"bem_R_pred7_{suf}"}
    )
    df = df.merge(s_pred, on="date", how="left").merge(b_pred, on="date", how="left")

    df["comp_shortfall_pred7"] = 0.5 * (
        np.clip((1.0 - df[f"suez_R_pred7_{suf}"]) * 100.0, 0.0, 100.0)
        + np.clip((1.0 - df[f"bem_R_pred7_{suf}"]) * 100.0, 0.0, 100.0)
    )
    df["risk_score_pred_7d"] = (
        ws * df["comp_shortfall_pred7"]
        + wm * df["comp_momentum_7d"]
        + wc * df["comp_cape_diversion"]
    )
    df["tier_pred_7d"] = df["risk_score_pred_7d"].apply(assign_tier)

    # EU-weighted container exposure score (0 to 25.58 scale, score NOT probability)
    c7 = pred_wf[(pred_wf["series"] == "container") & (pred_wf["horizon_days"] == 7)]
    sc_p = c7[c7["chokepoint"] == "suez"][["date", "y_pred_ridge"]].rename(
        columns={"y_pred_ridge": "suez_cont_R_pred7"}
    )
    bc_p = c7[c7["chokepoint"] == "bem"][["date", "y_pred_ridge"]].rename(
        columns={"y_pred_ridge": "bem_cont_R_pred7"}
    )
    df = df.merge(sc_p, on="date", how="left").merge(bc_p, on="date", how="left")
    df["redsea_S_cont_pred7"] = 0.5 * (
        np.clip((1.0 - df["suez_cont_R_pred7"]) * 100.0, 0.0, 100.0)
        + np.clip((1.0 - df["bem_cont_R_pred7"]) * 100.0, 0.0, 100.0)
    )
    df["pred_eu_exposure_7d"] = df["redsea_S_cont_pred7"] * eu_share_2023
    return df


def main():
    pw = pd.read_csv(ROOT / "data" / "processed" / "portwatch_daily_indicators.csv")
    pw["date"] = pd.to_datetime(pw["date"])
    pred_wf = pd.read_csv(ROOT / "outputs" / "tables" / "forecast_predictions_walkforward.csv")
    pred_wf["date"] = pd.to_datetime(pred_wf["date"])

    # Compute exact 2023 EU share from monthly_line_series
    L = pd.read_csv(ROOT / "data" / "processed" / "monthly_line_series.csv")
    L["month"] = pd.to_datetime(L["month"])
    hs23 = L[(L["hs8"].between(87080000, 87089999)) & (L["month"].dt.year == 2023)]
    eu_share_23 = float(
        hs23[hs23["group"] == "Europe"]["usd_mn"].sum()
        / hs23[hs23["group"] == "World"]["usd_mn"].sum()
    )

    scores = compute_scores(pw, pred_wf, eu_share_23, series="total")

    # Fill tail live forward projections (origin dates whose t+7 > latest observed date)
    scores["is_live_tail_proj"] = False
    live_p = ROOT / "outputs" / "tables" / "forecast_live_latest.csv"
    if live_p.exists():
        live_df = pd.read_csv(live_p)
        live7 = live_df[live_df["horizon_days"] == 7]
        for origin in sorted(live7["origin_date"].unique()):
            mask = scores["date"].dt.strftime("%Y-%m-%d") == origin
            if not mask.any():
                continue
            idx = scores.index[mask][0]
            sub_l = live7[live7["origin_date"] == origin]
            s_tot = sub_l[(sub_l["series"] == "total") & (sub_l["chokepoint"] == "suez")]["pred_ridge"].values
            b_tot = sub_l[(sub_l["series"] == "total") & (sub_l["chokepoint"] == "bem")]["pred_ridge"].values
            s_cnt = sub_l[(sub_l["series"] == "container") & (sub_l["chokepoint"] == "suez")]["pred_ridge"].values
            b_cnt = sub_l[(sub_l["series"] == "container") & (sub_l["chokepoint"] == "bem")]["pred_ridge"].values
            if len(s_tot) and len(b_tot):
                scores.loc[idx, "suez_R_pred7_total"] = s_tot[0]
                scores.loc[idx, "bem_R_pred7_total"] = b_tot[0]
                sf7 = 0.5 * (np.clip((1 - s_tot[0]) * 100, 0, 100) + np.clip((1 - b_tot[0]) * 100, 0, 100))
                scores.loc[idx, "comp_shortfall_pred7"] = sf7
                scores.loc[idx, "risk_score_pred_7d"] = (
                    DEFAULT_W_SHORTFALL * sf7
                    + DEFAULT_W_MOMENTUM * scores.loc[idx, "comp_momentum_7d"]
                    + DEFAULT_W_CAPE * scores.loc[idx, "comp_cape_diversion"]
                )
                scores.loc[idx, "tier_pred_7d"] = assign_tier(scores.loc[idx, "risk_score_pred_7d"])
                scores.loc[idx, "is_live_tail_proj"] = True
            if len(s_cnt) and len(b_cnt):
                scores.loc[idx, "suez_cont_R_pred7"] = s_cnt[0]
                scores.loc[idx, "bem_cont_R_pred7"] = b_cnt[0]
                sf7_c = 0.5 * (np.clip((1 - s_cnt[0]) * 100, 0, 100) + np.clip((1 - b_cnt[0]) * 100, 0, 100))
                scores.loc[idx, "redsea_S_cont_pred7"] = sf7_c
                scores.loc[idx, "pred_eu_exposure_7d"] = sf7_c * eu_share_23

    tab_dir = ROOT / "outputs" / "tables"
    fig_dir = ROOT / "outputs" / "figures"
    scores.to_csv(tab_dir / "predictive_risk_scores.csv", index=False)

    # Weight sensitivity across 4 distinct market regimes
    regimes = [
        ("Pre-Crisis (2022–Oct 2023)", "2022-01-01", "2023-10-31"),
        ("Onset Shock (Dec 2023–Mar 2024)", "2023-12-01", "2024-03-31"),
        ("Sustained Diversion (Apr 2024–Dec 2025)", "2024-04-01", "2025-12-31"),
        ("Late 2026 (Jul–Dec 2026)", "2026-07-01", "2026-12-20"),
    ]
    weight_sets = [
        ("Default (55/20/25)", 0.55, 0.20, 0.25),
        ("Equal (33/33/33)", 1 / 3, 1 / 3, 1 / 3),
        ("Shortfall-Heavy (70/10/20)", 0.70, 0.10, 0.20),
        ("Momentum-Heavy (40/40/20)", 0.40, 0.40, 0.20),
    ]
    sens_rows = []
    for wlabel, ws, wm, wc in weight_sets:
        sc_w = scores["comp_shortfall_pred7"] * ws + scores["comp_momentum_7d"] * wm + scores["comp_cape_diversion"] * wc
        for rlabel, d0, d1 in regimes:
            m = (scores["date"] >= d0) & (scores["date"] <= d1) & sc_w.notna()
            sens_rows.append({
                "weighting_scheme": wlabel,
                "regime": rlabel,
                "mean_score": round(float(sc_w[m].mean()), 2),
                "max_score": round(float(sc_w[m].max()), 2),
                "pct_days_high_or_severe": round(float((sc_w[m] >= 50.0).mean() * 100.0), 1),
            })
    pd.DataFrame(sens_rows).to_csv(tab_dir / "risk_score_weight_sensitivity.csv", index=False)

    # 3-panel visualization
    sub = scores[scores["date"] >= "2022-01-01"].copy()
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.2), sharex=True)

    # Panel 1: Composite Predictive Risk Score with Tier Bands
    ax = axes[0]
    ax.axhspan(0, 25, color="#e6f4ea", alpha=0.7, label="Normal (0–25)")
    ax.axhspan(25, 50, color="#fef7e0", alpha=0.7, label="Elevated (25–50)")
    ax.axhspan(50, 75, color="#fce8e6", alpha=0.7, label="High Stress (50–75)")
    ax.axhspan(75, 100, color="#f6c7c2", alpha=0.7, label="Severe (75–100)")
    ax.plot(sub["date"], sub["risk_score_now"], color="#6c757d", lw=1.0, alpha=0.8, label="Real-Time Score(t)")
    ax.plot(sub["date"], sub["risk_score_pred_7d"], color="#1a365d", lw=1.5, label="Predictive Score(t→t+7, Ridge)")
    ax.set_ylabel("Risk Score (0–100)")
    ax.set_ylim(0, 100)
    ax.set_title("Composite Predictive Red Sea Risk Score (Descriptive Score, NOT Probability)", fontweight="bold")
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 2: Weighted Components of Predictive Score
    ax = axes[1]
    sub_sp = sub.dropna(subset=["comp_shortfall_pred7", "comp_momentum_7d", "comp_cape_diversion"])
    c1 = DEFAULT_W_SHORTFALL * sub_sp["comp_shortfall_pred7"]
    c2 = DEFAULT_W_MOMENTUM * sub_sp["comp_momentum_7d"]
    c3 = DEFAULT_W_CAPE * sub_sp["comp_cape_diversion"]
    ax.stackplot(
        sub_sp["date"], c1, c2, c3,
        labels=["Forecasted Shortfall (55%)", "7-Day Momentum (20%)", "Cape Diversion (25%)"],
        colors=["#2b6cb0", "#dd6b20", "#2f855a"], alpha=0.85,
    )
    ax.set_ylabel("Weighted Points")
    ax.set_ylim(0, 100)
    ax.set_title("Predictive Risk Score Component Decomposition", fontweight="bold")
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 3: Realized vs Predicted EU-Weighted Exposure Score (0–25.58)
    ax = axes[2]
    ax.plot(sub["date"], sub["exposure_score_eu_weighted"], color="#111827", lw=1.1, label="Realized EU Exposure Score(t)")
    ax.plot(sub["date"] + pd.Timedelta(days=7), sub["pred_eu_exposure_7d"], color="#c53030", lw=1.1, ls="--", label="Predicted EU Exposure Score(t+7, Ridge, plotted at target date)")
    ax.axhline(eu_share_23 * 100, color="#999999", ls=":", lw=1.0, label=f"Theoretical Max ({eu_share_23*100:.2f})")
    ax.set_ylabel("Exposure Score (0–25.6)")
    ax.set_ylim(0, eu_share_23 * 100 + 2)
    ax.set_title("EU-Weighted HS 8708 Exposure Score (Container Ships × 25.58% Europe Value Share)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(fig_dir / "predictive_risk_score.png", dpi=140)
    plt.close(fig)

    latest = scores.iloc[-1]
    print(f"Saved predictive_risk_scores.csv ({len(scores)} rows) & predictive_risk_score.png")
    print(f"Latest ({latest['date'].date()}):")
    print(f"  Real-time Composite Score: {latest['risk_score_now']:.2f}/100 ({latest['tier_now']})")
    print(f"  Predictive Score (t->t+7): {latest['risk_score_pred_7d']:.2f}/100 ({latest['tier_pred_7d']})")
    print(f"  Realized EU Exposure:      {latest['exposure_score_eu_weighted']:.2f}/{eu_share_23*100:.2f}")
    print(f"  Predicted EU Exp (t+7):    {latest['pred_eu_exposure_7d']:.2f}/{eu_share_23*100:.2f}")


if __name__ == "__main__":
    main()
