#!/usr/bin/env python3
"""Mitigation scenario and break-even runner using `breakeven_core.py`."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from breakeven_core import (
    MitigationParams,
    load_hs8708_2023_baseline,
    evaluate_costs,
    breakeven_freight_premium,
    breakeven_switching_cost,
    cost_curve,
    breakeven_grid_2d,
)
from wci_breakeven_history import build_wci_timeline


def main():
    mls_path = ROOT / "data" / "processed" / "monthly_line_series.csv"
    annual_eu, annual_world, eu_share, cv = load_hs8708_2023_baseline(mls_path)
    p = MitigationParams(annual_eu_usd_mn=annual_eu, daily_cv=cv)

    tab_dir = ROOT / "outputs" / "tables"
    fig_dir = ROOT / "outputs" / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Two headline regimes
    r_sus = evaluate_costs(0.325, p)
    r_pk = evaluate_costs(3.39, p)
    scen_df = pd.DataFrame([
        dict(regime="Sustained / New-Normal (+32.5%, midpoint of 25-40%)",
             added_days=p.added_days, holding_rate_pct=p.holding_rate_annual * 100,
             z_service=p.z_service, annual_eu_usd_mn=annual_eu, **r_sus),
        dict(regime="Peak Shock (+339% spot rate)",
             added_days=p.added_days, holding_rate_pct=p.holding_rate_annual * 100,
             z_service=p.z_service, annual_eu_usd_mn=annual_eu, **r_pk),
    ])
    scen_df.to_csv(tab_dir / "scenario_results.csv", index=False)

    # 2. 54-row sensitivity grid
    sens_rows = []
    for reg, prem in [("Sustained (+32.5%)", 0.325), ("Peak (+339%)", 3.39)]:
        for d in [10, 12, 14]:
            for h in [0.18, 0.22, 0.26]:
                for z in [1.28, 1.645, 2.33]:
                    pp = MitigationParams(annual_eu_usd_mn=annual_eu, daily_cv=cv,
                                          added_days=d, holding_rate_annual=h, z_service=z)
                    r = evaluate_costs(prem, pp)
                    be = breakeven_freight_premium(pp)
                    sens_rows.append({
                        "regime": reg, "added_days": d, "holding_rate_pct": int(round(h * 100)),
                        "z": z, "A_reroute_mn": round(r["A_reroute_total_mn"], 2),
                        "B_buffer_mn": round(r["B_buffer_total_mn"], 2),
                        "C_diversify_mn": round(r["C_diversify_total_mn"], 2),
                        "breakeven_C_vs_B_pct": round(be["p_star_C_vs_B_pct"], 1),
                    })
    pd.DataFrame(sens_rows).to_csv(tab_dir / "scenario_sensitivity.csv", index=False)

    # 3. Exact break-even summary
    be = breakeven_freight_premium(p)
    s_star_sus = breakeven_switching_cost(0.325, p) * 100.0
    s_star_pk = breakeven_switching_cost(3.39, p) * 100.0
    be_summary = pd.DataFrame([{
        "annual_eu_2023_usd_mn": round(annual_eu, 3),
        "daily_cv_2023": round(cv, 4),
        "base_freight_share_pct": p.base_freight_share * 100,
        "added_days": p.added_days,
        "holding_rate_pct": p.holding_rate_annual * 100,
        "z_service": p.z_service,
        "diversify_shift_pct": p.diversify_shift_frac * 100,
        "switching_cost_pct": p.switching_cost_pct * 100,
        "p_star_C_vs_B_pct": round(be["p_star_C_vs_B_pct"], 2),
        "p_star_C_vs_A_pct": round(be["p_star_C_vs_A_pct"], 2),
        "cost_at_C_vs_B_breakeven_mn": round(be["cost_at_C_vs_B_be_mn"], 2),
        "max_viable_switch_cost_at_32_5pct": round(s_star_sus, 2),
        "max_viable_switch_cost_at_339pct": round(s_star_pk, 2),
    }])
    be_summary.to_csv(tab_dir / "breakeven_summary.csv", index=False)

    # 3b. Historical Drewry WCI distribution statistics (Dec 2023 – Dec 2026)
    wci_tl_path = tab_dir / "wci_breakeven_timeline.csv"
    if wci_tl_path.exists():
        wci_tl = pd.read_csv(wci_tl_path)
        wci_tl["date"] = pd.to_datetime(wci_tl["date"])
    else:
        wci_tl, _ = build_wci_timeline(mls_path=mls_path, params=p)
        wci_tl.to_csv(wci_tl_path, index=False)

    p_star_dec = be["p_star_C_vs_B_dec"]
    wci_stats_rows = []
    for label, col, base23_col, base19_col in [
        ("WCI Composite", "p_wci", "base_wci_2023", "base_wci_2019"),
        ("Shanghai-Rotterdam", "p_sha_rtm", "base_rtm_2023", "base_rtm_2019"),
    ]:
        valid = wci_tl.dropna(subset=[col]).copy()
        prems = valid[col].astype(float)
        evals = [evaluate_costs(fp, p) for fp in prems]
        costs_b = np.array([e["B_buffer_total_mn"] for e in evals])
        costs_c = np.array([e["C_diversify_total_mn"] for e in evals])
        costs_min = np.minimum(costs_b, costs_c)
        peak_idx = valid[col].idxmax()
        n_valid = int(len(valid))
        n_above = int((prems >= p_star_dec).sum())

        wci_stats_rows.append({
            "series": label,
            "base_2023_usd_40hq": round(float(valid[base23_col].iloc[0]), 2),
            "base_2019_usd_40hq": round(float(valid[base19_col].iloc[0]), 2),
            "p_star_C_vs_B_pct": round(be["p_star_C_vs_B_pct"], 2),
            "n_valid_weeks": n_valid,
            "n_weeks_above_p_star": n_above,
            "pct_weeks_above_p_star": round((n_above / n_valid) * 100.0, 2) if n_valid > 0 else float("nan"),
            "median_prem_pct": round(float(np.median(prems) * 100.0), 2),
            "p75_prem_pct": round(float(np.percentile(prems, 75) * 100.0), 2),
            "peak_prem_pct": round(float(prems.max() * 100.0), 2),
            "peak_date": valid.loc[peak_idx, "date"].strftime("%Y-%m-%d"),
            "avg_annual_cost_B_mn": round(float(costs_b.mean()), 2),
            "avg_annual_cost_C_mn": round(float(costs_c.mean()), 2),
            "avg_savings_C_over_B_mn": round(float((costs_b - costs_c).mean()), 2),
            # Ex-post lower bound: assumes costless week-by-week switching between B and C
            "avg_annual_cost_best_ex_post_lb_mn": round(float(costs_min.mean()), 2),
        })
    wci_summary_df = pd.DataFrame(wci_stats_rows)
    wci_summary_df.to_csv(tab_dir / "wci_scenario_summary.csv", index=False)

    # 4. Scenario comparison bar chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, idx in zip(axes, [0, 1]):
        r = scen_df.iloc[idx]
        labels = ["Suez +\nWar Risk\n(0.75%)", "A. Cape\nReroute\nOnly",
                  "B. Cape +\nSafety Stock\n(z=1.65)", "C. Diversify\n30% East Asia\n+ 70% B"]
        vals = [r["suez_warrisk_usd_mn"], r["A_reroute_total_mn"], r["B_buffer_total_mn"], r["C_diversify_total_mn"]]
        bars = ax.bar(labels, vals, color=["#6c757d", "#2b6cb0", "#dd6b20", "#2f855a"], width=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, f"${v:.1f}M",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_title(r["regime"], fontsize=10, fontweight="bold")
        ax.set_ylabel("Annual Incremental Cost (USD Mn)")
        ax.set_ylim(0, max(vals) * 1.18)
        ax.grid(axis="y", alpha=0.25)
    plt.suptitle(f"HS 8708 Europe Import Mitigation Scenarios (2023 Base = ${annual_eu:.1f}M/yr, +12 Days, 22% Holding)", fontsize=11, y=1.02)
    plt.tight_layout()
    plt.savefig(fig_dir / "scenario_comparison.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 5. Break-even curve + 2D heatmap figure
    curve = cost_curve(p, 0, 350, 351)
    grid2d = breakeven_grid_2d(p)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    p_star = be["p_star_C_vs_B_pct"]
    c_star = be["cost_at_C_vs_B_be_mn"]
    ax.axvspan(0, p_star, color="#fef3c7", alpha=0.35, label="Buffer Zone (B cheaper)")
    ax.axvspan(p_star, 350, color="#dcfce7", alpha=0.35, label="Diversify Zone (C cheaper)")
    ax.plot(curve["freight_prem_pct"], curve["suez_warrisk_usd_mn"], color="#6c757d", ls=":", lw=1.5, label="Suez + War-Risk (0.75%)")
    ax.plot(curve["freight_prem_pct"], curve["A_reroute_total_mn"], color="#2b6cb0", ls="--", lw=1.4, label="A. Cape Reroute Only")
    ax.plot(curve["freight_prem_pct"], curve["B_buffer_total_mn"], color="#dd6b20", lw=2.2, label="B. Cape + 95% Safety Stock")
    ax.plot(curve["freight_prem_pct"], curve["C_diversify_total_mn"], color="#2f855a", lw=2.2, label="C. 30% East Asia + 70% B")
    ax.axvline(32.5, color="#4a5568", ls="-.", lw=1.0)
    ax.text(36, 130, "Sustained\n+32.5%", fontsize=7.5, color="#4a5568", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
    ax.axvline(339, color="#9b2c2c", ls="-.", lw=1.0)
    ax.text(293, 152, "Peak\n+339%", fontsize=7.5, color="#9b2c2c", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
    ax.scatter([p_star], [c_star], color="#111827", s=65, zorder=5)
    ax.annotate(f"Break-even\n+{p_star:.1f}%\n(${c_star:.1f}M/yr)",
                xy=(p_star, c_star), xytext=(p_star + 22, c_star - 34),
                arrowprops=dict(arrowstyle="->", color="#111827", lw=1.1),
                fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#111827", alpha=0.9))
    ax.set_xlabel("Europe Route Ocean Freight Premium (%)")
    ax.set_ylabel("Annual Incremental Cost (USD Mn)")
    ax.set_xlim(0, 350)
    ax.set_ylim(0, 235)
    ax.set_title("Mitigation Break-Even Crossover (Base: 4% Freight, 5% Switch Cost)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.grid(alpha=0.25)

    ax = axes[1]
    vals = grid2d.values
    im = ax.imshow(vals, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(np.arange(len(grid2d.columns)))
    ax.set_xticklabels(grid2d.columns, fontsize=8.5)
    ax.set_yticks(np.arange(len(grid2d.index)))
    ax.set_yticklabels(grid2d.index, fontsize=8.5)
    ax.set_xlabel("Baseline Ocean Freight Share (% of Cargo Value)")
    ax.set_ylabel("Annualized Switching Cost (% of Shifted Spend)")
    ax.set_title("Break-Even Freight Premium p* (%) Matrix (C vs. B)", fontweight="bold")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            tc = "white" if v > vals.max() * 0.55 else "#111827"
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", color=tc, fontsize=7.5, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.85, label="p* (%)")

    plt.tight_layout()
    plt.savefig(fig_dir / "breakeven_curve.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    print("Saved scenario_results.csv, scenario_sensitivity.csv, breakeven_summary.csv, wci_scenario_summary.csv, scenario_comparison.png, breakeven_curve.png")
    print(f"Exact C vs B break-even freight premium: +{be['p_star_C_vs_B_pct']:.2f}% (at ${be['cost_at_C_vs_B_be_mn']:.2f}M/yr)")
    print(f"Max viable switching cost at +32.5%: {s_star_sus:.2f}% | at +339%: {s_star_pk:.2f}%")
    print("\nWCI Historical Distribution Summary (note: avg_annual_cost_best_ex_post_lb_mn is an ex-post lower bound, assuming costless weekly switching):")
    print(wci_summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
