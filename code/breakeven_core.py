#!/usr/bin/env python3
"""Closed-form analytical and numerical break-even engine for maritime disruption mitigation.

Shared single source of truth imported by both `scenario_module.py` and `app.py`.

Cost Model (Annual Incremental USD Mn vs. Pre-Crisis Suez Baseline):
- Suez + War-Risk:        C_WR = V * w
- Strategy A (Reroute):   C_A(p) = (V * f0) * p + (V / 365) * d * h
- Strategy B (+ Buffer):  C_B(p) = C_A(p) + z * sigma_daily * sqrt(d) * h
- Strategy C (Hybrid):    C_C(p) = (1 - alpha) * C_B(p)
                                   + alpha * [V * s + (V * f_ea) * p_ea]

where:
  V     = Annual Europe HS 8708 import value (USD Mn)
  CV    = Monthly coefficient of variation of Europe HS 8708 imports (2023)
  sigma_daily = (V / 365) * CV   (conservative daily demand SD proxy)
  f0    = Baseline ocean freight share of cargo value (e.g., 0.04 = 4%)
  p     = Europe-route freight-rate premium as decimal (e.g., 0.325 = +32.5%)
  d     = Added Cape transit days (e.g., 12 days)
  h     = Annual inventory carrying/holding cost rate (e.g., 0.22 = 22%/yr)
  z     = Service-level z-score (e.g., 1.645 for 95% CSL)
  alpha = Share shifted to East Asia (e.g., 0.30 = 30%)
  s     = Annualized switching/unit-cost delta on shifted spend (e.g., 0.05 = 5%)
  w     = Red Sea war-risk insurance surcharge (% of cargo value, e.g., 0.0075 = 0.75%)
  f_ea  = East Asia baseline freight share (default 0.03; only used if p_ea > 0)
  p_ea  = East Asia freight-rate spillover premium (default 0.0 -> matches base model)

Closed-form break-even freight premium p* where C_C(p*) = C_B(p*):
  p* = [ s + f_ea * p_ea - (d*h)/365 - (z*CV*sqrt(d)*h)/365 ] / f0

Note: When switching cost per shifted dollar is linear (constant s), BOTH V and alpha
cancel out of p* — meaning p* depends purely on unit economics (s, f0, d, h, z, CV,
and optional East Asia freight spillover f_ea * p_ea).
"""
from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MitigationParams:
    annual_eu_usd_mn: float = 1511.492
    daily_cv: float = 0.160262
    base_freight_share: float = 0.04
    holding_rate_annual: float = 0.22
    z_service: float = 1.645
    added_days: float = 12.0
    diversify_shift_frac: float = 0.30
    switching_cost_pct: float = 0.05
    war_risk_pct: float = 0.0075
    ea_base_freight_share: float = 0.03
    ea_freight_spillover_pct: float = 0.0


def load_hs8708_2023_baseline(monthly_line_series_path) -> Tuple[float, float, float, float]:
    """Return (annual_eu_usd_mn, annual_world_usd_mn, eu_share, monthly_cv)."""
    L = pd.read_csv(monthly_line_series_path)
    L["month"] = pd.to_datetime(L["month"])
    hs23 = L[(L["hs8"].between(87080000, 87089999)) & (L["month"].dt.year == 2023)]
    world_usd = float(hs23[hs23["group"] == "World"]["usd_mn"].sum())
    eu_m = hs23[hs23["group"] == "Europe"].groupby("month")["usd_mn"].sum()
    eu_usd = float(eu_m.sum())
    eu_share = eu_usd / world_usd if world_usd > 0 else 0.0
    cv = float(eu_m.std(ddof=1) / eu_m.mean()) if eu_m.mean() > 0 else 0.0
    return eu_usd, world_usd, eu_share, cv


def evaluate_costs(freight_prem: float, p: MitigationParams) -> Dict[str, float]:
    """Compute annual incremental costs (USD Mn) at a given freight premium decimal."""
    V = p.annual_eu_usd_mn
    daily_d = V / 365.0
    daily_std = daily_d * p.daily_cv

    suez_warrisk = V * p.war_risk_pct
    base_freight = V * p.base_freight_share
    cape_freight_delta = base_freight * freight_prem
    pipeline_carry = daily_d * p.added_days * p.holding_rate_annual
    a_total = cape_freight_delta + pipeline_carry

    safety_stock_val = p.z_service * daily_std * np.sqrt(max(p.added_days, 0.0))
    safety_stock_carry = safety_stock_val * p.holding_rate_annual
    b_total = a_total + safety_stock_carry

    shifted_val = V * p.diversify_shift_frac
    ea_freight_delta = shifted_val * p.ea_base_freight_share * p.ea_freight_spillover_pct
    switch_cost = shifted_val * p.switching_cost_pct
    c_total = (1.0 - p.diversify_shift_frac) * b_total + switch_cost + ea_freight_delta

    # Best Cape/Diversify option (excluding Suez war-risk security option)
    best_no_suez = "B: Cape + Safety Stock" if b_total <= c_total else "C: Hybrid Diversify"
    return {
        "freight_prem_pct": freight_prem * 100.0,
        "suez_warrisk_usd_mn": float(suez_warrisk),
        "A_cape_freight_delta_mn": float(cape_freight_delta),
        "A_pipeline_carry_mn": float(pipeline_carry),
        "A_reroute_total_mn": float(a_total),
        "B_safety_stock_val_mn": float(safety_stock_val),
        "B_safety_stock_carry_mn": float(safety_stock_carry),
        "B_buffer_total_mn": float(b_total),
        "C_switch_cost_mn": float(switch_cost),
        "C_ea_freight_delta_mn": float(ea_freight_delta),
        "C_diversify_total_mn": float(c_total),
        "savings_C_over_B_mn": float(b_total - c_total),
        "best_resilient_strategy": best_no_suez,
    }


def breakeven_freight_premium(p: MitigationParams) -> Dict[str, float]:
    """Closed-form break-even Europe freight premiums (as decimals & %)."""
    if p.base_freight_share <= 0:
        raise ValueError("base_freight_share must be > 0")

    pipe_frac = (p.added_days * p.holding_rate_annual) / 365.0
    ss_frac = (p.z_service * p.daily_cv * np.sqrt(max(p.added_days, 0.0)) * p.holding_rate_annual) / 365.0
    ea_spill_frac = p.ea_base_freight_share * p.ea_freight_spillover_pct

    # C == B  =>  f0 * p* + pipe_frac + ss_frac = s + ea_spill_frac
    p_star_c_vs_b = (p.switching_cost_pct + ea_spill_frac - pipe_frac - ss_frac) / p.base_freight_share
    # C == A  =>  (1-a)*C_A + a*V*(s + ea_spill) = C_A - (1-a)*ss_carry
    #         =>  f0*p* + pipe_frac = (s + ea_spill_frac) - ((1-a)/a)*ss_frac   (if a > 0)
    if p.diversify_shift_frac > 0:
        ss_adj = ((1.0 - p.diversify_shift_frac) / p.diversify_shift_frac) * ss_frac
        p_star_c_vs_a = (p.switching_cost_pct + ea_spill_frac - pipe_frac - ss_adj) / p.base_freight_share
    else:
        p_star_c_vs_a = float("nan")

    # B == Suez + War-Risk
    p_star_b_vs_wr = (p.war_risk_pct - pipe_frac - ss_frac) / p.base_freight_share

    cost_at_be = evaluate_costs(max(p_star_c_vs_b, 0.0), p)

    return {
        "p_star_C_vs_B_dec": float(p_star_c_vs_b),
        "p_star_C_vs_B_pct": float(p_star_c_vs_b * 100.0),
        "p_star_C_vs_A_pct": float(p_star_c_vs_a * 100.0) if not np.isnan(p_star_c_vs_a) else float("nan"),
        "p_star_B_vs_WR_pct": float(p_star_b_vs_wr * 100.0),
        "cost_at_C_vs_B_be_mn": float(cost_at_be["B_buffer_total_mn"]) if p_star_c_vs_b >= 0 else 0.0,
        "pipeline_carry_pct_of_value": float(pipe_frac * 100.0),
        "safety_stock_carry_pct_of_value": float(ss_frac * 100.0),
        "ea_spillover_pct_of_value": float(ea_spill_frac * 100.0),
    }


def breakeven_switching_cost(freight_prem: float, p: MitigationParams) -> float:
    """Maximum annualized switching cost s* (decimal) at which Strategy C beats B."""
    pipe_frac = (p.added_days * p.holding_rate_annual) / 365.0
    ss_frac = (p.z_service * p.daily_cv * np.sqrt(max(p.added_days, 0.0)) * p.holding_rate_annual) / 365.0
    ea_spill_frac = p.ea_base_freight_share * p.ea_freight_spillover_pct
    return float(p.base_freight_share * freight_prem + pipe_frac + ss_frac - ea_spill_frac)


def cost_curve(p: MitigationParams, p_min_pct: float = 0.0, p_max_pct: float = 350.0, n_pts: int = 351) -> pd.DataFrame:
    """Evaluate all strategy costs across a grid of freight premiums (%)."""
    grid = np.linspace(p_min_pct / 100.0, p_max_pct / 100.0, n_pts)
    return pd.DataFrame([evaluate_costs(fp, p) for fp in grid])


def breakeven_grid_2d(
    p: MitigationParams,
    switching_costs_pct=None,
    freight_shares_pct=None,
) -> pd.DataFrame:
    """2D matrix of break-even freight premium (%) across switching cost % vs base freight share %."""
    if switching_costs_pct is None:
        switching_costs_pct = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.5, 10.0]
    if freight_shares_pct is None:
        freight_shares_pct = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
    data = {}
    for fs in freight_shares_pct:
        col = []
        for sc in switching_costs_pct:
            pp = MitigationParams(
                annual_eu_usd_mn=p.annual_eu_usd_mn,
                daily_cv=p.daily_cv,
                base_freight_share=fs / 100.0,
                holding_rate_annual=p.holding_rate_annual,
                z_service=p.z_service,
                added_days=p.added_days,
                diversify_shift_frac=p.diversify_shift_frac,
                switching_cost_pct=sc / 100.0,
                war_risk_pct=p.war_risk_pct,
                ea_base_freight_share=p.ea_base_freight_share,
                ea_freight_spillover_pct=p.ea_freight_spillover_pct,
            )
            col.append(round(breakeven_freight_premium(pp)["p_star_C_vs_B_pct"], 1))
        data[f"{fs:.1f}%"] = col
    return pd.DataFrame(data, index=[f"{sc:.1f}%" for sc in switching_costs_pct])
