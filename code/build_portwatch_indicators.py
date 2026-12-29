#!/usr/bin/env python3
"""Build daily IMF PortWatch chokepoint indicators and EU-weighted exposure score.

Note: `exposure_score_eu_weighted` is a descriptive score on [0, EU_share_2023 * 100],
NOT a calibrated probability of disruption.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def _resolve_input(rel_path: str, fallback_name: str) -> Path:
    p = ROOT / rel_path
    if p.exists():
        return p
    local = Path(fallback_name)
    if local.exists():
        return local
    raise FileNotFoundError(f"Could not find {p} or {local}")


def load_pw(fn: Path, prefix: str) -> pd.DataFrame:
    with open(fn, encoding="utf-8") as fh:
        feats = json.load(fh)["features"]
    df = pd.DataFrame([x["attributes"] for x in feats])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fixed pre-crisis baseline: Jan 2022 - Oct 2023 mean vessel calls
    base_mask = (df["date"] >= "2022-01-01") & (df["date"] <= "2023-10-31")
    base_total = df.loc[base_mask, "n_total"].mean()
    base_cont = df.loc[base_mask, "n_container"].mean()

    ma7_total = df["n_total"].rolling(7, min_periods=1).mean()
    ma7_cont = df["n_container"].rolling(7, min_periods=1).mean()
    # Look-ahead-free rolling baseline: 365-day median ending 91 days earlier
    roll_base_total = df["n_total"].shift(91).rolling(365, min_periods=180).median()

    out = pd.DataFrame({
        "date": df["date"],
        f"{prefix}_n_total": df["n_total"],
        f"{prefix}_n_container": df["n_container"],
        f"{prefix}_cap_total_mt": df["capacity"],
        f"{prefix}_cap_container_mt": df["capacity_container"],
        f"{prefix}_R_fixed_total": ma7_total / base_total,
        f"{prefix}_R_fixed_cont": ma7_cont / base_cont,
        f"{prefix}_R_roll_total": ma7_total / roll_base_total,
    })
    out[f"{prefix}_S_total"] = np.clip((1.0 - out[f"{prefix}_R_fixed_total"]) * 100.0, 0.0, 100.0)
    out[f"{prefix}_S_cont"] = np.clip((1.0 - out[f"{prefix}_R_fixed_cont"]) * 100.0, 0.0, 100.0)
    return out


def main():
    suez_p = _resolve_input("data/raw/suez_daily.json", "suez_daily.json")
    bem_p = _resolve_input("data/raw/bab_el_mandeb_daily.json", "bab_el_mandeb_daily.json")
    cape_p = _resolve_input("data/raw/cape_of_good_hope_daily.json", "cape_of_good_hope_daily.json")
    mls_p = _resolve_input("data/processed/monthly_line_series.csv", "monthly_line_series.csv")

    pw = (
        load_pw(suez_p, "suez")
        .merge(load_pw(bem_p, "bem"), on="date")
        .merge(load_pw(cape_p, "cape"), on="date")
    )

    L = pd.read_csv(mls_p)
    L["month"] = pd.to_datetime(L["month"])
    hs_23 = L[(L["hs8"].between(87080000, 87089999)) & (L["month"].dt.year == 2023)]
    world_23 = hs_23[hs_23["group"] == "World"]["usd_mn"].sum()
    eu_23 = hs_23[hs_23["group"] == "Europe"]["usd_mn"].sum()
    eu_share_23 = eu_23 / world_23

    pw["redsea_S_mean_total"] = 0.5 * (pw["suez_S_total"] + pw["bem_S_total"])
    pw["redsea_S_mean_cont"] = 0.5 * (pw["suez_S_cont"] + pw["bem_S_cont"])
    pw["exposure_score_eu_weighted"] = pw["redsea_S_mean_cont"] * eu_share_23

    out_path = ROOT / "data" / "processed" / "portwatch_daily_indicators.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pw.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(pw)} rows, {pw['date'].min().date()} to {pw['date'].max().date()}, EU 2023 share={eu_share_23*100:.2f}%)")


if __name__ == "__main__":
    main()
