#!/usr/bin/env python3
"""Integrate Drewry WCI historical weekly freight rates with closed-form break-even p*.

Reads `data/raw/wci_weekly.csv`, computes fractional freight-rate premiums relative to
the pre-crisis Jan–Oct 2023 baseline mean (plus 2019 full-year mean for comparison),
calls `code/breakeven_core.py` dynamically for p* (C vs. B), filters to the post-crisis
window (`date >= 2023-12-01`), flags weeks where p(t) >= p*, and saves
`outputs/tables/wci_breakeven_timeline.csv`.
"""
from pathlib import Path
import sys
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from breakeven_core import (
    MitigationParams,
    load_hs8708_2023_baseline,
    breakeven_freight_premium,
)

BASELINE_START = pd.Timestamp("2023-01-01")
BASELINE_END = pd.Timestamp("2023-10-31")
POST_CRISIS_START = pd.Timestamp("2023-12-01")


def build_wci_timeline(
    wci_path: Path | None = None,
    mls_path: Path | None = None,
    params: MitigationParams | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Compute post-crisis Drewry WCI freight premiums and dynamic break-even flags."""
    if wci_path is None:
        wci_path = ROOT / "data" / "raw" / "wci_weekly.csv"
    if mls_path is None:
        mls_path = ROOT / "data" / "processed" / "monthly_line_series.csv"

    wci = pd.read_csv(wci_path)
    wci["date"] = pd.to_datetime(wci["date"])
    wci = wci.sort_values("date").reset_index(drop=True)

    base_mask = (wci["date"] >= BASELINE_START) & (wci["date"] <= BASELINE_END)
    base_wci_2023 = float(wci.loc[base_mask, "wci_usd_40hq"].mean())
    base_rtm_2023 = float(wci.loc[base_mask, "wci_sha_rtm_usd_40hq"].mean())
    n_base_wci = int(wci.loc[base_mask, "wci_usd_40hq"].notna().sum())
    n_base_rtm = int(wci.loc[base_mask, "wci_sha_rtm_usd_40hq"].notna().sum())

    base_19_mask = wci["date"].dt.year == 2019
    base_wci_2019 = float(wci.loc[base_19_mask, "wci_usd_40hq"].mean())
    base_rtm_2019 = float(wci.loc[base_19_mask, "wci_sha_rtm_usd_40hq"].mean())

    if params is None:
        annual_eu, _annual_world, _eu_share, cv = load_hs8708_2023_baseline(mls_path)
        params = MitigationParams(annual_eu_usd_mn=annual_eu, daily_cv=cv)

    be = breakeven_freight_premium(params)
    p_star_dec = be["p_star_C_vs_B_dec"]
    p_star_pct = be["p_star_C_vs_B_pct"]

    wci["p_wci"] = (wci["wci_usd_40hq"] / base_wci_2023) - 1.0
    wci["p_sha_rtm"] = (wci["wci_sha_rtm_usd_40hq"] / base_rtm_2023) - 1.0
    wci["p_wci_pct"] = wci["p_wci"] * 100.0
    wci["p_sha_rtm_pct"] = wci["p_sha_rtm"] * 100.0

    post = wci[wci["date"] >= POST_CRISIS_START].copy().reset_index(drop=True)
    post["base_wci_2023"] = round(base_wci_2023, 2)
    post["base_rtm_2023"] = round(base_rtm_2023, 2)
    post["base_wci_2019"] = round(base_wci_2019, 2)
    post["base_rtm_2019"] = round(base_rtm_2019, 2)
    post["p_star_c_vs_b"] = round(p_star_dec, 6)
    post["p_star_c_vs_b_pct"] = round(p_star_pct, 2)

    # Nullable boolean flags so missing weekly quotes stay NA instead of False
    above_wci = pd.Series(pd.NA, index=post.index, dtype="boolean")
    valid_wci = post["p_wci"].notna()
    above_wci.loc[valid_wci] = post.loc[valid_wci, "p_wci"] >= p_star_dec
    post["above_p_star_wci"] = above_wci

    above_rtm = pd.Series(pd.NA, index=post.index, dtype="boolean")
    valid_rtm = post["p_sha_rtm"].notna()
    above_rtm.loc[valid_rtm] = post.loc[valid_rtm, "p_sha_rtm"] >= p_star_dec
    post["above_p_star_rtm"] = above_rtm

    meta = {
        "n_rows_raw": int(len(wci)),
        "raw_start": wci["date"].min().strftime("%Y-%m-%d"),
        "raw_end": wci["date"].max().strftime("%Y-%m-%d"),
        "base_wci_2023": base_wci_2023,
        "base_rtm_2023": base_rtm_2023,
        "n_base_wci": n_base_wci,
        "n_base_rtm": n_base_rtm,
        "base_wci_2019": base_wci_2019,
        "base_rtm_2019": base_rtm_2019,
        "p_star_c_vs_b_dec": p_star_dec,
        "p_star_c_vs_b_pct": p_star_pct,
        "post_start": post["date"].min().strftime("%Y-%m-%d"),
        "post_end": post["date"].max().strftime("%Y-%m-%d"),
        "post_rows": int(len(post)),
        "n_valid_wci": int(valid_wci.sum()),
        "n_above_wci": int((post.loc[valid_wci, "p_wci"] >= p_star_dec).sum()),
        "pct_above_wci": float((post.loc[valid_wci, "p_wci"] >= p_star_dec).mean() * 100.0),
        "n_valid_rtm": int(valid_rtm.sum()),
        "n_above_rtm": int((post.loc[valid_rtm, "p_sha_rtm"] >= p_star_dec).sum()),
        "pct_above_rtm": float((post.loc[valid_rtm, "p_sha_rtm"] >= p_star_dec).mean() * 100.0),
    }
    return post, meta


def main():
    tab_dir = ROOT / "outputs" / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)
    out_path = tab_dir / "wci_breakeven_timeline.csv"

    post, meta = build_wci_timeline()
    post.to_csv(out_path, index=False)

    print(f"Saved {out_path} ({meta['post_rows']} post-crisis rows: {meta['post_start']} to {meta['post_end']})")
    print(
        f"Baseline 2023-01..2023-10 mean (n={meta['n_base_wci']}/{meta['n_base_rtm']}): "
        f"WCI=${meta['base_wci_2023']:.2f}/40HQ | Shanghai-Rotterdam=${meta['base_rtm_2023']:.2f}/40HQ"
    )
    print(
        f"Comparison 2019 full-year mean: "
        f"WCI=${meta['base_wci_2019']:.2f}/40HQ | Shanghai-Rotterdam=${meta['base_rtm_2019']:.2f}/40HQ"
    )
    print(f"Dynamic break-even p* (C vs. B): +{meta['p_star_c_vs_b_pct']:.2f}% ({meta['p_star_c_vs_b_dec']:.6f})")
    print(
        f"Weeks >= p* (WCI Composite):      {meta['n_above_wci']}/{meta['n_valid_wci']} "
        f"({meta['pct_above_wci']:.2f}%)"
    )
    print(
        f"Weeks >= p* (Shanghai-Rotterdam): {meta['n_above_rtm']}/{meta['n_valid_rtm']} "
        f"({meta['pct_above_rtm']:.2f}%)"
    )


if __name__ == "__main__":
    main()
