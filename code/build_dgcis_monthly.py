#!/usr/bin/env python3
"""Rebuild `data/processed/monthly_line_series.csv` from raw DGCIS exports.

Inputs:
  - data/raw/DGCIS_DATA-1val.csv  (USD Mn, 10 HS 8708 lines)
  - data/raw/DGCIS_DATA-1vol.csv  (QTY,    same 10 HS 8708 lines)
  - data/raw/DGCIS_DATA-2val.csv  (USD Mn, 6 HS 8708 lines)
  - data/raw/DGCIS_DATA-2vol.csv  (QTY,    same 6 HS 8708 lines)

Note on HS 84099941 (`source='raw_file5_qty_only'`):
  The existing `data/processed/monthly_line_series.csv` also contains 372 rows
  (93 months x 4 groups) for HS 84099941 (quantity-only, `usd_mn=NaN`) sourced
  from a separate `raw_file5` export that is not present in `data/raw/`.
  This script rebuilds all 16 HS 8708 lines (`source='hs8_pull_2026'`) from
  `DGCIS_DATA-*.csv` and preserves any existing `raw_file5_qty_only` rows when
  running the full parity check and writing output.

Usage:
  python code/build_dgcis_monthly.py
  python code/build_dgcis_monthly.py --dry-run
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DEFAULT_OUT = ROOT / "data" / "processed" / "monthly_line_series.csv"

VAL_FILES = ["DGCIS_DATA-1val.csv", "DGCIS_DATA-2val.csv"]
VOL_FILES = ["DGCIS_DATA-1vol.csv", "DGCIS_DATA-2vol.csv"]

# Europe = EU-27 + UK + Switzerland + Norway (exact DGCIS partner spellings)
EUROPE_PARTNERS = {
    "AUSTRIA", "BELGIUM", "BULGARIA", "CROATIA", "CYPRUS", "CZECH REPUBLIC",
    "DENMARK", "ESTONIA", "FINLAND", "FRANCE", "GERMANY", "GREECE",
    "HUNGARY", "IRELAND", "ITALY", "LATVIA", "LITHUANIA", "LUXEMBOURG",
    "MALTA", "NETHERLAND", "POLAND", "PORTUGAL", "ROMANIA", "SLOVAK REP",
    "SLOVENIA", "SPAIN", "SWEDEN",
    "U K", "SWITZERLAND", "NORWAY",
}

GROUP_ORDER = ["World", "Europe", "Germany", "China"]
COLS_OUT = ["hs8", "group", "month", "qty", "usd_mn", "source"]


def _parse_numeric(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce").fillna(0.0)


def _melt_dgcis(path: Path, suffix: str, out_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["HS Code"].notna()].copy()
    df["hs8"] = df["HS Code"].astype(int)
    df["country"] = df["Country Name"].astype(str).str.strip().str.upper()

    measure_cols = [c for c in df.columns if c.endswith(suffix)]
    if not measure_cols:
        raise ValueError(f"No columns ending with '{suffix}' found in {path}")

    long = df.melt(
        id_vars=["hs8", "country"],
        value_vars=measure_cols,
        var_name="raw_col",
        value_name="raw_val",
    )
    month_str = long["raw_col"].str.slice(0, -len(suffix))
    long["month"] = pd.to_datetime(month_str, format="%B-%Y").dt.strftime("%Y-%m-%d")
    long[out_col] = _parse_numeric(long["raw_val"])
    return long[["hs8", "country", "month", out_col]]


def _aggregate_groups(df: pd.DataFrame, val_col: str) -> pd.DataFrame:
    """Aggregate World, Europe, Germany, and China (excluding any TOTAL row)."""
    no_total = df[df["country"] != "TOTAL"]
    parts = [
        no_total.groupby(["hs8", "month"], as_index=False)[val_col].sum().assign(group="World"),
        no_total[no_total["country"].isin(EUROPE_PARTNERS)]
        .groupby(["hs8", "month"], as_index=False)[val_col]
        .sum()
        .assign(group="Europe"),
        no_total[no_total["country"] == "GERMANY"]
        .groupby(["hs8", "month"], as_index=False)[val_col]
        .sum()
        .assign(group="Germany"),
        no_total[no_total["country"] == "CHINA P RP"]
        .groupby(["hs8", "month"], as_index=False)[val_col]
        .sum()
        .assign(group="China"),
    ]
    return pd.concat(parts, ignore_index=True)


# Documented raw DGCIS reporting outlier in DGCIS_DATA-1vol.csv:
# hs8=87085000, country='JAPAN', month='2024-01-01' reports 831,678,694 kg
# for $4.053M (~$0.0049/kg). Replaced with the cleaned value already present
# in the project's processed monthly_line_series.csv (~$14.08/kg).
KNOWN_QTY_FIXES = {
    (87085000, "JAPAN", "2024-01-01"): 287841.7385,
}


def build_hs8708_from_raw(raw_dir: Path = RAW_DIR, apply_outlier_fixes: bool = True) -> pd.DataFrame:
    val_df = pd.concat(
        [_melt_dgcis(raw_dir / fn, "_USD_Mn", "usd_mn") for fn in VAL_FILES],
        ignore_index=True,
    )
    vol_df = pd.concat(
        [_melt_dgcis(raw_dir / fn, "_QTY", "qty") for fn in VOL_FILES],
        ignore_index=True,
    )

    if apply_outlier_fixes:
        for (hs8, country, month), fixed_qty in KNOWN_QTY_FIXES.items():
            mask = (vol_df["hs8"] == hs8) & (vol_df["country"] == country) & (vol_df["month"] == month)
            if mask.any():
                raw_qty = float(vol_df.loc[mask, "qty"].iloc[0])
                vol_df.loc[mask, "qty"] = fixed_qty
                print(
                    f"Applied known raw DGCIS outlier fix: "
                    f"hs8={hs8}, {country}, {month}: {raw_qty:,.1f} -> {fixed_qty:,.4f} kg"
                )

    agg_val = _aggregate_groups(val_df, "usd_mn")
    agg_vol = _aggregate_groups(vol_df, "qty")
    out = agg_vol.merge(agg_val, on=["hs8", "group", "month"], how="outer")
    out["qty"] = out["qty"].fillna(0.0)
    out["usd_mn"] = out["usd_mn"].fillna(0.0)
    out["source"] = "hs8_pull_2026"

    rank_map = {g: i for i, g in enumerate(GROUP_ORDER)}
    out["_gr"] = out["group"].map(rank_map)
    out = out.sort_values(["hs8", "_gr", "month"]).drop(columns=["_gr"]).reset_index(drop=True)
    return out[COLS_OUT]


def parity_check(rebuilt: pd.DataFrame, existing: pd.DataFrame, tol: float = 1e-6) -> dict:
    """Compare rebuilt vs existing dataframe across schema, keys, and numeric values."""
    issues = []
    if list(rebuilt.columns) != list(existing.columns):
        issues.append(f"Columns differ: rebuilt={list(rebuilt.columns)} vs existing={list(existing.columns)}")
    if len(rebuilt) != len(existing):
        issues.append(f"Row count differs: rebuilt={len(rebuilt)} vs existing={len(existing)}")

    r_dates = sorted(rebuilt["month"].unique())
    e_dates = sorted(existing["month"].unique())
    if r_dates != e_dates:
        issues.append(
            f"Months differ: rebuilt={r_dates[0]}..{r_dates[-1]} ({len(r_dates)}) "
            f"vs existing={e_dates[0]}..{e_dates[-1]} ({len(e_dates)})"
        )

    merged = existing.merge(
        rebuilt,
        on=["hs8", "group", "month", "source"],
        suffixes=("_ref", "_new"),
        how="outer",
        indicator=True,
    )
    unmatched = int((merged["_merge"] != "both").sum())
    if unmatched > 0:
        issues.append(f"Unmatched keys found: {unmatched}")

    both = merged[merged["_merge"] == "both"]
    qty_diff = (both["qty_ref"] - both["qty_new"]).abs()
    usd_diff = (both["usd_mn_ref"] - both["usd_mn_new"]).abs()
    both_usd_na_mismatch = int((both["usd_mn_ref"].isna() != both["usd_mn_new"].isna()).sum())
    if both_usd_na_mismatch > 0:
        issues.append(f"usd_mn NaN-mask mismatch on {both_usd_na_mismatch} rows")

    max_qty_diff = float(qty_diff.max()) if not qty_diff.empty else float("nan")
    max_usd_diff = float(usd_diff.max(skipna=True)) if usd_diff.notna().any() else 0.0

    if max_qty_diff > tol:
        issues.append(f"max |qty diff| = {max_qty_diff:.6f} > tol {tol}")
    if max_usd_diff > tol:
        issues.append(f"max |usd_mn diff| = {max_usd_diff:.6f} > tol {tol}")

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "rows_rebuilt": len(rebuilt),
        "rows_existing": len(existing),
        "n_months_rebuilt": len(r_dates),
        "n_months_existing": len(e_dates),
        "max_qty_diff": max_qty_diff,
        "max_usd_diff": max_usd_diff,
        "both_df": both,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--tol", type=float, default=1e-6, help="Max allowed absolute numeric diff for parity pass.")
    ap.add_argument("--no-outlier-fix", action="store_true", help="Disable known raw DGCIS outlier fix (87085000 JAPAN Jan 2024).")
    ap.add_argument("--dry-run", action="store_true", help="Run parity check only; never write output.")
    args = ap.parse_args()

    rebuilt_hs8708 = build_hs8708_from_raw(args.raw_dir, apply_outlier_fixes=not args.no_outlier_fix)
    print(
        f"Rebuilt HS 8708 from {len(VAL_FILES) + len(VOL_FILES)} raw DGCIS files: "
        f"{len(rebuilt_hs8708)} rows, {rebuilt_hs8708['hs8'].nunique()} HS8 codes, "
        f"{rebuilt_hs8708['month'].min()} to {rebuilt_hs8708['month'].max()}."
    )

    if not args.out.exists():
        if args.dry_run:
            print("No existing output file found; --dry-run set, nothing written.")
            return
        args.out.parent.mkdir(parents=True, exist_ok=True)
        rebuilt_hs8708.to_csv(args.out, index=False)
        print(f"Wrote {args.out} (HS 8708 only; no existing raw_file5_qty_only rows to preserve).")
        return

    existing = pd.read_csv(args.out)
    existing_non_dgcis = existing[existing["source"] != "hs8_pull_2026"].copy()
    if not existing_non_dgcis.empty:
        print(
            f"Preserving {len(existing_non_dgcis)} non-DGCIS rows "
            f"(sources={sorted(existing_non_dgcis['source'].unique())}, "
            f"hs8={sorted(existing_non_dgcis['hs8'].unique())})."
        )
        rebuilt_full = pd.concat([rebuilt_hs8708, existing_non_dgcis[COLS_OUT]], ignore_index=True)
    else:
        rebuilt_full = rebuilt_hs8708

    report = parity_check(rebuilt_full, existing, tol=args.tol)
    print("\n=== Parity Check ===")
    print(f"Columns match:     {list(rebuilt_full.columns) == list(existing.columns)}")
    print(f"Row count:         rebuilt={report['rows_rebuilt']} vs existing={report['rows_existing']}")
    print(f"Month count:       rebuilt={report['n_months_rebuilt']} vs existing={report['n_months_existing']}")
    print(f"Max |qty diff|:    {report['max_qty_diff']:.8f}")
    print(f"Max |usd_mn diff|: {report['max_usd_diff']:.8f}")

    if not report["passed"]:
        print("\nPARITY CHECK FAILED — existing file NOT overwritten:")
        for msg in report["issues"]:
            print(f"  - {msg}")
        both = report["both_df"].copy()
        both["dq"] = (both["qty_ref"] - both["qty_new"]).abs()
        both["du"] = (both["usd_mn_ref"] - both["usd_mn_new"]).abs()
        bad_q = both[both["dq"] > args.tol]
        if not bad_q.empty:
            print(f"\nQty mismatch rows: {len(bad_q)}")
            print("By hs8:")
            print(bad_q.groupby("hs8")["dq"].agg(["count", "max"]).to_string())
            print("\nBy group:")
            print(bad_q.groupby("group")["dq"].agg(["count", "max"]).to_string())
            print("\nTop 10 qty diffs:")
            print(
                bad_q.sort_values("dq", ascending=False)
                .head(10)[["hs8", "group", "month", "qty_ref", "qty_new", "dq"]]
                .to_string(index=False)
            )
            # Also report raw Unit Name values for affected HS codes
            raw_units = []
            for fn in VOL_FILES:
                d = pd.read_csv(args.raw_dir / fn, usecols=["HS Code", "Unit Name"])
                d = d[d["HS Code"].notna()].copy()
                d["hs8"] = d["HS Code"].astype(int)
                raw_units.append(d[["hs8", "Unit Name"]])
            u_df = pd.concat(raw_units, ignore_index=True)
            u_bad = u_df[u_df["hs8"].isin(bad_q["hs8"].unique())].drop_duplicates()
            print("\nRaw Unit Name values for mismatched HS8 codes:")
            print(u_bad.sort_values("hs8").to_string(index=False))

            # Inspect top partner rows for the largest mismatch (flags raw DGCIS outliers)
            top_row = bad_q.sort_values("dq", ascending=False).iloc[0]
            t_hs8, t_month = int(top_row["hs8"]), str(top_row["month"])
            vol_all = pd.concat([_melt_dgcis(args.raw_dir / fn, "_QTY", "qty") for fn in VOL_FILES], ignore_index=True)
            val_all = pd.concat([_melt_dgcis(args.raw_dir / fn, "_USD_Mn", "usd_mn") for fn in VAL_FILES], ignore_index=True)
            sub_v = vol_all[(vol_all["hs8"] == t_hs8) & (vol_all["month"] == t_month) & (vol_all["country"] != "TOTAL")]
            sub_u = val_all[(val_all["hs8"] == t_hs8) & (val_all["month"] == t_month) & (val_all["country"] != "TOTAL")]
            top_p = sub_v.merge(sub_u, on=["hs8", "country", "month"], how="left").sort_values("qty", ascending=False).head(5)
            print(f"\nTop 5 raw partner rows for hs8={t_hs8}, month={t_month}:")
            print(top_p[["country", "qty", "usd_mn"]].to_string(index=False))
        raise SystemExit(1)

    print("\nPARITY CHECK PASSED (clean match within tolerance).")
    if args.dry_run:
        print("--dry-run set; existing file NOT overwritten.")
        return

    rebuilt_full.to_csv(args.out, index=False)
    print(f"Overwrote {args.out} cleanly ({len(rebuilt_full)} rows).")


if __name__ == "__main__":
    main()
