#!/usr/bin/env python3
"""Purged walk-forward forecasting benchmark for PortWatch R(t+7) and R(t+14).

Benchmarks Ridge (alpha=10) and RandomForest (max_depth=6, total vessel series)
against Persistence (R_hat(t+h) = R(t)), using quarterly expanding-window refits
with a purge gap of h days to prevent target-overlap leakage.
Exports full out-of-sample walk-forward predictions and latest forward projections.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
EVAL_START = pd.Timestamp("2021-01-01")
CHOKEPOINTS = [("suez", "Suez Canal"), ("bem", "Bab el-Mandeb"), ("cape", "Cape of Good Hope")]


def make_features(df: pd.DataFrame, prefix: str, mode: str = "total") -> pd.DataFrame:
    if mode == "total":
        r = df[f"{prefix}_R_fixed_total"]
        rc = df[f"{prefix}_R_fixed_cont"]
    else:
        r = df[f"{prefix}_R_fixed_cont"]
        rc = df[f"{prefix}_R_fixed_total"]

    feat = pd.DataFrame(index=df.index)
    feat["date"] = df["date"]
    feat["r_now"] = r
    feat["rc_now"] = rc
    for lag in [1, 3, 7, 14, 21, 28]:
        feat[f"r_lag{lag}"] = r.shift(lag)
    feat["r_diff7"] = r - r.shift(7)
    feat["r_diff14"] = r - r.shift(14)
    feat["r_std14"] = r.rolling(14).std()
    feat["rc_diff7"] = rc - rc.shift(7)
    for other, _ in CHOKEPOINTS:
        if other != prefix:
            ocol = f"{other}_R_fixed_total" if mode == "total" else f"{other}_R_fixed_cont"
            feat[f"{other}_r_now"] = df[ocol]
            feat[f"{other}_r_diff7"] = df[ocol] - df[ocol].shift(7)
    return feat


def run_benchmark(pw: pd.DataFrame, mode: str, run_rf: bool):
    metrics_rows = []
    pred_dfs = []
    live_rows = []

    for prefix, label in CHOKEPOINTS:
        feat = make_features(pw, prefix, mode=mode)
        fcols = [c for c in feat.columns if c != "date"]
        tcol = f"{prefix}_R_fixed_total" if mode == "total" else f"{prefix}_R_fixed_cont"

        for h in [7, 14]:
            target = pw[tcol].shift(-h)
            valid = feat[fcols].notna().all(axis=1) & target.notna()
            df_m = feat[valid].copy()
            df_m["y"] = target[valid].values
            df_m = df_m.reset_index(drop=True)

            eval_idxs = df_m.index[df_m["date"] >= EVAL_START].tolist()
            y_true = df_m.loc[eval_idxs, "y"].values
            y_pers = df_m.loc[eval_idxs, "r_now"].values
            y_ridge = np.zeros(len(eval_idxs))
            y_rf = np.zeros(len(eval_idxs)) if run_rf else None

            # Expanding-window quarterly refit with purge gap = h days
            for pos in range(0, len(eval_idxs), 90):
                batch_idxs = eval_idxs[pos : pos + 90]
                train_end = batch_idxs[0] - h
                X_tr = df_m.loc[:train_end, fcols].values
                y_tr = df_m.loc[:train_end, "y"].values
                X_te = df_m.loc[batch_idxs, fcols].values

                m_ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X_tr, y_tr)
                y_ridge[pos : pos + len(batch_idxs)] = m_ridge.predict(X_te)

                if run_rf:
                    m_rf = RandomForestRegressor(
                        n_estimators=40, max_depth=6, random_state=42, n_jobs=1
                    ).fit(X_tr, y_tr)
                    y_rf[pos : pos + len(batch_idxs)] = m_rf.predict(X_te)

            mae_p = mean_absolute_error(y_true, y_pers)
            models = [("Persistence", y_pers), ("Ridge (alpha=10)", y_ridge)]
            if run_rf:
                models.append(("RandomForest (d=6)", y_rf))

            for name, yp in models:
                mae = mean_absolute_error(y_true, yp)
                rmse = np.sqrt(mean_squared_error(y_true, yp))
                metrics_rows.append({
                    "chokepoint": label,
                    "horizon_days": h,
                    "model": name,
                    "n_eval_days": len(eval_idxs),
                    "MAE": round(mae, 4),
                    "RMSE": round(rmse, 4),
                    "skill_vs_persist_pct": round((1.0 - mae / mae_p) * 100.0, 2),
                })

            out_d = pd.DataFrame({
                "date": df_m.loc[eval_idxs, "date"].values,
                "target_date": (df_m.loc[eval_idxs, "date"] + pd.Timedelta(days=h)).values,
                "series": mode,
                "chokepoint": prefix,
                "horizon_days": h,
                "r_now": y_pers,
                "y_actual": y_true,
                "y_pred_persist": y_pers,
                "y_pred_ridge": y_ridge,
            })
            if run_rf:
                out_d["y_pred_rf"] = y_rf
            else:
                out_d["y_pred_rf"] = np.nan
            pred_dfs.append(out_d)

            # Live forward projections for ALL tail rows where X(t) is observed but target(t+h) is past end of data
            # Fit strictly on all labeled rows whose targets <= latest date (zero look-ahead)
            tail_mask = feat[fcols].notna().all(axis=1) & target.isna()
            tail_df = feat[tail_mask].copy()
            m_live = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(
                df_m[fcols].values, df_m["y"].values
            )
            if not tail_df.empty:
                tail_preds = m_live.predict(tail_df[fcols].values)
                for (_, trow), tpred in zip(tail_df.iterrows(), tail_preds):
                    live_rows.append({
                        "series": mode,
                        "chokepoint": prefix,
                        "chokepoint_label": label,
                        "horizon_days": h,
                        "origin_date": trow["date"].strftime("%Y-%m-%d"),
                        "target_date": (trow["date"] + pd.Timedelta(days=h)).strftime("%Y-%m-%d"),
                        "r_now": round(float(trow["r_now"]), 4),
                        "pred_ridge": round(float(tpred), 4),
                        "pred_persist": round(float(trow["r_now"]), 4),
                    })

    return pd.DataFrame(metrics_rows), pd.concat(pred_dfs, ignore_index=True), pd.DataFrame(live_rows)


def main():
    pw_path = ROOT / "data" / "processed" / "portwatch_daily_indicators.csv"
    pw = pd.read_csv(pw_path)
    pw["date"] = pd.to_datetime(pw["date"])
    pw = pw.sort_values("date").reset_index(drop=True)

    res_tot, pred_tot, live_tot = run_benchmark(pw, mode="total", run_rf=True)
    res_cnt, pred_cnt, live_cnt = run_benchmark(pw, mode="container", run_rf=False)

    tab_dir = ROOT / "outputs" / "tables"
    fig_dir = ROOT / "outputs" / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    res_tot.to_csv(tab_dir / "forecast_benchmark_results.csv", index=False)
    res_cnt.to_csv(tab_dir / "forecast_benchmark_container_results.csv", index=False)
    pd.concat([pred_tot, pred_cnt], ignore_index=True).to_csv(
        tab_dir / "forecast_predictions_walkforward.csv", index=False
    )
    pd.concat([live_tot, live_cnt], ignore_index=True).to_csv(
        tab_dir / "forecast_live_latest.csv", index=False
    )

    # 2-panel summary plot (total vessels, matching main report)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    sub14 = res_tot[res_tot["horizon_days"] == 14]
    chokes = [c for _, c in CHOKEPOINTS]
    x, w = np.arange(len(chokes)), 0.25
    for i, (mname, col) in enumerate([
        ("Persistence", "#6c757d"), ("Ridge (alpha=10)", "#2b6cb0"), ("RandomForest (d=6)", "#dd6b20")
    ]):
        vals = [sub14[(sub14["chokepoint"] == c) & (sub14["model"] == mname)]["MAE"].values[0] for c in chokes]
        axes[0].bar(x + (i - 1) * w, vals, width=w, label=mname, color=col)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(chokes)
    axes[0].set_ylabel("MAE (ratio units)")
    axes[0].set_title("14-Day-Ahead Walk-Forward MAE — Total Vessels (Lower = Better)", fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    s14 = pred_tot[(pred_tot["chokepoint"] == "suez") & (pred_tot["horizon_days"] == 14)]
    s14 = s14[s14["date"] >= "2023-06-01"]
    axes[1].plot(s14["date"], s14["y_actual"], label="Actual R(t+14)", color="black", lw=1.2)
    axes[1].plot(s14["date"], s14["y_pred_persist"], label="Persistence", color="#6c757d", ls="--", lw=0.9, alpha=0.8)
    axes[1].plot(s14["date"], s14["y_pred_ridge"], label="Ridge (alpha=10)", color="#2b6cb0", lw=0.9, alpha=0.85)
    axes[1].set_title("Suez Canal R(t+14): Actual vs Walk-Forward Predictions", fontweight="bold")
    axes[1].set_ylabel("Ratio vs Jan 2022–Oct 2023 Mean")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig_dir / "forecast_benchmark.png", dpi=140)
    plt.close(fig)
    print("Saved forecast benchmark tables & forecast_benchmark.png")


if __name__ == "__main__":
    main()
