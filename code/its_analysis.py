#!/usr/bin/env python3
"""
Red Sea crisis screen on India's HS 8708 imports (DGCIS), corrected specification.

Input : monthly_line_series.csv  (columns: hs8, group, month, qty, usd_mn, source)
        group in {World, Europe, Germany, China}; Europe = EU-27 + UK + CH + NO.
Output: its_results.csv, its_placebo_ranks.csv, its_transient_window.csv, its_figure.png

Design (exploratory association screen - NOT a causal identification design)
  Outcomes : Europe share of imports (%), and log(Germany / China) - both cancel
             India-wide demand and seasonality, so no month dummies are needed.
  Break    : Jan 2024. Dec 2023 is dropped as a transition month.
  Counter  : time = calendar month index; post_trend = 0 at Jan 2024, so the
             'post' coefficient is the level change at the break.
  Window   : Jan 2021 - Dec 2025 (avoids extrapolating a pre-COVID trend).
  Inference: placebo-rank. The identical model is fitted at fake break dates inside
             the pre-crisis period only; the real break is ranked among them.
             HAC (Newey-West, 6 lags, normal p) is reported as descriptive only,
             because the old specification produced 'significant' fake breaks
             in 35% of placebo trials.
  Transient: mean outcome in Jan-Mar 2024 minus mean of the 12 pre-months
             (Dec 2022-Nov 2023), ranked against every 3-month placebo window.
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BREAK = pd.Timestamp("2024-01-01")
DROP = [pd.Timestamp("2023-12-01")]
START, END = pd.Timestamp("2021-01-01"), pd.Timestamp("2025-12-01")
PRE_END = pd.Timestamp("2023-11-01")
MIN_PRE, MIN_POST, MAX_POST = 9, 6, 24
LAGS = 6


# ----------------------------------------------------------------- data
def build_series(L):
    """Return dict name -> DataFrame(index=month, cols World/Europe/Germany/China)."""
    L = L.copy(); L["month"] = pd.to_datetime(L["month"])
    def piv(df, col):
        return df.pivot_table(index="month", columns="group", values=col, aggfunc="sum")[["World", "Europe", "Germany", "China"]]
    out = {}
    kg_lines = L[L.hs8 != 87082100]                     # 87082100: unit basis changes in Apr-2021
    out["HS8708_kg"] = piv(kg_lines[kg_lines.hs8.between(87080000, 87089999)], "qty")
    out["HS8708_usd"] = piv(L[L.hs8.between(87080000, 87089999)], "usd_mn")
    out["HS87083000_kg"] = piv(L[L.hs8 == 87083000], "qty")
    out["HS84099941_kg"] = piv(L[L.hs8 == 84099941], "qty")
    return out


def outcomes(df):
    o = {"europe_share_pct": df.Europe / df.World * 100}
    if (df.Germany > 0).all() and (df.China > 0).all():
        o["log_germany_over_china"] = np.log(df.Germany / df.China)
    return o


# ----------------------------------------------------------------- models
def ols_hac(y, X, lags=LAGS):
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    u = y - X @ b
    S = (X * u[:, None]).T @ (X * u[:, None])
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = (X[l:] * u[l:, None]).T @ (X[:-l] * u[:-l, None])
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    se = np.sqrt(np.diag(V))
    r2 = 1 - (u @ u) / ((y - y.mean()) @ (y - y.mean()))
    return b, se, r2


def design(idx, brk, month_fe=False, covid=False):
    t = ((idx.year - 2019) * 12 + idx.month - 1).astype(float)
    tb = (brk.year - 2019) * 12 + brk.month - 1
    cols = [np.ones(len(idx)), t, (idx >= brk).astype(float), np.maximum(0, t - tb)]
    names = ["const", "time", "post_level", "post_trend"]
    if covid:
        cols.append(((idx >= "2020-03-01") & (idx <= "2021-06-01")).astype(float)); names.append("covid")
    if month_fe:
        for m in range(2, 13):
            cols.append((idx.month == m).astype(float)); names.append(f"m{m}")
    return np.column_stack(cols), names


def fit(y, start=START, end=END, brk=BREAK, drop=DROP, month_fe=False, covid=False):
    s = y.loc[start:end].drop([d for d in drop if d in y.index], errors="ignore")
    X, names = design(s.index, brk, month_fe, covid)
    b, se, r2 = ols_hac(s.values.astype(float), X)
    i, j = names.index("post_level"), names.index("post_trend")
    p = lambda z: 2 * (1 - stats.norm.cdf(abs(z)))
    return dict(n=len(s), level=b[i], level_se=se[i], level_t=b[i] / se[i], level_p_hac=p(b[i] / se[i]),
                trend=b[j], trend_se=se[j], effect_12m=b[i] + 12 * b[j], r2=r2)


def placebo_breaks(y):
    pre = y.loc[START:PRE_END]
    idx = pre.index
    out = []
    for k in range(MIN_PRE, len(idx) - MIN_POST + 1):
        brk = idx[k]
        end = min(idx[-1], brk + pd.DateOffset(months=MAX_POST - 1))
        out.append((brk, end))
    return out


def placebo_ranks(y, real):
    rows = []
    for brk, end in placebo_breaks(y):
        r = fit(y, START, end, brk, drop=[])
        rows.append(dict(break_date=brk, **r))
    P = pd.DataFrame(rows)
    n = len(P)
    rank = lambda col: dict(
        one_sided=(1 + (P[col] <= real[col]).sum()) / (n + 1),
        two_sided=(1 + (P[col].abs() >= abs(real[col])).sum()) / (n + 1))
    return P, dict(n_placebos=n, level=rank("level"), effect_12m=rank("effect_12m"), t=rank("level_t"))


def transient(y):
    def win_stat(s):
        pre = y.loc[s - pd.DateOffset(months=12): s - pd.DateOffset(months=1)]
        w = y.loc[s: s + pd.DateOffset(months=2)]
        return w.mean() - pre.mean()
    real_start = pd.Timestamp("2024-01-01")
    real_pre = y.loc["2022-12-01":"2023-11-01"]
    real = y.loc["2024-01-01":"2024-03-01"].mean() - real_pre.mean()
    starts = [s for s in y.loc["2022-01-01":"2023-08-01"].index]   # windows end <= Nov 2023, 12 clean pre-months
    pl = pd.Series({s: win_stat(s) for s in starts})
    n = len(pl)
    return real, pl, dict(n_placebos=n, one_sided=(1 + (pl <= real).sum()) / (n + 1),
                          two_sided=(1 + (pl.abs() >= abs(real)).sum()) / (n + 1),
                          pre_sd=real_pre.std(), monthly=y.loc["2023-09-01":"2024-06-01"])


def same_season(y):
    """Jan and Jan-Mar deviation from the prior 12 months, every year with 12 clean pre-months (2020-2026).
    Checks whether the Jan 2024 dip is just the usual January trough."""
    rows = []
    for yr in range(2020, 2027):
        s = pd.Timestamp(f"{yr}-01-01")
        pre = y.loc[s - pd.DateOffset(months=12): s - pd.DateOffset(months=1)]
        if len(pre) < 12:
            continue
        rows.append(dict(year=yr, jan_dev=y.loc[s] - pre.mean(),
                         janmar_dev=y.loc[s: s + pd.DateOffset(months=2)].mean() - pre.mean()))
    D = pd.DataFrame(rows)
    r24 = D[D.year == 2024].iloc[0]
    return D, dict(n_years=len(D),
                   jan_rank_of_2024=int((D.jan_dev <= r24.jan_dev).sum()),       # 1 = most negative
                   janmar_rank_of_2024=int((D.janmar_dev <= r24.janmar_dev).sum()),
                   jan_2024=r24.jan_dev, janmar_2024=r24.janmar_dev,
                   next_worst_jan=D[D.year != 2024].jan_dev.min(), next_worst_janmar=D[D.year != 2024].janmar_dev.min())


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(Path(__file__).resolve().parent.parent / "data" / "processed" / "monthly_line_series.csv"))
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent.parent / "outputs" / "tables"))
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    S = build_series(pd.read_csv(a.input))
    PRIMARY = {("HS8708_kg", "europe_share_pct"), ("HS8708_usd", "europe_share_pct"), ("HS8708_kg", "log_germany_over_china")}

    res, plc, trn, store = [], [], [], {}
    for sname, df in S.items():
        df = df.sort_index()
        for oname, y in outcomes(df).items():
            real = fit(y)
            P, rk = placebo_ranks(y, real)
            tr_real, tr_pl, tr_rk = transient(y)
            res.append(dict(series=sname, outcome=oname, primary=(sname, oname) in PRIMARY, n_obs=real["n"],
                            level_change=real["level"], level_hac_se=real["level_se"], level_hac_p_descriptive=real["level_p_hac"],
                            post_trend_per_month=real["trend"], effect_at_12m=real["effect_12m"], r2=real["r2"],
                            n_placebos=rk["n_placebos"],
                            placebo_rank_level_one_sided=rk["level"]["one_sided"], placebo_rank_level_two_sided=rk["level"]["two_sided"],
                            placebo_rank_12m_one_sided=rk["effect_12m"]["one_sided"], placebo_rank_12m_two_sided=rk["effect_12m"]["two_sided"],
                            placebo_level_sd=P["level"].std(), placebo_level_min=P["level"].min(), placebo_level_max=P["level"].max()))
            P.insert(0, "series", sname); P.insert(1, "outcome", oname); plc.append(P)
            trn.append(dict(series=sname, outcome=oname, window="Jan-Mar 2024 vs Dec2022-Nov2023 mean",
                            deviation=tr_real, pre_month_sd=tr_rk["pre_sd"], n_placebo_windows=tr_rk["n_placebos"],
                            placebo_window_sd=tr_pl.std(), placebo_min=tr_pl.min(), placebo_max=tr_pl.max(),
                            rank_one_sided=tr_rk["one_sided"], rank_two_sided=tr_rk["two_sided"]))
            store[(sname, oname)] = (y, real, P, tr_real, tr_pl)

    R = pd.DataFrame(res); R.to_csv(out / "its_results.csv", index=False)
    pd.concat(plc).to_csv(out / "its_placebo_ranks.csv", index=False)
    T = pd.DataFrame(trn); T.to_csv(out / "its_transient_window.csv", index=False)
    ss = []
    for (sname, oname), (y, *_rest) in store.items():
        D, k = same_season(y); D.insert(0, "series", sname); D.insert(1, "outcome", oname); ss.append(D)
        T.loc[(T.series == sname) & (T.outcome == oname), ["jan_rank_among_years", "janmar_rank_among_years", "n_years_same_season"]] = [k["jan_rank_of_2024"], k["janmar_rank_of_2024"], k["n_years"]]
    pd.concat(ss).to_csv(out / "its_same_season.csv", index=False)
    T.to_csv(out / "its_transient_window.csv", index=False)

    # one-pass sensitivity for the primary outcomes
    sens = []
    specs = {"main (2021-01..2025-12, no FE, Dec23 dropped)": {},
             "start 2019 + COVID dummy": dict(start=pd.Timestamp("2019-01-01"), covid=True),
             "start 2022-01": dict(start=pd.Timestamp("2022-01-01")),
             "end 2026-09": dict(end=pd.Timestamp("2026-09-01")),
             "with month dummies": dict(month_fe=True),
             "Dec 2023 kept in pre-period": dict(drop=[])}
    for (sname, oname) in PRIMARY:
        y = store[(sname, oname)][0]
        for k, kw in specs.items():
            r = fit(y, **kw); sens.append(dict(series=sname, outcome=oname, spec=k, n=r["n"], level_change=r["level"],
                                                post_trend_per_month=r["trend"], effect_at_12m=r["effect_12m"], level_hac_p_descriptive=r["level_p_hac"]))
    pd.DataFrame(sens).to_csv(out / "its_sensitivity.csv", index=False)

    # figure: primary outcome with placebo distribution
    y, real, P, tr_real, tr_pl = store[("HS8708_kg", "europe_share_pct")]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    s = y.loc[START:END]; ax[0].plot(s.index, s.values, lw=1.3, color="tab:blue")
    ax[0].axvline(BREAK, color="orange", ls=":"); ax[0].set_title("Europe share of HS 8708 import volume (%)"); ax[0].grid(alpha=.25)
    ax[1].hist(P["level"], bins=12, color="lightgray", edgecolor="gray"); ax[1].axvline(real["level"], color="red", lw=2, label=f"real break: {real['level']:.1f} pp")
    ax[1].set_title("Level change: placebo breaks vs real"); ax[1].legend(); ax[1].set_xlabel("pp")
    ax[2].hist(tr_pl.values, bins=10, color="lightgray", edgecolor="gray"); ax[2].axvline(tr_real, color="red", lw=2, label=f"Jan-Mar 2024: {tr_real:.1f} pp")
    ax[2].set_title("Transient window: placebo 3-month windows"); ax[2].legend(); ax[2].set_xlabel("pp vs prior 12 months")
    fig_dir = out.parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(); plt.savefig(fig_dir / "its_figure.png", dpi=140)

    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print("\nPRIMARY RESULTS (level change at Jan 2024, pp for shares / log points for ratio)")
    print(R[R.primary][["series", "outcome", "n_obs", "level_change", "post_trend_per_month", "effect_at_12m", "level_hac_p_descriptive", "n_placebos", "placebo_rank_level_one_sided", "placebo_rank_level_two_sided", "placebo_rank_12m_one_sided"]].round(3).to_string(index=False))
    print("\nSECONDARY")
    print(R[~R.primary][["series", "outcome", "level_change", "post_trend_per_month", "effect_at_12m", "placebo_rank_level_one_sided", "placebo_rank_level_two_sided"]].round(3).to_string(index=False))
    print("\nTRANSIENT WINDOW (Jan-Mar 2024 vs prior 12 months)")
    print(T[["series", "outcome", "deviation", "pre_month_sd", "placebo_window_sd", "placebo_min", "n_placebo_windows", "rank_one_sided", "rank_two_sided"]].round(3).to_string(index=False))
    print("\nSAME-SEASON CHECK: rank of Jan / Jan-Mar 2024 among Januaries 2020-2026 (1 = most negative)")
    print(T[["series", "outcome", "jan_rank_among_years", "janmar_rank_among_years", "n_years_same_season"]].to_string(index=False))
    print("\nSENSITIVITY (primary outcomes)")
    print(pd.DataFrame(sens).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
