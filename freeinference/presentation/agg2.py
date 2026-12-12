"""Request-sum vs direct forecast, why the request gain vanishes, cross-session independence, capacity planning.

usage: python agg2.py <cloud_models out> <agg out>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CM, AG = Path(sys.argv[1]), Path(sys.argv[2])
FIRST_MS = 1778976000000
W = 600000
rng = np.random.default_rng(20261109)
HAVE_VP = (CM / "val_request_predictions.parquet").exists()
vp = pd.read_parquet(CM / "val_request_predictions.parquet") if HAVE_VP else pd.DataFrame({"start_ms": [], "completion_tokens": []})
series = pd.read_parquet(AG / "series_10min_eval.parquet")
if (AG / "series_10min_rel.parquet").exists():
    series = series.join(pd.read_parquet(AG / "series_10min_rel.parquet"))
TRAIN_PEAK = None
if len(sys.argv) > 3:  # mac_out: training-period peak for an honest static plan
    _r = pd.concat([pd.read_parquet(q, columns=["start_ms", "completion_tokens"])
                    for q in sorted((Path(sys.argv[3]) / "requests").glob("*.parquet"))])
    _r = _r[(_r.start_ms >= FIRST_MS) & (_r.start_ms < FIRST_MS + 10 * 7 * 86400000)]
    TRAIN_PEAK = float(np.bincount(((_r.start_ms - FIRST_MS) // W).to_numpy(), _r.completion_tokens.to_numpy(float)).max())
t0 = int(series.index[0].value // 10 ** 6) if series.index[0].value > 10 ** 15 else int(series.index[0].value)
start_bin = (pd.Timestamp(series.index[0]).value // 10 ** 6 - FIRST_MS) // W
vp["bin"] = (vp.start_ms - FIRST_MS) // W - start_bin
vp = vp[(vp.bin >= 0) & (vp.bin < len(series))]
nb = len(series)
y = series.y.to_numpy()
res = {"bins": nb, "validation_requests_in_series": int(len(vp)),
       "share_of_series_tokens_from_validation_rows": float(vp.completion_tokens.sum() / y.sum())}


def score(yy, lo, mid, hi):
    e = mid - yy
    pin = lambda p, q: np.maximum(q * (yy - p), (q - 1) * (yy - p)).mean()
    return {"mae": float(np.abs(e).mean()), "wape": float(np.abs(e).sum() / yy.sum()), "bias": float(e.mean()),
            "coverage_80": float(((lo <= yy) & (yy <= hi)).mean()), "mean_width": float((hi - lo).mean()),
            "mean_pinball": float((pin(lo, .1) + pin(mid, .5) + pin(hi, .9)) / 3)}


names = [c.split("|")[0] for c in vp.columns if c.endswith("|P50")]
b = vp.bin.to_numpy()
summ = {}
for n in names:
    lo, mid, hi = (np.bincount(b, vp[f"{n}|{q}"].to_numpy(float), nb) for q in ("P10", "P50", "P90"))
    pt_mean = np.bincount(b, (.3 * vp[f"{n}|P10"] + .4 * vp[f"{n}|P50"] + .3 * vp[f"{n}|P90"]).to_numpy(float), nb)
    # independence interval: sum of means +- 1.2816 * sqrt(sum sigma^2), sigma from P10-P90 width
    sig = ((vp[f"{n}|P90"] - vp[f"{n}|P10"]) / 2.5631).to_numpy(float)
    sd = np.sqrt(np.bincount(b, sig ** 2, nb))
    summ[n] = {"sum_of_P50 (comonotone P10/P90)": score(y, lo, mid, hi),
               "sum_of_means (independent sessions)": score(y, np.maximum(pt_mean - 1.2816 * sd, 0), pt_mean,
                                                            pt_mean + 1.2816 * sd)}
    series[f"reqsum_{n}|P10"], series[f"reqsum_{n}|P50"], series[f"reqsum_{n}|P90"] = lo, mid, hi
    series[f"reqmean_{n}|P50"] = pt_mean
    series[f"reqmean_{n}|P10"] = np.maximum(pt_mean - 1.2816 * sd, 0)
    series[f"reqmean_{n}|P90"] = pt_mean + 1.2816 * sd
res["request_sum"] = summ

# ---- why the request-level gain disappears: variance decomposition of the window total
cnt = series["count"].to_numpy(float)
nz = cnt > 0
mean_per_req = y[nz].sum() / cnt[nz].sum()
r2_count = 1 - ((y - cnt * mean_per_req) ** 2).sum() / ((y - y.mean()) ** 2).sum()
yv = vp.completion_tokens.to_numpy(float)
top = np.sort(yv)[::-1]
res["why"] = {} if not HAVE_VP else {
    "r2_total_explained_by_arrival_count_only": float(r2_count),
    "corr_total_vs_count": float(np.corrcoef(y, cnt)[0, 1]),
    "share_tokens_top1pct_requests": float(top[: max(1, len(top) // 100)].sum() / top.sum()),
    "share_tokens_top10pct_requests": float(top[: max(1, len(top) // 10)].sum() / top.sum()),
    "mean_over_median_request_tokens": float(yv.mean() / np.median(yv)),
    "B_sumP50_over_actual": float(series["reqsum_B|P50"].sum() / y.sum()) if "B" in names else None,
    "B_summean_over_actual": float(series["reqmean_B|P50"].sum() / y.sum()) if "B" in names else None,
}
# request-level error vs aggregate error per condition (P50 abs error summed vs |sum error|)
cmp = {}
for n in names:
    e = (vp[f"{n}|P50"] - vp.completion_tokens).to_numpy(float)
    cmp[n] = {"request_mae": float(np.abs(e).mean()),
              "window_abs_error_mean": float(np.abs(np.bincount(b, e, nb)).mean()),
              "cancellation_ratio": float(np.abs(np.bincount(b, e, nb)).sum() / np.bincount(b, np.abs(e), nb).sum())}
res["error_cancellation"] = cmp

# ---- cross-session independence test (B residuals, standardized on log scale)
if "B" in names:
    lp = lambda c: np.log1p(np.maximum(vp[c].to_numpy(float), 0))
    z = (np.log1p(yv) - lp("B|P50")) / np.maximum((lp("B|P90") - lp("B|P10")) / 2.5631, 1e-6)
    z = z - z.mean()
    df = pd.DataFrame({"bin": b, "sess": vp.sess.to_numpy(), "z": z, "acct": vp.acct.to_numpy()})
    unit = df.groupby(["bin", "sess"], sort=False).agg(z=("z", "mean"), acct=("acct", "first")).reset_index()
    ub, uz = unit.bin.to_numpy(), unit.z.to_numpy()

    def cross_stat(bins, zz):
        s1 = np.bincount(bins, zz, nb)
        s2 = np.bincount(bins, zz ** 2, nb)
        m = np.bincount(bins, minlength=nb)
        pairs = (m * (m - 1)).sum()
        return float(((s1 ** 2 - s2).sum()) / pairs / (zz ** 2).mean()) if pairs else float("nan")
    obs = cross_stat(ub, uz)
    null = np.array([cross_stat(ub, rng.permutation(uz)) for _ in range(500)])
    # same test with different accounts only (removes one user's parallel sessions)
    other = []
    res["independence"] = {
        "unit": "session x 10-min window, mean standardized log residual of model B",
        "units": int(len(unit)), "windows_with_2plus_sessions": int((np.bincount(ub, minlength=nb) >= 2).sum()),
        "mean_cross_session_correlation": obs,
        "permutation_null_mean": float(null.mean()), "permutation_null_95": [float(np.quantile(null, .025)), float(np.quantile(null, .975))],
        "p_value": float((np.abs(null - null.mean()) >= abs(obs - null.mean())).mean()),
    }
    # account-level: correlation between sessions of DIFFERENT accounts in same window
    ua = unit.groupby(["bin", "acct"]).z.mean().reset_index()
    obs_a = cross_stat(ua.bin.to_numpy(), ua.z.to_numpy())
    null_a = np.array([cross_stat(ua.bin.to_numpy(), rng.permutation(ua.z.to_numpy())) for _ in range(500)])
    res["independence"]["across_accounts_correlation"] = obs_a
    res["independence"]["across_accounts_null_95"] = [float(np.quantile(null_a, .025)), float(np.quantile(null_a, .975))]
    res["independence"]["across_accounts_p_value"] = float((np.abs(null_a - null_a.mean()) >= abs(obs_a - null_a.mean())).mean())
    # variance of window residual total vs independence assumption (raw token scale)
    mu = (.3 * vp["B|P10"] + .4 * vp["B|P50"] + .3 * vp["B|P90"]).to_numpy(float)
    sig = ((vp["B|P90"] - vp["B|P10"]) / 2.5631).to_numpy(float)
    R = np.bincount(b, yv - mu, nb)
    V = np.bincount(b, sig ** 2, nb)
    sess_R = df.assign(r=yv - mu).groupby(["bin", "sess"]).r.sum().reset_index()
    within = np.bincount(sess_R.bin.to_numpy(), sess_R.r.to_numpy() ** 2, nb)
    res["independence"]["variance_ratio_observed_vs_independent_requests"] = float((R ** 2).sum() / V.sum())
    res["independence"]["share_of_window_variance_from_cross_session_terms"] = float(1 - within.sum() / (R ** 2).sum())

# ---- capacity planning
UNIT = 30000.0  # assumed: one serving replica sustains ~50 output tokens/s = 30,000 tokens per 10 min
need = np.ceil(y / UNIT)


def plan_eval(p):
    plan = np.ceil(np.maximum(p, 0) / UNIT)
    over = np.maximum(plan - need, 0)
    under = np.maximum(need - plan, 0)
    short = np.maximum(y - plan * UNIT, 0)
    return {"server_windows": float(plan.sum()), "over_server_windows": float(over.sum()),
            "over_pct_of_needed": float(over.sum() / need.sum()),
            "under_windows_pct": float((under > 0).mean()), "under_server_windows": float(under.sum()),
            "unserved_tokens_pct": float(short.sum() / y.sum()),
            "idle_capacity_pct": float((plan * UNIT - np.minimum(y, plan * UNIT)).sum() / (plan * UNIT).sum())
            if plan.sum() else None}


cols = [c for c in series.columns if c.endswith("|P50") or c.endswith("|P90")]
cap = {"assumption": f"1 server = {int(UNIT):,} output tokens per 10 min (~50 tokens/s); need = ceil(actual/unit)",
       "needed_server_windows": float(need.sum()),
       "static_peak_oracle (validation max)": plan_eval(np.full(nb, np.quantile(y, 1.0)))}
if TRAIN_PEAK is not None:
    cap["train_peak_tokens"] = TRAIN_PEAK
    cap["static_peak_train (weeks 1-10 max)"] = plan_eval(np.full(nb, TRAIN_PEAK))
for c in cols:
    cap[c] = plan_eval(series[c].to_numpy(float))
res["capacity"] = cap
# trade-off curve: LightGBM direct P50 inflated by margin, plus quantile plans
lg = "LightGBM direct (P10/P50/P90)"
curve = []
for name in ("LightGBM relative", lg, "last_value (known part)", "seasonal_naive_week", "ETS (Holt-Winters, log)"):
    if f"{name}|P50" not in series:
        continue
    for m in (0, .1, .25, .5, .75, 1, 1.5, 2, 3):
        e = plan_eval(series[f"{name}|P50"].to_numpy(float) * (1 + m))
        curve.append({"model": name, "margin": m, **e})
res["capacity_curve"] = curve
series.to_parquet(AG / "series_10min_eval_full.parquet")
(AG / "agg2_results.json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps({k: res[k] for k in ("why", "independence") if k in res}, indent=1, default=float)[:3000])
