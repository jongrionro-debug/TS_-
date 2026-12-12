"""Aggregate (server-wide) demand experiments from the Mac export.

Inputs:  <mac_out>/requests/*.parquet, <mac_out>/val_predictions/*.parquet, request_results.json
Outputs: <out>/agg_results.json, <out>/series_10min.parquet, figures under <out>/fig/

Principles
* Target: total completion tokens of ALL requests that START in a UTC window (same rule as the mid-term).
* One-step-ahead forecast issued at window start t. A past window's total is only known for
  requests that had ENDED before t (exact availability via end-time delay), plus arrival counts.
* Fit weeks 1-9, holdout week 10 for every tuning choice, refit weeks 1-10, evaluate weeks 11-13.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore")
MAC = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
FIRST_MS = 1778976000000  # 2026-05-17 00:00 UTC
WEEK_MS = 7 * 86400000
VAL_START = FIRST_MS + 10 * WEEK_MS
HOLD_START = FIRST_MS + 9 * WEEK_MS
END_MS = FIRST_MS + 13 * WEEK_MS
Q = (.1, .5, .9)
QN = ("P10", "P50", "P90")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


req = pd.concat([pd.read_parquet(p) for p in sorted((MAC / "requests").glob("*.parquet"))], ignore_index=True)
req = req[(req.start_ms >= FIRST_MS) & (req.start_ms < END_MS)].reset_index(drop=True)
log(f"requests {len(req):,}")


# ------------------------------------------------------------------ series builders
def build(window_min):
    w = window_min * 60000
    n = (END_MS - FIRST_MS) // w
    b = ((req.start_ms - FIRST_MS) // w).to_numpy()
    tok = req.completion_tokens.to_numpy(float)
    end = req.end_ms.to_numpy(float)
    # delay d = index of the window in which the request ended minus its start window
    eb = np.where(np.isfinite(end), (end - FIRST_MS) // w, np.inf)
    d = eb - b
    y = np.bincount(b, tok, n)
    cnt = np.bincount(b, minlength=n).astype(float)
    known = {}
    for k in (1, 2, 3):  # value of window s that is known k windows later: requests with d < k
        known[k] = np.bincount(b, np.where(d < k, tok, 0), n)
    sess_start = req.groupby("sess").start_ms.transform("min").to_numpy() == req.start_ms.to_numpy()
    new_sess = np.bincount(b, sess_start.astype(float), n)
    followup = np.bincount(b, (req.step.to_numpy() > 0).astype(float), n)
    prompt = np.bincount(b, req.prompt_tokens.to_numpy(float), n)
    idx = pd.to_datetime(FIRST_MS + np.arange(n) * w, unit="ms", utc=True)
    return pd.DataFrame({"y": y, "count": cnt, "known1": known[1], "known2": known[2], "known3": known[3],
                         "new_sessions": new_sess, "followups": followup, "prompt": prompt}, index=idx)


def features(s, per_day):
    """Forecast-time features for window t, using only what is known at t's start."""
    f = pd.DataFrame(index=s.index)
    f["lag1_known"] = s.known1.shift(1)
    f["lag2_known"] = s.known2.shift(2)
    for k in range(3, 7):
        f[f"lag{k}"] = s.y.shift(k)
    f["count_lag1"] = s["count"].shift(1)
    f["count_lag2"] = s["count"].shift(2)
    f["newsess_lag1"] = s.new_sessions.shift(1)
    f["prompt_lag1"] = s.prompt.shift(1)
    f["mean_3_6"] = s.y.shift(3).rolling(4).mean()
    f["mean_day"] = s.y.shift(3).rolling(per_day).mean()
    f["count_mean_6"] = s["count"].shift(1).rolling(6).mean()
    f["lag_day"] = s.y.shift(per_day)
    f["lag_week"] = s.y.shift(7 * per_day)
    f["count_lag_day"] = s["count"].shift(per_day)
    f["hour"] = s.index.hour + s.index.minute / 60
    f["dow"] = s.index.dayofweek
    f["weekend"] = (s.index.dayofweek >= 5).astype(int)
    return f


def pinball(y, p, q):
    r = y - p
    return np.maximum(q * r, (q - 1) * r).mean()


def score(y, lo, mid, hi):
    e = mid - y
    return {"mae": float(np.abs(e).mean()), "wape": float(np.abs(e).sum() / y.sum()), "bias": float(e.mean()),
            "rmse": float(np.sqrt((e ** 2).mean())),
            "coverage_80": float(((lo <= y) & (y <= hi)).mean()), "mean_width": float((hi - lo).mean()),
            "mean_pinball": float(np.mean([pinball(y, lo, .1), pinball(y, mid, .5), pinball(y, hi, .9)]))}


def residual_band(y_fit, p_fit, p_eval, log_scale=True):
    """Empirical P10/P90 around a point forecast, residual quantiles from the holdout/fit period."""
    if log_scale:
        r = np.log1p(y_fit) - np.log1p(np.maximum(p_fit, 0))
        r = r[np.isfinite(r)]
        lo, hi = np.quantile(r, [.1, .9])
        base = np.log1p(np.maximum(p_eval, 0))
        return np.expm1(base + lo), np.expm1(base + hi)
    r = y_fit - p_fit
    lo, hi = np.quantile(r[np.isfinite(r)], [.1, .9])
    return np.maximum(p_eval + lo, 0), p_eval + hi


GRID = [{"num_leaves": l, "min_data_in_leaf": m, "learning_rate": .05, "tf": t}
        for l, m in ((15, 20), (31, 50)) for t in ("identity", "log1p")]
PARAMS = {"objective": "quantile", "metric": "None", "seed": 20261109, "deterministic": True,
          "force_col_wise": True, "num_threads": 4, "verbosity": -1}


def lgb_direct(f, y, fit, hold, train, ev):
    out, sel = {}, {}
    for q, qn in zip(Q, QN):
        cands = []
        for g in GRID:
            tf = g["tf"]
            tr = lambda v: np.log1p(v) if tf == "log1p" else v
            inv = lambda v: np.expm1(v) if tf == "log1p" else v
            p = {**PARAMS, **{k: v for k, v in g.items() if k != "tf"}, "alpha": q}
            dfit = lgb.Dataset(f[fit], tr(y[fit]))
            dhold = lgb.Dataset(f[hold], tr(y[hold]), reference=dfit)
            yh = y[hold]

            def fe(pred, ds, inv=inv, q=q):
                return "pin", pinball(yh, inv(pred), q), False
            m = lgb.train(p, dfit, 3000, valid_sets=[dhold], feval=fe,
                          callbacks=[lgb.early_stopping(30, first_metric_only=True, verbose=False)])
            it = int(m.best_iteration) or 1
            cands.append((pinball(yh, inv(m.predict(f[hold], num_iteration=it)), q), it, g))
        loss, it, g = min(cands, key=lambda c: c[0])
        tf = g["tf"]
        p = {**PARAMS, **{k: v for k, v in g.items() if k != "tf"}, "alpha": q}
        m = lgb.train(p, lgb.Dataset(f[train], np.log1p(y[train]) if tf == "log1p" else y[train]), it)
        pr = m.predict(f[ev])
        out[qn] = np.expm1(pr) if tf == "log1p" else pr
        gain = m.feature_importance("gain")
        sel[qn] = {"settings": {k: v for k, v in g.items()}, "rounds": it, "holdout_pinball": loss,
                   "top_features": [c for _, c in sorted(zip(-gain, f.columns))][:8]}
    v = np.sort(np.column_stack([np.maximum(out[qn], 0) for qn in QN]), axis=1)
    return v[:, 0], v[:, 1], v[:, 2], sel


def run_window(window_min, with_classical=True):
    s = build(window_min)
    per_day = 1440 // window_min
    f = features(s, per_day)
    t = FIRST_MS + np.arange(len(s)) * window_min * 60000
    y = s.y.to_numpy()
    valid = f.lag_week.notna().to_numpy()  # need one week of history
    fit = valid & (t < HOLD_START)
    hold = (t >= HOLD_START) & (t < VAL_START)
    train = valid & (t < VAL_START)
    ev = t >= VAL_START
    ye = y[ev]
    res, preds = {}, {}

    def add(name, lo, mid, hi):
        res[name] = score(ye, lo, mid, hi)
        preds[name] = (lo, mid, hi)

    # simple baselines: bands from holdout-week residuals (no validation data used)
    simple = {
        "last_value (known part)": f.lag1_known.to_numpy(),
        "last_complete (t-2)": f.lag2_known.to_numpy(),
        "count_x_mean (t-1 arrivals)": (f.count_lag1 * (s.y.shift(3).rolling(7 * per_day).sum()
                                                         / s["count"].shift(3).rolling(7 * per_day).sum())).to_numpy(),
        "seasonal_naive_day": f.lag_day.to_numpy(),
        "seasonal_naive_week": f.lag_week.to_numpy(),
        "moving_avg_1h": s.y.shift(3).rolling(max(1, 60 // window_min)).mean().to_numpy()
        if window_min <= 60 else f.lag_day.to_numpy(),
        "moving_avg_day": f.mean_day.to_numpy(),
    }
    for name, p in simple.items():
        p = np.nan_to_num(p, nan=np.nanmean(y[train]))
        lo, hi = residual_band(y[hold], p[hold], p[ev])
        add(name, lo, p[ev], hi)

    # ETS and ARIMA-with-Fourier (classical; one-step-ahead filtering with parameters fixed on train)
    if with_classical:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        ly = np.log1p(y)
        try:
            tr_idx = np.where(t < VAL_START)[0]
            # Holt-Winters on log1p, additive daily seasonality, fitted on weeks 1-10
            hw = ExponentialSmoothing(ly[tr_idx], trend=None, seasonal="add", seasonal_periods=per_day,
                                      initialization_method="estimated").fit(optimized=True)
            a, g_ = hw.params["smoothing_level"], hw.params["smoothing_seasonal"]
            n_tr = len(tr_idx)
            level = float(hw.level[-1])
            seas = np.asarray(hw.season, dtype=float)[-per_day:]
            buf = np.empty(per_day)
            for j in range(per_day):
                buf[(n_tr - per_day + j) % per_day] = seas[j]
            fc = np.empty(len(ly) - n_tr)
            for j, i in enumerate(range(n_tr, len(ly))):
                slot = i % per_day
                fc[j] = level + buf[slot]
                obs = ly[i]  # becomes known after window i closes
                new_level = a * (obs - buf[slot]) + (1 - a) * level
                buf[slot] = g_ * (obs - new_level) + (1 - g_) * buf[slot]
                level = new_level
            fc = fc[ev[n_tr:]]
            # residual band from in-sample one-step errors on week 10
            ins = hw.fittedvalues
            r = ly[tr_idx][-7 * per_day:] - ins[-7 * per_day:]
            lo_r, hi_r = np.quantile(r, [.1, .9])
            add("ETS (Holt-Winters, log)", np.expm1(fc + lo_r), np.expm1(fc), np.expm1(fc + hi_r))
            res["ETS (Holt-Winters, log)"]["note"] = "state updated with each newly observed window (y_{t-1} assumed known)"
        except Exception as e:  # pragma: no cover
            res["ETS (Holt-Winters, log)"] = {"error": repr(e)}
        try:
            k_day, k_week = 3, 2
            tt = np.arange(len(ly))
            ex = np.column_stack([fn(2 * np.pi * j * tt / P) for P, K in ((per_day, k_day), (7 * per_day, k_week))
                                  for j in range(1, K + 1) for fn in (np.sin, np.cos)])
            tr_idx = np.where(t < VAL_START)[0]
            m = SARIMAX(ly[tr_idx], exog=ex[tr_idx], order=(2, 0, 1), trend="c").fit(disp=False, maxiter=200)
            full = SARIMAX(ly, exog=ex, order=(2, 0, 1), trend="c").filter(m.params)
            pr = full.predict()  # one-step-ahead predictions using params fixed on train
            fc = pr[ev]
            r = ly[tr_idx][-7 * per_day:] - m.fittedvalues[-7 * per_day:]
            lo_r, hi_r = np.quantile(r, [.1, .9])
            add("ARIMA(2,0,1)+Fourier (log)", np.expm1(fc + lo_r), np.expm1(fc), np.expm1(fc + hi_r))
            res["ARIMA(2,0,1)+Fourier (log)"]["note"] = "y_{t-1} assumed fully known"
        except Exception as e:  # pragma: no cover
            res["ARIMA(2,0,1)+Fourier (log)"] = {"error": repr(e)}

    lo, mid, hi, sel = lgb_direct(f, y, fit, hold, train, ev)
    add("LightGBM direct (P10/P50/P90)", lo, mid, hi)
    res["LightGBM direct (P10/P50/P90)"]["selection"] = sel
    return s, f, ev, res, preds


summary = {"requests": int(len(req)), "windows": {}}
series10 = None
for wmin in (10, 5, 30, 60):
    log(f"window {wmin} min")
    s, f, ev, res, preds = run_window(wmin, with_classical=True)
    summary["windows"][wmin] = {"bins_eval": int(ev.sum()), "mean_actual": float(s.y[ev].mean()), "models": res}
    if wmin == 10:
        series10 = s.loc[ev].copy()
        for name, (lo, mid, hi) in preds.items():
            series10[f"{name}|P10"], series10[f"{name}|P50"], series10[f"{name}|P90"] = lo, mid, hi
        # tokens unknown at forecast time
        full = s.y.to_numpy()
        summary["availability_10min"] = {
            "share_of_tokens_known_1_window_later": float(s.known1.sum() / full.sum()),
            "share_known_2_windows_later": float(s.known2.sum() / full.sum()),
            "share_known_3_windows_later": float(s.known3.sum() / full.sum())}
    log(json.dumps({k: (v.get("wape"), v.get("coverage_80")) for k, v in res.items()}))

series10.to_parquet(OUT / "series_10min_eval.parquet")
(OUT / "agg_results.json").write_text(json.dumps(summary, indent=1, default=float))
log("done")
