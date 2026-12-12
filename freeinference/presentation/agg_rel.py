"""LightGBM direct forecast of the window total, on a scale relative to the recent level.
Target: log1p(y) - log1p(base), base = mean of the six most recent windows as known at forecast time.
Level features enter as log-ratios to base, so a tree can follow a level shift it never saw in training.
Same grid, early stopping and holdout as agg.py."""
import sys, json
from pathlib import Path
src = Path(__file__).with_name("agg.py").read_text()
head = src.split("def run_window")[0]
exec(compile(head, "agg_head", "exec"))
import numpy as np, pandas as pd, lightgbm as lgb

def rel_features(f):
    base = f[["lag1_known", "lag2_known", "lag3", "lag4", "lag5", "lag6"]].mean(axis=1)
    lb = np.log1p(base)
    g = pd.DataFrame(index=f.index)
    for c in ["lag1_known", "lag2_known", "lag3", "lag4", "lag5", "lag6", "mean_3_6", "mean_day", "lag_day", "lag_week"]:
        g[c + "_r"] = np.log1p(f[c]) - lb
    cm = np.log1p(f["count_mean_6"])
    for c in ["count_lag1", "count_lag2", "count_lag_day"]:
        g[c + "_r"] = np.log1p(f[c]) - cm
    g["newsess_lag1_r"] = np.log1p(f["newsess_lag1"]) - cm
    g["tok_per_req"] = np.log1p(f["lag3"]) - np.log1p(f["count_lag1"])  # rough size per request
    g["hour"], g["dow"], g["weekend"] = f["hour"], f["dow"], f["weekend"]
    return g, lb.to_numpy()

def run(window_min):
    s = build(window_min); per_day = 1440 // window_min
    f = features(s, per_day)
    t = FIRST_MS + np.arange(len(s)) * window_min * 60000
    ok = f.notna().all(axis=1).to_numpy()
    fit = ok & (t < HOLD_START); hold = ok & (t >= HOLD_START) & (t < VAL_START)
    train = ok & (t < VAL_START); ev = t >= VAL_START
    g, lb = rel_features(f)
    y = s.y.to_numpy(float)
    z = np.log1p(y) - lb
    out, sel = {}, {}
    for q, qn in zip(Q, QN):
        cands = []
        for gr in GRID:
            p = {**PARAMS, **{k: v for k, v in gr.items() if k != "tf"}, "alpha": q}
            dfit = lgb.Dataset(g[fit], z[fit]); dh = lgb.Dataset(g[hold], z[hold], reference=dfit)
            yh, lh = y[hold], lb[hold]
            def fe(pred, ds, q=q, yh=yh, lh=lh):
                return "pin", pinball(yh, np.expm1(pred + lh), q), False
            m = lgb.train(p, dfit, 3000, valid_sets=[dh], feval=fe,
                          callbacks=[lgb.early_stopping(30, first_metric_only=True, verbose=False)])
            it = int(m.best_iteration) or 1
            cands.append((pinball(yh, np.expm1(m.predict(g[hold], num_iteration=it) + lh), q), it, gr))
        loss, it, gr = min(cands, key=lambda c: c[0])
        p = {**PARAMS, **{k: v for k, v in gr.items() if k != "tf"}, "alpha": q}
        m = lgb.train(p, lgb.Dataset(g[train], z[train]), it)
        out[qn] = np.expm1(m.predict(g[ev]) + lb[ev])
        gain = m.feature_importance("gain")
        sel[qn] = {"settings": {k: v for k, v in gr.items() if k != "tf"}, "rounds": it, "holdout_pinball": loss,
                   "top_features": [c for _, c in sorted(zip(-gain, g.columns))][:8]}
    v = np.sort(np.column_stack([np.maximum(np.nan_to_num(out[qn]), 0) for qn in QN]), axis=1)
    sc = score(y[ev], v[:, 0], v[:, 1], v[:, 2]); sc["selection"] = sel
    return sc, (s.index[ev], v)

res = {}
for w in (10, 5, 30, 60):
    sc, (idx, v) = run(w); res[str(w)] = sc
    log(f"window {w}: wape {sc['wape']:.3f} pinball {sc['mean_pinball']:.0f} cov {sc['coverage_80']:.3f} bias {sc['bias']:.0f}")
    if w == 10:
        pd.DataFrame({"LightGBM relative|P10": v[:, 0], "LightGBM relative|P50": v[:, 1], "LightGBM relative|P90": v[:, 2]},
                     index=idx).to_parquet(OUT / "series_10min_rel.parquet")
json.dump(res, open(OUT / "agg_rel_results.json", "w"), indent=1)
log("done")
