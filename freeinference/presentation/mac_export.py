"""Final-presentation experiments for Group 5 (run once on the Mac that holds the data).

Usage (from the repository root, with FREEINFERENCE_DATA_DIR set):
    python freeinference/presentation/mac_export.py   # outputs to $TS_OUT or ./mac_out

What it does (weeks 1-13 only; the test folder is never opened):
  1. Loads the pinned FreeInference processed tables from FREEINFERENCE_DATA_DIR
     (default ~/data/freeinference/bb26cf7).
  2. Exports a compact request table (integer codes instead of identifiers) so the
     aggregate (10-minute server demand) experiments can run elsewhere.
  3. Rebuilds A/L/B/C features, refits the recorded selected models (no reselection)
     and checks the validation reproduction against models.json.
  4. New request-level conditions with the SAME tuning budget (same 4-candidate grid,
     fit weeks 1-9 / holdout week 10, refit on train_target):
       B_T   = B + hour-of-day / day-of-week (UTC)
       B_K1, B_K5, B_K10 = B with session window length K (lags/EWMA over K steps)
  5. Writes validation predictions (float32) and request metrics + session bootstrap CIs.
Outputs go to $TS_OUT (default ./mac_out). Progress is in mac_out/log.txt.
"""
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]  # reference_selection, repo root
OUT = Path(os.environ.get("TS_OUT", "mac_out")).resolve()
OUT.mkdir(exist_ok=True)
LOG = OUT / "log.txt"
STARTED = time.time()


def log(message):
    line = f"[{time.strftime('%H:%M:%S')} +{(time.time() - STARTED) / 60:5.1f}m] {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def status(stage, **extra):
    (OUT / "status.json").write_text(json.dumps({"stage": stage, "minutes": (time.time() - STARTED) / 60, **extra},
                                                ensure_ascii=False, indent=1))


os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
SMOKE = os.environ.get("TS_FINAL_SMOKE") == "1"
BOOT_B = 50 if SMOKE else 2000
if "FREEINFERENCE_DATA_DIR" not in os.environ:
    os.environ["FREEINFERENCE_DATA_DIR"] = str(Path.home() / "data" / "freeinference" / "bb26cf7")

try:
    import numpy as np
    import pandas as pd
    import pyarrow  # noqa: F401
except Exception as error:  # pragma: no cover
    log(f"MISSING PACKAGE: {error!r}. Use the project venv (~/.venvs/ts-freeinference/bin/python).")
    status("failed_import", error=repr(error))
    raise
try:
    import lightgbm as lgb
except Exception:
    lgb = None
EXPORT_ONLY = lgb is None or os.environ.get("TS_FINAL_EXPORT") == "1"

from freeinference import features as F  # noqa: E402
if lgb is not None:
    from freeinference import models as M  # noqa: E402
else:
    M = None
from freeinference.baselines import Baselines, PREDICTION_COLUMNS, QUANTILES, build_history  # noqa: E402
if lgb is not None:
    from freeinference.evaluate import evaluate_predictions, paired_bootstrap  # noqa: E402
from freeinference.loader import data_dir, load_table, weeks  # noqa: E402
from freeinference.split import split_masks  # noqa: E402
from reference_selection import SELECTION, REFERENCE_OVERALL  # noqa: E402
if SMOKE and M is not None:
    M.MAX_ROUNDS = 30
    M.GRID = tuple({"num_leaves": 5, "min_data_in_leaf": 5, "learning_rate": .1, "target_transform": t}
                   for t in ("identity", "log1p"))

KMAX = 10
ALPHA = F.EWMA_ALPHA
ORIG_A, ORIG_L = tuple(F.FEATURE_SETS["A"]), tuple(F.FEATURE_SETS["L"])
ORIG_B, ORIG_C = tuple(F.FEATURE_SETS["B"]), tuple(F.FEATURE_SETS["C"])
ORIG_B_EXTRA = tuple(F.B_EXTRA)
TIME_FEATURES = ("hour_utc", "dow_utc", "is_weekend_utc", "hour_of_week_utc")


def b_extra_for(k):
    extra = []
    for name in ORIG_B_EXTRA:
        if name.startswith(("completion_lag_", "prompt_lag_")):
            continue
        if k == 1 and name in ("completion_ewma", "prompt_ewma", "completion_diff", "prompt_diff"):
            continue
        extra.append(name)
        if name == "turn_step":
            extra.extend(f"{kind}_lag_{lag}" for kind in ("completion", "prompt")
                         for lag in range(1, k + 1) if (kind, lag) != ("completion", 1))
    return tuple(extra)


def ewma_from_lags(frame, kind, k):
    """Same recursion as features._window_ewma over the k most recent completed steps."""
    value = np.full(len(frame), np.nan)
    for lag in range(k, 0, -1):
        item = frame[f"{kind}_lag_{lag}"].to_numpy(dtype=float)
        ok = ~np.isnan(item)
        fresh = ok & np.isnan(value)
        mix = ok & ~np.isnan(value)
        value[fresh] = item[fresh]
        value[mix] = ALPHA * item[mix] + (1 - ALPHA) * value[mix]
    return value


def select_and_refit(rows, frame, masks, name):
    """Identical budget to models.QuantileModels.fit, for an arbitrary column set."""
    y_fit = M._targets(rows, masks.fit_target)
    y_holdout = M._targets(rows, masks.holdout_target)
    y_train = M._targets(rows, masks.train_target)
    encoder = M.FeatureEncoder().fit(frame.loc[masks.fit_target])
    x_fit, x_holdout = encoder.transform(frame.loc[masks.fit_target]), encoder.transform(frame.loc[masks.holdout_target])
    final_encoder = M.FeatureEncoder().fit(frame.loc[masks.train_target])
    x_train = final_encoder.transform(frame.loc[masks.train_target])
    names = [f"f{i}" for i in range(len(frame.columns))]
    categorical = [i for i, col in enumerate(frame.columns) if col in M.CATEGORICAL]
    fitted, selection, importance = {}, {}, {}
    for q, label in zip(QUANTILES, PREDICTION_COLUMNS):
        candidates = []
        for setting in M.GRID:
            transform = setting["target_transform"]
            params = {**M.PARAMETERS, **{k: v for k, v in setting.items() if k != "target_transform"}, "alpha": q}
            target = np.log1p(y_fit) if transform == "log1p" else y_fit
            holdout_target = np.log1p(y_holdout) if transform == "log1p" else y_holdout
            training = lgb.Dataset(x_fit, label=target, feature_name=names, categorical_feature=categorical)
            holdout = lgb.Dataset(x_holdout, label=holdout_target, reference=training,
                                  feature_name=names, categorical_feature=categorical)

            def score(prediction, dataset, transform=transform, q=q):
                return "original_pinball", M.pinball(y_holdout, M.original_scale(prediction, transform), q), False

            model = lgb.train(params, training, num_boost_round=M.MAX_ROUNDS, valid_sets=[holdout], feval=score,
                              callbacks=[lgb.early_stopping(M.EARLY_STOPPING_ROUNDS, first_metric_only=True,
                                                            verbose=False)])
            iterations = int(model.best_iteration)
            loss = M.pinball(y_holdout, M.original_scale(model.predict(x_holdout, num_iteration=iterations,
                                                                        num_threads=M.NUM_THREADS), transform), q)
            candidates.append({"settings": dict(setting), "iterations": iterations, "holdout_pinball": loss})
        best = min(candidates, key=lambda c: c["holdout_pinball"])
        setting = best["settings"]
        target = np.log1p(y_train) if setting["target_transform"] == "log1p" else y_train
        params = {**M.PARAMETERS, **{k: v for k, v in setting.items() if k != "target_transform"}, "alpha": q}
        fitted[label] = lgb.train(params, lgb.Dataset(x_train, label=target, feature_name=names,
                                                      categorical_feature=categorical),
                                  num_boost_round=best["iterations"])
        gain = fitted[label].feature_importance(importance_type="gain")
        total = float(gain.sum()) or 1.0
        ranked = sorted(zip(frame.columns, map(float, gain)), key=lambda item: -item[1])[:15]
        importance[label] = [{"feature": f, "fraction": g / total} for f, g in ranked]
        selection[label] = {**best, "candidates": candidates}
        log(f"  {name}/{label}: {setting['num_leaves']}/{setting['min_data_in_leaf']}/{setting['target_transform']}"
            f" rounds={best['iterations']} holdout={best['holdout_pinball']:.3f}")
    return fitted, final_encoder, selection, importance


def fit_recorded(rows, frame, masks, condition):
    """Refit with the recorded selected settings/iterations (as final.fit_fixed)."""
    y = M._targets(rows, masks.train_target)
    encoder = M.FeatureEncoder().fit(frame.loc[masks.train_target])
    x = encoder.transform(frame.loc[masks.train_target])
    names = [f"f{i}" for i in range(len(frame.columns))]
    categorical = [i for i, col in enumerate(frame.columns) if col in M.CATEGORICAL]
    fitted, selection = {}, {}
    for q, label in zip(QUANTILES, PREDICTION_COLUMNS):
        chosen = SELECTION[condition][label]
        setting = chosen["settings"]
        target = np.log1p(y) if setting["target_transform"] == "log1p" else y
        params = {**M.PARAMETERS, **{k: v for k, v in setting.items() if k != "target_transform"}, "alpha": q}
        fitted[label] = lgb.train(params, lgb.Dataset(x, label=target, feature_name=names,
                                                      categorical_feature=categorical),
                                  num_boost_round=chosen["iterations"])
        selection[label] = chosen
    return fitted, encoder, selection


def predict(fitted, encoder, selection, frame):
    encoded = encoder.transform(frame)
    values = np.column_stack([M.original_scale(fitted[label].predict(encoded, num_threads=M.NUM_THREADS),
                                               selection[label]["settings"]["target_transform"])
                              for label in PREDICTION_COLUMNS])
    return pd.DataFrame(np.sort(values, axis=1), index=frame.index, columns=PREDICTION_COLUMNS)


def main():
    LOG.write_text("", encoding="utf-8")
    log(f"python {platform.python_version()} numpy {np.__version__} pandas {pd.__version__} "
        f"lightgbm {getattr(lgb, '__version__', None)} on {platform.platform()} export_only={EXPORT_ONLY}")
    log(f"data: {data_dir()}  output: {OUT}")
    paths = weeks(data_dir())
    if len(paths) != 13:
        raise ValueError(f"expected 13 public weeks, found {len(paths)}")
    status("loading")

    # ---- features with session window up to KMAX ----
    F.LAG_COUNT = KMAX
    F.B_EXTRA = tuple(["step", "turn_index", "turn_step",
                       *(f"{kind}_lag_{lag}" for kind in ("completion", "prompt") for lag in range(1, KMAX + 1)
                         if (kind, lag) != ("completion", 1)),
                       *[n for n in ORIG_B_EXTRA if n not in ("step", "turn_index", "turn_step")
                         and not n.startswith(("completion_lag_", "prompt_lag_"))]])
    F.FEATURE_SETS = {"A": ORIG_A, "L": ORIG_L, "B": (*ORIG_L, *F.B_EXTRA)}

    weekly, histories, frames, session_frames = [], [], [], []
    extra_cols = ["cache_read_tokens", "prompt_tokens", "model", "step_trigger", "n_messages"]
    for number, path in enumerate(paths, 1):
        t = time.time()
        requests = load_table(path, "requests", F.REQUEST_COLUMNS)
        sessions = load_table(path, "sessions", F.SESSION_COLUMNS)
        calls = load_table(path, "tool_calls", ["session_id", "step", "category", "outcome", "result_tokens"])
        built = F.build_features(requests, sessions, calls)
        rows = requests[["session_id", "step", "start_ms", "end_ms", "link_reason", "model",
                         "completion_tokens", "prompt_tokens", "cache_read_tokens", "step_trigger",
                         "finish_reason"]].copy()
        rows["week"] = number
        rows["harness"] = built["A"].harness.to_numpy()
        histories.append(build_history(rows))
        weekly.append(rows)
        frames.append(built["B"])
        session_frames.append(sessions.assign(week=number))
        log(f"week {number:2d}: {len(rows):,} requests, features in {time.time() - t:.0f}s")
    rows = pd.concat(weekly, ignore_index=True)
    history = pd.concat(histories, ignore_index=True)
    sessions = pd.concat(session_frames, ignore_index=True)
    bk = pd.concat(frames, ignore_index=True)
    del weekly, histories, frames
    rows["account"] = rows[["week", "session_id"]].merge(sessions[["week", "session_id", "user_id"]],
                                                          on=["week", "session_id"], how="left", sort=False,
                                                          validate="many_to_one").user_id.to_numpy()
    parent = rows[["week", "session_id"]].merge(sessions[["week", "session_id", "parent_session_id"]],
                                               on=["week", "session_id"], how="left", sort=False,
                                               validate="many_to_one").parent_session_id

    # ---- export compact request table (no identifiers) ----
    status("export_requests")
    sess_code = pd.factorize(pd.MultiIndex.from_frame(rows[["week", "session_id"]]), sort=False)[0]
    acct_code = pd.factorize(rows.account, sort=False)[0]
    parent_key = pd.MultiIndex.from_arrays([rows.week, parent])
    session_keys = pd.MultiIndex.from_frame(rows[["week", "session_id"]]).unique()
    parent_code = np.where(parent.isna(), -1, session_keys.get_indexer(parent_key))
    compact = pd.DataFrame({
        "week": rows.week.astype("int8"), "sess": sess_code.astype("int32"), "acct": acct_code.astype("int32"),
        "parent_sess": parent_code.astype("int32"),
        "step": rows.step.astype("int32"), "start_ms": rows.start_ms.astype("int64"),
        "end_ms": rows.end_ms.astype("float64"),
        "prompt_tokens": rows.prompt_tokens.astype("float64"),
        "cache_read_tokens": rows.cache_read_tokens.astype("float64"),
        "completion_tokens": rows.completion_tokens.astype("float64"),
        "model": rows.model.astype("string").astype("category"),
        "harness": rows.harness.astype("string").astype("category"),
        "step_trigger": rows.step_trigger.astype("string").astype("category"),
        "finish_reason": rows.finish_reason.astype("string").astype("category"),
        "link_ok": rows.link_reason.isin(F.LINK_REASONS),
        "has_history": bk.completion_lag_1.notna().to_numpy(),
    })
    masks = split_masks(rows)
    compact["is_train_target"] = masks.train_target.to_numpy()
    compact["is_validation"] = masks.validation.to_numpy()
    (OUT / "requests").mkdir(exist_ok=True)
    for number, part in compact.groupby("week", observed=True):
        part.to_parquet(OUT / "requests" / f"requests_w{int(number):02d}.parquet", compression="zstd", index=False)
    log(f"exported compact requests: {len(compact):,} rows")

    # ---- cross-session (C) features ----
    status("cross_features")
    t = time.time()
    cross = F.build_cross_session_features(rows, sessions)
    cross.attrs.clear()
    log(f"C features in {time.time() - t:.0f}s")

    # ---- feature sets ----
    start = pd.to_datetime(rows.start_ms, unit="ms", utc=True)
    timef = pd.DataFrame({"hour_utc": start.dt.hour.to_numpy(), "dow_utc": start.dt.dayofweek.to_numpy(),
                          "is_weekend_utc": (start.dt.dayofweek >= 5).astype(int).to_numpy(),
                          "hour_of_week_utc": (start.dt.dayofweek * 24 + start.dt.hour).to_numpy()},
                         index=rows.index)
    cross_cols = list(cross.columns)

    if EXPORT_ONLY:
        status("export_features")
        meta = pd.DataFrame({"row": np.arange(len(rows), dtype="int32"), "week": rows.week.astype("int8"),
                             "sess": sess_code.astype("int32"), "acct": acct_code.astype("int32"),
                             "session_week": masks.session_week.astype("int8") if hasattr(masks, "session_week") else 0,
                             "is_fit_target": masks.fit_target.to_numpy(), "is_holdout_target": masks.holdout_target.to_numpy(),
                             "is_train_target": masks.train_target.to_numpy(), "is_validation": masks.validation.to_numpy(),
                             "step": rows.step.astype("int32"), "start_ms": rows.start_ms.astype("int64"),
                             "end_ms": rows.end_ms.astype("float64"), "completion_tokens": rows.completion_tokens.astype("float64"),
                             "model": rows.model.astype("string"), "harness": rows.harness.astype("string"),
                             "link_reason": rows.link_reason.astype("string")})
        hist = history.reset_index(drop=True).add_prefix("hist_")
        full = pd.concat([meta, bk.reset_index(drop=True), cross.reset_index(drop=True).add_prefix("") ,
                          hist], axis=1)
        full = full.loc[:, ~full.columns.duplicated()]
        for col in full.columns:
            if full[col].dtype == object:
                full[col] = full[col].astype("string")
        (OUT / "features").mkdir(exist_ok=True)
        for number, part in full.groupby("week", observed=True):
            part.to_parquet(OUT / "features" / f"features_w{int(number):02d}.parquet", compression="zstd", index=False)
            log(f"wrote features week {int(number)}")
        (OUT / "export_info.json").write_text(json.dumps({
            "rows": int(len(full)), "columns": list(full.columns), "lag_count": KMAX,
            "b_extra": list(F.B_EXTRA), "cross_columns": cross_cols, "history_columns": list(hist.columns),
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "minutes": (time.time() - STARTED) / 60}, indent=1))
        status("done_export", minutes=(time.time() - STARTED) / 60)
        log("ALL DONE (features exported; models run in the cloud)")
        return

    def get_set(name):
        if name in ("A", "L"):
            return bk.loc[:, list(ORIG_A if name == "A" else ORIG_L)]
        k = 3 if name in ("B", "C", "B_T") else int(name.split("K")[1])
        cols = list((*ORIG_L, *b_extra_for(k)))
        frame = bk.loc[:, cols].copy()
        if k > 1:
            frame["completion_ewma"] = ewma_from_lags(bk, "completion", k)
            frame["prompt_ewma"] = ewma_from_lags(bk, "prompt", k)
        if name == "B":
            assert tuple(frame.columns) == ORIG_B, "B columns differ from the original B"
        if name == "C":
            frame = pd.concat([frame, cross], axis=1).loc[:, list(ORIG_C)]
        if name == "B_T":
            frame = pd.concat([frame, timef], axis=1)
        return frame

    feature_columns = {}
    validation = rows.loc[masks.validation].copy()
    predictions, selections, importances, timing = {}, {}, {}, {}

    # ---- baselines and recorded A/L/B/C refits ----
    status("recorded_refit")
    baselines = Baselines().fit(rows, history, masks.train_target)
    base, _ = baselines.predict(validation, history.loc[masks.validation])
    predictions.update(base)
    for condition in ("A", "L", "B", "C"):
        t = time.time()
        frame = get_set(condition)
        feature_columns[condition] = list(frame.columns)
        fitted, encoder, selection = fit_recorded(rows, frame, masks, condition)
        predictions[condition] = predict(fitted, encoder, selection, frame.loc[masks.validation])
        del frame, fitted
        timing[condition] = time.time() - t
        log(f"recorded refit {condition} in {timing[condition]:.0f}s")
    reproduction = {}
    quick = evaluate_predictions(validation, {k: predictions[k] for k in ("A", "L", "B", "C")})
    for condition in ("A", "L", "B", "C"):
        mine = quick["overall"]["metrics"][condition]["request"]["mean_pinball"]
        reproduction[condition] = {"mean_pinball": mine, "reference": REFERENCE_OVERALL[condition]["mean_pinball"],
                                   "abs_diff": abs(mine - REFERENCE_OVERALL[condition]["mean_pinball"])}
    log(f"reproduction vs models.json: {json.dumps(reproduction)}")
    write_predictions(validation, predictions)

    # ---- new conditions, same tuning budget ----
    for condition in ("B_T", "B_K1", "B_K5", f"B_K{KMAX}"):
        status(f"select_{condition}", done=list(predictions))
        t = time.time()
        frame = get_set(condition)
        feature_columns[condition] = list(frame.columns)
        fitted, encoder, selection, importance = select_and_refit(rows, frame, masks, condition)
        predictions[condition] = predict(fitted, encoder, selection, frame.loc[masks.validation])
        del frame, fitted
        selections[condition] = {label: {k: v for k, v in s.items()} for label, s in selection.items()}
        importances[condition] = importance
        timing[condition] = time.time() - t
        log(f"selected+refit {condition} in {timing[condition] / 60:.1f} min")
        write_predictions(validation, {condition: predictions[condition]})

    # ---- metrics and session bootstrap ----
    status("metrics")
    metrics = evaluate_predictions(validation, predictions)
    boot = {}
    for target in ("B_T", "B_K1", "B_K5", f"B_K{KMAX}"):
        boot[f"{target}_minus_B"] = paired_bootstrap(validation, {"B": predictions["B"], target: predictions[target]},
                                                     reference="B", B=BOOT_B)
        log(f"bootstrap {target}-B done")
    boot["B_minus_L"] = paired_bootstrap(validation, {"L": predictions["L"], "B": predictions["B"]}, reference="L", B=BOOT_B)
    result = {"python": platform.python_version(), "lightgbm": lgb.__version__, "platform": platform.platform(),
              "validation_rows": int(len(validation)), "reproduction": reproduction,
              "feature_sets": feature_columns,
              "metrics": metrics, "bootstrap": boot, "selection": selections, "importance": importances,
              "timing_seconds": timing, "elapsed_minutes": (time.time() - STARTED) / 60}
    (OUT / "request_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float))
    status("done", minutes=(time.time() - STARTED) / 60)
    log("ALL DONE")


def write_predictions(validation, predictions):
    (OUT / "val_predictions").mkdir(exist_ok=True)
    keys = pd.DataFrame({"row": validation.index.to_numpy().astype("int32")})
    keys.to_parquet(OUT / "val_predictions" / "keys.parquet", index=False)
    for name, frame in predictions.items():
        out = pd.DataFrame({c: frame[c].to_numpy(dtype="float32") for c in PREDICTION_COLUMNS})
        out.to_parquet(OUT / "val_predictions" / f"{name}.parquet", compression="zstd", index=False)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("FAILED:\n" + traceback.format_exc())
        status("failed", error=traceback.format_exc()[-2000:])
        raise
