"""Request-level models in the cloud from the Mac feature export (same code paths as the repo).

usage: python cloud_models.py <mac_out dir> <out dir> [smoke]
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]  # reference_selection, repo root
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import lightgbm as lgb  # noqa: E402

MAC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SMOKE = len(sys.argv) > 3
OUT.mkdir(parents=True, exist_ok=True)
src = (HERE / "mac_export.py").read_text(encoding="utf-8")
head = src.split("def main():")[0]
head = head.replace('OUT = Path(os.environ.get("TS_OUT", "mac_out")).resolve()', f'OUT = Path({str(OUT)!r})')
ns = {"__name__": "ts_final_lib", "__file__": str(HERE / "mac_export.py")}
import os  # noqa: E402
if SMOKE:
    os.environ["TS_FINAL_SMOKE"] = "1"
exec(compile(head, "ts_final_lib", "exec"), ns)
log, M = ns["log"], ns["M"]
from freeinference.baselines import Baselines, PREDICTION_COLUMNS  # noqa: E402
from freeinference.evaluate import evaluate_predictions, paired_bootstrap  # noqa: E402

info = json.loads((MAC / "export_info.json").read_text())
full = pd.concat([pd.read_parquet(p) for p in sorted((MAC / "features").glob("*.parquet"))], ignore_index=True)
full = full.sort_values("row").reset_index(drop=True)
log(f"loaded export {full.shape}")
for col in full.columns:  # restore object dtype for categorical/text columns (as built on the Mac)
    if str(full[col].dtype) in ("string", "str"):
        full[col] = full[col].astype(object).where(full[col].notna(), None)

rows = pd.DataFrame({"week": full.week.astype(int), "session_id": full.sess.astype(int), "step": full.step,
                     "start_ms": full.start_ms, "end_ms": full.end_ms, "link_reason": full.link_reason,
                     "model": full.model, "completion_tokens": full.completion_tokens, "harness": full.harness})
masks = SimpleNamespace(fit_target=full.is_fit_target.to_numpy(bool), holdout_target=full.is_holdout_target.to_numpy(bool),
                        train_target=full.is_train_target.to_numpy(bool), validation=full.is_validation.to_numpy(bool))
for k in ("fit_target", "holdout_target", "train_target", "validation"):
    setattr(masks, k, pd.Series(getattr(masks, k), index=rows.index))
history = pd.DataFrame({c.removeprefix("hist_"): full[c] for c in info["history_columns"]}, index=rows.index)
ORIG_A, ORIG_L, ORIG_B, ORIG_C = ns["ORIG_A"], ns["ORIG_L"], ns["ORIG_B"], ns["ORIG_C"]
b_extra_for, ewma_from_lags = ns["b_extra_for"], ns["ewma_from_lags"]
start = pd.to_datetime(rows.start_ms, unit="ms", utc=True)
timef = pd.DataFrame({"hour_utc": start.dt.hour.to_numpy(), "dow_utc": start.dt.dayofweek.to_numpy(),
                      "is_weekend_utc": (start.dt.dayofweek >= 5).astype(int).to_numpy(),
                      "hour_of_week_utc": (start.dt.dayofweek * 24 + start.dt.hour).to_numpy()}, index=rows.index)
cross_cols = info["cross_columns"]


def get_set(name):
    if name in ("A", "L"):
        return full.loc[:, list(ORIG_A if name == "A" else ORIG_L)]
    k = 3 if name in ("B", "C", "B_T") else int(name.split("K")[1])
    frame = full.loc[:, list((*ORIG_L, *b_extra_for(k)))].copy()
    if k > 1:
        frame["completion_ewma"] = ewma_from_lags(full, "completion", k)
        frame["prompt_ewma"] = ewma_from_lags(full, "prompt", k)
    if name == "B":
        assert tuple(frame.columns) == ORIG_B
    if name == "C":
        frame = pd.concat([frame, full[cross_cols]], axis=1).loc[:, list(ORIG_C)]
    if name == "B_T":
        frame = pd.concat([frame, timef], axis=1)
    return frame


val = masks.validation.to_numpy()


def write_predictions(validation, predictions):
    (OUT / "val_predictions").mkdir(exist_ok=True)
    for name, frame in predictions.items():
        pd.DataFrame({c: frame[c].to_numpy(dtype="float32") for c in PREDICTION_COLUMNS}).to_parquet(
            OUT / "val_predictions" / f"{name}.parquet", compression="zstd", index=False)


def dump_keys():
    # validation predictions with keys for aggregate analysis
    keys = full.loc[val, ["row", "sess", "acct", "start_ms", "end_ms", "completion_tokens", "step", "model", "harness"]]
    keys = keys.reset_index(drop=True)
    for name, fr in preds.items():
        for q in PREDICTION_COLUMNS:
            keys[f"{name}|{q}"] = fr[q].to_numpy(np.float32)
    keys.to_parquet(OUT / "val_request_predictions.parquet", compression="zstd")


validation = rows.loc[val].copy()
preds, selections, importances, timing, feature_columns = {}, {}, {}, {}, {}
base, _ = Baselines().fit(rows, history, masks.train_target).predict(validation, history.loc[val])
preds.update(base)
for c in ("A", "L", "B", "C"):
    t = time.time()
    frame = get_set(c)
    feature_columns[c] = list(frame.columns)
    fitted, enc, sel = ns["fit_recorded"](rows, frame, masks, c)
    preds[c] = ns["predict"](fitted, enc, sel, frame.loc[val])
    timing[c] = time.time() - t
    log(f"recorded refit {c}: {timing[c]:.0f}s")
quick = evaluate_predictions(validation, {k: preds[k] for k in ("A", "L", "B", "C")})
repro = {c: {"mean_pinball": quick["overall"]["metrics"][c]["request"]["mean_pinball"],
             "reference": ns["REFERENCE_OVERALL"][c]["mean_pinball"]} for c in ("A", "L", "B", "C")}
log(f"reproduction: {repro}")
(OUT / "reproduction.json").write_text(json.dumps(repro, indent=1))
write_predictions(validation, preds)
dump_keys()
log("early request predictions written")

for c in ("B_T", "B_K1", "B_K5", "B_K10"):
    t = time.time()
    frame = get_set(c)
    feature_columns[c] = list(frame.columns)
    fitted, enc, sel, imp = ns["select_and_refit"](rows, frame, masks, c)
    preds[c] = ns["predict"](fitted, enc, sel, frame.loc[val])
    selections[c], importances[c], timing[c] = sel, imp, time.time() - t
    write_predictions(validation, {c: preds[c]})
    log(f"selected {c}: {timing[c] / 60:.1f} min")

metrics = evaluate_predictions(validation, preds)
B = 50 if SMOKE else 2000
boot = {f"{c}_minus_B": paired_bootstrap(validation, {"B": preds["B"], c: preds[c]}, reference="B", B=B)
        for c in ("B_T", "B_K1", "B_K5", "B_K10")}
boot["B_minus_L"] = paired_bootstrap(validation, {"L": preds["L"], "B": preds["B"]}, reference="L", B=B)
boot["C_minus_B"] = paired_bootstrap(validation, {"B": preds["B"], "C": preds["C"]}, reference="B", B=B)
(OUT / "request_results.json").write_text(json.dumps({
    "validation_rows": int(val.sum()), "reproduction": repro, "feature_sets": feature_columns, "metrics": metrics,
    "bootstrap": boot, "selection": selections, "importance": importances, "timing_seconds": timing,
    "lightgbm": lgb.__version__}, indent=1, default=float))
dump_keys()
log("cloud models done")
