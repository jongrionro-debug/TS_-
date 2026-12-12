"""10-minute series for the operator mockup and slides (aggregates only, validation weeks 11-13).

usage: python cap_data.py <agg out> <out json>
Needs series_10min_eval_full.parquet and agg2_results.json written by agg2.py.
"""
import json
import sys
from pathlib import Path

import pandas as pd

AG, OUT = Path(sys.argv[1]), Path(sys.argv[2])
s = pd.read_parquet(AG / "series_10min_eval_full.parquet")
peak = json.loads((AG / "agg2_results.json").read_text())["capacity"]["train_peak_tokens"]
cols = {"y": "y", "p10": "LightGBM relative|P10", "p50": "LightGBM relative|P50",
        "p90": "LightGBM relative|P90", "lv": "last_value (known part)|P50"}
out = {"t0": int(s.index[0].value // 10**6)}
out.update({k: [int(round(v)) for v in s[c]] for k, c in cols.items()})
out["train_peak"] = peak
OUT.write_text(json.dumps(out, separators=(",", ":")))
print(OUT, len(out["y"]))
