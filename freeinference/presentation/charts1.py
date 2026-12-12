import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fonts import FAMILY
# usage: python charts1.py <agg out> <mac_out> <fig dir>
A, MAC, FIG = (Path(a) for a in sys.argv[1:4])
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": FAMILY, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": "#444444", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .8, "axes.axisbelow": True})
BLUE, ORANGE, AQUA, VIOLET, INK, GRAY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#191919", "#8a8a8a"
s = pd.read_parquet(A / "series_10min_eval.parquet").join(pd.read_parquet(A / "series_10min_rel.parquet"))
s.index = s.index.tz_convert("UTC")
# --- A: one weekday
day = s.loc["2026-08-05 06:00":"2026-08-05 17:59"]  # Wednesday, week 12, 12 hours
x = day.index.hour + day.index.minute / 60
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
ax.fill_between(x, day["LightGBM relative|P10"] / 1e3, day["LightGBM relative|P90"] / 1e3, color=BLUE, alpha=.18, lw=0, label="직접 예측 P10–P90")
ax.plot(x, day["y"] / 1e3, color=INK, lw=1.6, label="실제 10분 총 출력 토큰")
ax.plot(x, day["LightGBM relative|P50"] / 1e3, color=BLUE, lw=2, label="직접 예측 P50 (LightGBM, 상대 수준)")
ax.plot(x, day["last_value (known part)|P50"] / 1e3, color=ORANGE, lw=1.2, ls=(0, (3, 2)), label="직전 값")
ax.set_xlim(6, 18); ax.set_xticks(range(6, 19, 2)); ax.set_xticklabels([f"{h:02d}:00" for h in range(6, 19, 2)]); ax.set_xlabel("2026-08-05 (수) 06–18시 UTC · 검증 기간")
ax.set_ylabel("천 토큰 / 10분"); ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.22)); ax.set_ylim(bottom=0)
fig.tight_layout(); fig.savefig(FIG / "fig_day.png"); plt.close(fig)
# --- B: window length
r = json.load(open(A / "agg_results.json"))["windows"]; rr = json.load(open(A / "agg_rel_results.json"))
ws = [5, 10, 30, 60]
lines = [("LightGBM (최근 수준 대비)", [rr[str(w)]["wape"] for w in ws], BLUE, "-"),
         ("직전 값", [r[str(w)]["models"]["last_value (known part)"]["wape"] for w in ws], ORANGE, "-"),
         ("ARIMA+Fourier", [r[str(w)]["models"]["ARIMA(2,0,1)+Fourier (log)"]["wape"] for w in ws], VIOLET, "-"),
         ("계절 naive (하루 전)", [r[str(w)]["models"]["seasonal_naive_day"]["wape"] for w in ws], GRAY, "--")]
fig, ax = plt.subplots(figsize=(5.4, 3.6), dpi=200)
for n, v, c, ls in lines:
    ax.plot(ws, v, color=c, lw=2, ls=ls, marker="o", ms=5)
    off = {"직전 값": 7, "LightGBM (최근 수준 대비)": -7}.get(n, 0)
    ax.annotate(n, (60, v[-1]), xytext=(6, off), textcoords="offset points", va="center", fontsize=9, color="#333333")
ax.set_xscale("log"); ax.set_xticks(ws); ax.set_xticklabels([f"{w}분" for w in ws]); ax.minorticks_off()
ax.set_xlim(4.3, 150); ax.set_ylim(0, .8); ax.set_ylabel("WAPE (낮을수록 좋음)"); ax.set_xlabel("집계 창 길이")
fig.tight_layout(); fig.savefig(FIG / "fig_window.png"); plt.close(fig)
# --- D: weekly totals
req = pd.concat([pd.read_parquet(p, columns=["week", "completion_tokens", "start_ms"]) for p in sorted((MAC / "requests").glob("*.parquet"))])
wk = req.groupby("week").completion_tokens.sum() / 1e6
fig, ax = plt.subplots(figsize=(5.4, 3.4), dpi=200)
cols = [GRAY if w <= 10 else BLUE for w in wk.index]
ax.bar(wk.index, wk.values, color=cols, width=.75)
ax.set_xticks(wk.index); ax.set_xlabel("주차 (1–10 학습 · 11–13 검증)"); ax.set_ylabel("주간 출력 토큰 (백만)")
for w, v in wk.items():
    if w >= 10: ax.annotate(f"{v:.0f}", (w, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig_weekly.png"); plt.close(fig)
print(wk.round(1).to_dict())
# per-week WAPE
s["wk"] = ((s.index.view("int64") if False else (s.index - pd.Timestamp("2026-05-17", tz="UTC")).days) // 7 + 1)
for n in ["LightGBM relative", "last_value (known part)", "LightGBM direct (P10/P50/P90)", "ARIMA(2,0,1)+Fourier (log)"]:
    print(n, s.groupby("wk").apply(lambda g: (g[n + "|P50"] - g.y).abs().sum() / g.y.sum()).round(3).to_dict(),
          s.groupby("wk").apply(lambda g: (g[n + "|P50"] - g.y).mean()).round(0).to_dict())
