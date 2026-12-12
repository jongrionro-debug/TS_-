import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fonts import FAMILY
# usage: python charts2.py <agg out> <fig dir>
AG, FIG = Path(sys.argv[1]), Path(sys.argv[2]); FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": FAMILY, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": "#444444", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .8, "axes.axisbelow": True})
BLUE, ORANGE, AQUA, VIOLET, INK, GRAY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#191919", "#8a8a8a"
s = pd.read_parquet(AG / "series_10min_eval_full.parquet")
y = s.y.to_numpy(); U = 30000.0; need = np.maximum(np.ceil(y / U), 0)
def ev(p):
    plan = np.ceil(np.maximum(p, 0) / U)
    return plan.sum() / 6, 100 * (y > plan * U).mean(), 100 * np.maximum(y - plan * U, 0).sum() / y.sum()
ms = np.r_[np.arange(0, 1, .05), np.arange(1, 3.01, .1)]
models = [("LightGBM relative|P50", "LightGBM 직접 예측 (상대 수준)", BLUE), ("last_value (known part)|P50", "직전 값", ORANGE),
          ("ETS (Holt-Winters, log)|P50", "ETS", VIOLET), ("seasonal_naive_day|P50", "계절 naive (하루 전)", GRAY)]
fig, ax = plt.subplots(figsize=(6.2, 3.7), dpi=200)
out = {}
for col, lab, c in models:
    pts = np.array([ev(s[col].to_numpy() * (1 + m)) for m in ms])
    ax.plot(pts[:, 0], pts[:, 1], color=c, lw=2, label=lab)
    # servers needed for 5% short windows: smallest margin reaching <=5%
    ok = pts[pts[:, 1] <= 5]
    out[lab] = {"server_hours_at_5pct": float(ok[:, 0].min()) if len(ok) else None,
                "unserved_at_5pct": float(ok[ok[:, 0].argmin(), 2]) if len(ok) else None}
p90 = ev(s["LightGBM relative|P90"].to_numpy())
ax.scatter([p90[0]], [p90[1]], s=60, color=BLUE, zorder=5, edgecolor="white", linewidth=2)
ax.annotate("P90 그대로 사용", (p90[0], p90[1]), xytext=(-8, -16), textcoords="offset points", ha="right", fontsize=9, color="#333333")
st = (13 * len(y) / 6, 0.0)
ax.scatter([st[0]], [st[1]], s=60, color=INK, marker="s", zorder=5)
ax.annotate("정적 피크 13대 고정", st, xytext=(-10, 12), textcoords="offset points", ha="right", fontsize=9, color="#333333")
ax.axhline(5, color="#bbbbbb", lw=1, ls=":")
ax.text(4200, 5.6, "부족 구간 5% 기준선", fontsize=8, color="#777777")
ax.set_xlabel("검증 21일 동안 켠 서버·시간 (적을수록 좋음)"); ax.set_ylabel("용량이 모자란 10분 구간 (%)")
ax.set_ylim(0, 30); ax.set_xlim(500, 7000)
ax.legend(frameon=False, fontsize=9, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "fig_capacity.png"); plt.close(fig)
out["static"] = {"server_hours": st[0]}; out["relative_P90"] = {"server_hours": p90[0], "short_pct": p90[1], "unserved_pct": p90[2]}
out["needed_server_hours_oracle"] = float(np.maximum(need, 1).sum() / 6)
json.dump(out, open(AG / "capacity_summary.json", "w"), indent=1); print(json.dumps(out, indent=1))
