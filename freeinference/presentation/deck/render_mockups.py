import json, math, datetime as dt
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import RegularPolygon, FancyBboxPatch, Circle
import os, sys
from pathlib import Path
# usage: python render_mockups.py <dir with cap_data.json> <dev_data.json> <shot dir>   (fonts: apt install fonts-nanum)
R, DEVF, SHOT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); SHOT.mkdir(parents=True, exist_ok=True)
for f in ("NanumGothic", "NanumGothicBold", "NanumGothicCoding"):
    p = f"/usr/share/fonts/truetype/nanum/{f}.ttf"
    if os.path.exists(p): fm.fontManager.addfont(p)
SANS = ["NanumGothic", "DejaVu Sans"]; MONO = ["NanumGothicCoding", "DejaVu Sans Mono"]

# ---------------- honeycomb console ----------------
D = json.load(open(R / "cap_data.json")); CAP = 30000; N = len(D["y"]); t = 2391
need = lambda i: max(1, math.ceil(D["p90"][min(i, N - 1)] / CAP))
on, nx = need(t), need(t + 1); load = D["y"][t] / (on * CAP)
col = lambda u: "#4cc38a" if u < .6 else "#e8c547" if u < .85 else "#f08a3c" if u <= 1 else "#ef5a5a"
man = lambda v: (f"{v/10000:.1f}".rstrip("0").rstrip(".") + "만") if v >= 10000 else f"{round(v):,}"
d0 = dt.datetime.utcfromtimestamp((D["t0"] + t * 600000) / 1000)
when = f"{d0.month}월 {d0.day}일 ({'월화수목금토일'[d0.weekday()]}) {d0:%H:%M}"
Rr = 60; W = math.sqrt(3) * Rr; cells = []
for r, n in enumerate([4, 5, 4]):
    for c in range(n): cells.append((W / 2 + 8 + c * (W + 6) + (5 - n) * (W + 6) / 2, Rr + 8 + r * (1.5 * Rr + 6)))
cx = sum(c[0] for c in cells) / len(cells); cy = cells[6][1]
order = sorted(range(13), key=lambda k: (math.hypot(cells[k][0] - cx, cells[k][1] - cy), k))
fig = plt.figure(figsize=(8, 5.7), dpi=220); fig.patch.set_facecolor("#0e1013")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 800); ax.set_ylim(570, 0); ax.axis("off")
ax.text(30, 38, "LLM 서빙 풀", color="#fff", fontsize=15, fontweight="bold", family=SANS, va="center")
ax.text(150, 38, "· 서버 13대 · 10분마다 조정", color="#8a909a", fontsize=11, family=SANS, va="center")
ax.text(770, 38, when, color="#d9dce1", fontsize=11, family=MONO, va="center", ha="right")
ax.add_patch(FancyBboxPatch((30, 62), 740, 78, boxstyle="round,pad=0,rounding_size=12", fc="none", ec="#2a2f36", lw=1.2))
ax.add_patch(Circle((52, 88), 5, color="#e8b84a"))
ax.text(68, 88, "다음 10분은 서버 ", color="#d9dce1", fontsize=15, family=SANS, va="center")
ax.text(232, 88, f"{nx}대", color="#fff", fontsize=15, family=SANS, va="center", fontweight="bold")
ax.text(268, 88, "면 돼요", color="#d9dce1", fontsize=15, family=SANS, va="center")
dd = nx - on; act = f"{dd}대 더 켜기" if dd > 0 else f"{-dd}대 끄기" if dd < 0 else "그대로 두기"
ax.add_patch(FancyBboxPatch((636, 74), 118, 28, boxstyle="round,pad=0,rounding_size=14", fc="#e8b84a" if dd > 0 else "#23272d", ec="none"))
ax.text(695, 88, act, color="#111" if dd > 0 else "#fff", fontsize=12, family=SANS, ha="center", va="center", fontweight="bold")
ax.text(68, 120, f"다음 10분 예상 수요 {man(D['p10'][t+1])}~{man(D['p90'][t+1])} 토큰 · 지금 {on}대 켜짐, 평균 부하 {round(load*100)}%", color="#8a909a", fontsize=10.5, family=SANS, va="center")
ox, oy, sc = 400 - (5 * (W + 6) + 10) / 2 * .95, 160, .95
for s, k in enumerate(order):
    x, y = ox + cells[k][0] * sc, oy + cells[k][1] * sc
    if s < on:
        u = max(0, load * (1 + .16 * math.sin(s * 2.3 + t * .7) - .08 * math.cos(s * 1.7)))
        fc, ec, ls, tc, v = col(u), "none", "-", "#0b0d0f", f"{round(u*100)}%"
        if s >= nx: ec, ls, v = "#fff", "--", v + " · 끔"
    elif s < nx: fc, ec, ls, tc, v = "none", "#e8b84a", "--", "#e8b84a", "켜는 중"
    else: fc, ec, ls, tc, v = "#22262c", "none", "-", "#5b616b", "꺼짐"
    ax.add_patch(RegularPolygon((x, y), 6, radius=(Rr - 3) * sc, orientation=0, fc=fc, ec=ec, lw=2.2, ls=ls))
    ax.text(x, y - 7, f"S{s+1:02d}", color=tc, fontsize=11, family=SANS, ha="center", va="center", fontweight="bold")
    ax.text(x, y + 14, v, color=tc, fontsize=9.5, family=SANS, ha="center", va="center")
lx = 40
for c, lab, hollow in [("#4cc38a", "여유", 0), ("#e8c547", "보통", 0), ("#f08a3c", "바쁨", 0), ("#ef5a5a", "부족", 0), ("#e8b84a", "켜는 중", 1), ("#22262c", "꺼짐", 0)]:
    ax.add_patch(FancyBboxPatch((lx, 482), 12, 12, boxstyle="round,pad=0,rounding_size=3", fc="none" if hollow else c, ec=c if hollow else "none", lw=1.5))
    ax.text(lx + 18, 488, lab, color="#8a909a", fontsize=10, family=SANS, va="center"); lx += 90 if len(lab) < 3 else 105
ax.plot([30, 770], [510, 510], color="#2a2f36", lw=1)
hours = sum(need(i) for i in range(N)) / 6; short = np.mean([D["y"][i] > need(i) * CAP for i in range(N)]) * 100
ax.text(30, 538, f"3주 동안 {int(hours + .5):,} 서버·시간 · 13대 다 켜 두면 6,552 · 절약 {round(100*(1-hours/6552))}% · 모자랐던 10분 {short:.1f}%", color="#8a909a", fontsize=10.5, family=SANS, va="center")
fig.savefig(SHOT / "hive.png", facecolor=fig.get_facecolor()); print("hive", on, nx, round(hours), round(short, 1))

# ---------------- CLI ----------------
DEV = json.load(open(DEVF))
turns = []
for S in DEV["sessions"]:
    Rq = S["req"]; u = [i for i, r in enumerate(Rq) if r["trig"] == "user"] + [len(Rq)]
    for a, b in zip(u, u[1:]): turns.append(Rq[a:b])
T = next(x for x in turns if 4 <= len(x) <= 7) if any(4 <= len(x) <= 7 for x in turns) else turns[0]
PI, PC, PO = 3, .3, 15
cost = lambda r, o: ((r["pin"] - min(r["cache"], r["pin"])) * PI + min(r["cache"], r["pin"]) * PC + o * PO) / 1e6
mean = lambda r: .3 * r["b10"] + .4 * r["b50"] + .3 * r["b90"]
kt = lambda n: f"{n/1000:.1f}k" if n >= 1000 else str(round(n))
pm = sum(mean(r) for r in T); plo = sum(r["b10"] for r in T); phi = sum(r["b90"] for r in T); pc = sum(cost(r, mean(r)) for r in T)
ACTS = ['Read(data/requests.parquet)', 'Bash(python -c "import pandas")', 'Write(src/aggregate.py)', 'Bash(python src/aggregate.py)', 'Read(src/aggregate.py)', 'Edit(src/aggregate.py)', 'Write(src/model.py)']
fig = plt.figure(figsize=(8, 6.2), dpi=220); fig.patch.set_facecolor("#0e1013")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 800); ax.set_ylim(620, 0); ax.axis("off")
for i in range(3): ax.add_patch(Circle((24 + i * 19, 22), 6, color="#3b3f46"))
ax.add_patch(FancyBboxPatch((30, 50), 44, 30, boxstyle="round,pad=0,rounding_size=6", fc="#3a7cc4", ec="none"))
ax.add_patch(FancyBboxPatch((42, 61), 20, 5, boxstyle="round,pad=0,rounding_size=2", fc="#0e1013", ec="none"))
ax.text(88, 56, "Agent CLI", color="#fff", fontsize=12, family=MONO, fontweight="bold", va="center"); ax.text(170, 56, "v1.0", color="#7d838c", fontsize=11, family=MONO, va="center")
ax.text(88, 75, "glm-5.2 · auto mode · token forecast on", color="#7d838c", fontsize=10.5, family=MONO, va="center")
ax.text(88, 93, "~/projects/ts-demo", color="#7d838c", fontsize=10.5, family=MONO, va="center")
y = 135
ax.text(30, y, "❯ LightGBM으로 다음 10분 수요 예측 모델 만들어줘", color="#fff", fontsize=11.5, family=MONO, va="center"); y += 34
show = T[:4]; done = 0
for i, r in enumerate(show):
    ax.text(30, y, "●", color="#fff", fontsize=10, family=MONO, va="center"); ax.text(48, y, ACTS[i], color="#d9dce1", fontsize=11, family=MONO, va="center"); y += 21
    ax.text(48, y, f"└ 출력 {r['y']:,} tok · 입력 {kt(r['pin'])}", color="#7d838c", fontsize=10.5, family=MONO, va="center"); y += 29
    done += r["y"]
spent = sum(cost(r, r["y"]) for r in show)
nxt = T[len(show)] if len(T) > len(show) else T[-1]
ax.text(30, y, "✻ 작업 중…", color="#d9dce1", fontsize=11, family=MONO, va="center")
ax.text(150, y, f"다음 요청 {kt(nxt['b10'])}~{kt(nxt['b90'])} tok 예상", color="#7d838c", fontsize=10.5, family=MONO, va="center")
ax.plot([30, 770], [520, 520], color="#3a5f8a", lw=1); ax.plot([30, 770], [556, 556], color="#3a5f8a", lw=1)
ax.text(30, 538, "❯", color="#fff", fontsize=12, family=MONO, va="center")
ax.text(30, 588, "▸▸ auto mode on", color="#e8b84a", fontsize=10.5, family=MONO, va="center")
rest = T[len(show):]; tot = done + sum(mean(r) for r in rest); totc = spent + sum(cost(r, mean(r)) for r in rest)
txt = f"이번 프롬프트 ≈ {kt(tot)} tok · 약 ${totc:.2f} · 지금 {kt(done)}"
tt = ax.text(770, 588, txt, color="#fff", fontsize=11, family=MONO, va="center", ha="right")
fig.canvas.draw(); bb = tt.get_window_extent().transformed(ax.transData.inverted()); w = 770 - min(bb.x0, bb.x1) + 10
ax.add_patch(FancyBboxPatch((770 - w - 72, 577), 62, 22, boxstyle="round,pad=0,rounding_size=4", fc="#e8b84a", ec="none"))
ax.text(770 - w - 41, 588, "TS 예측", color="#111", fontsize=10, family=SANS, ha="center", va="center", fontweight="bold")
fig.savefig(SHOT / "cli.png", facecolor=fig.get_facecolor()); print("cli", len(T), kt(pm), kt(plo), kt(phi), round(pc, 2), kt(tot), kt(done))
