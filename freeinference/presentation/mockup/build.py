"""Fill the mockup templates with data.

usage: python build.py <cap_data.json> [<dev_data.json>] <out dir>
hive.html needs only cap_data.json (10-minute aggregates). cli.html also needs dev_data.json,
which holds request-level values and is therefore not kept in the repository.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
args = [Path(a) for a in sys.argv[1:]]
cap, out = args[0], args[-1]
dev = args[1] if len(args) == 3 else None
out.mkdir(parents=True, exist_ok=True)
pages = {"hive": ("/*CAP*/null", cap, ("t0", "y", "p10", "p90"))}
if dev:
    pages["cli"] = ("/*DEV*/null", dev, None)
for name, (mark, data, keys) in pages.items():
    text = data.read_text(encoding="utf-8").strip()
    if keys:  # embed only the fields the page uses
        text = json.dumps({k: v for k, v in json.loads(text).items() if k in keys}, separators=(",", ":"))
    html = (HERE / f"{name}.tpl.html").read_text(encoding="utf-8")
    assert mark in html, name
    html = html.replace("/*START*/1", "2391")  # default view: 8월 11일 (화) 14:30 UTC
    (out / f"{name}.html").write_text(html.replace(mark, text), encoding="utf-8")
    print(out / f"{name}.html")
