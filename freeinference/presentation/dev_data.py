import json, sys, numpy as np, pandas as pd
from pathlib import Path
CM, MAC, OUT = (Path(a) for a in sys.argv[1:4])  # cloud_models out, mac_out, dev_data.json path
vp = pd.read_parquet(CM / 'val_request_predictions.parquet', columns=['sess','start_ms','completion_tokens','step','model','harness','B|P10','B|P50','B|P90','A|P50','B_K10|P10','B_K10|P50','B_K10|P90'])
r = pd.concat([pd.read_parquet(MAC / 'requests' / f'requests_w{w:02d}.parquet', columns=['sess','start_ms','end_ms','prompt_tokens','cache_read_tokens','step_trigger','finish_reason']) for w in (11,12,13)])
d = vp.merge(r, on=['sess','start_ms'], how='left')
print('unmatched', d.prompt_tokens.isna().mean())
d = d.sort_values(['sess','start_ms'])
g = d.groupby('sess'); n = g.size()
cand = n[(n >= 14) & (n <= 22)].index
rows=[]
for s in cand:
    x = g.get_group(s)
    if x.prompt_tokens.isna().any(): continue
    cov = ((x.completion_tokens >= x['B|P10']) & (x.completion_tokens <= x['B|P90'])).mean()
    rows.append((s, x.harness.iloc[0], x.model.iloc[0], cov, x.completion_tokens.sum(), x.prompt_tokens.sum(), (x.step_trigger=='user').sum(), len(x)))
df = pd.DataFrame(rows, columns=['sess','harness','model','cov','out','inp','nuser','n'])
print(df.groupby('harness').size())
picks=[]
for h in ['claude-code','codex','opencode']:
    c = df[(df.harness==h)&(df['cov']>=.7)&(df.out>3000)&(df.nuser>=1)&(df.nuser<=3)]
    if len(c)==0: c=df[(df.harness==h)&(df.out>2000)]
    c = c.iloc[(c.out - c.out.median()).abs().argsort()]
    picks.append(c.iloc[0].sess); print(c.iloc[0].to_dict())
out=[]
for s in picks:
    x = g.get_group(s).reset_index(drop=True)
    t0 = x.start_ms.iloc[0]
    req=[{'t':int((a.start_ms-t0)/1000),'dur':int((a.end_ms-a.start_ms)/1000),'y':int(a.completion_tokens),'pin':int(a.prompt_tokens),'cache':int(a.cache_read_tokens or 0),
          'trig':a.step_trigger,'fin':a.finish_reason,'b10':int(a['B|P10']),'b50':int(a['B|P50']),'b90':int(a['B|P90']),'a50':int(a['A|P50'])} for _,a in x.iterrows()]
    out.append({'harness':x.harness.iloc[0],'model':x.model.iloc[0],'req':req})
json.dump({'sessions':out}, open(OUT,'w'), separators=(',',':'))
print(OUT, OUT.stat().st_size)
