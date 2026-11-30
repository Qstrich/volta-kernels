import json,sys
d={}
for l in open(sys.argv[1]+'/results.jsonl'):
    r=json.loads(l); d.setdefault((r['T'],r['heads'],r['B'],r['scaled']),{}).update({k:r[k] for k in('masked','perframe','kernel') if k in r})
for k,r in d.items():
    g=lambda n:r[n]['ms_med'] if isinstance(r[n],dict) else 9e9
    b=min(g('masked'),g('perframe'))
    sp=max(x['ms_max']/x['ms_min']-1 for x in r.values() if isinstance(x,dict))
    print(*k,f"best {b:.2f} kern {g('kernel'):.2f} x{b/g('kernel'):.2f} spread {sp:.0%} MiB {r['masked']['peak_mib']:.0f} / {r['kernel']['peak_mib']:.0f}")
