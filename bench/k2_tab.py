import json, sys
for l in open(sys.argv[1] + "/results.jsonl"):
    r = json.loads(l); g = lambda n: r[n]["ms_med"] if isinstance(r[n], dict) else float("nan")
    pk = lambda n: r[n]["peak_mib"] if isinstance(r[n], dict) else float("nan")
    sp = max(x["ms_max"] / x["ms_min"] - 1 for n, x in r.items() if n in ("expand", "split", "kernel") and isinstance(x, dict))
    print(r["T"], r["heads"], r["N"], f"expand {g('expand'):.3f} split {g('split'):.3f} kern {g('kernel'):.3f} x{r['speedup']:.2f} spread {sp:.0%} MiB {pk('expand'):.0f}/{pk('split'):.0f}/{pk('kernel'):.0f} err {max(r['err'].values()):.1e} kerr {r['err'].get('kernel', 0):.1e}")
