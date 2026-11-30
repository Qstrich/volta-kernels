"""Gradient error vs FP32 reference when G or V has outlier tokens: kernel vs stock masked SDPA. whole = tensor-norm error; norm = same excluding tokens' own outliers (median per-token error)."""
import torch, impls, volta_attn
from common import *
hold_ballast(); D = 64
B, L, H, P = 2, 784, 6, 196
gen = torch.Generator("cuda").manual_seed(5); rn = lambda: torch.randn(B, L, H, D, device="cuda", generator=gen)
q0, k0, v0, g0 = rn().half(), rn().half(), rn().half(), rn()
def run(fn, v, g):
    xs = [t.detach().clone().requires_grad_() for t in (q0, k0, v)]
    return torch.autograd.grad((fn(*xs, P).float() * g).sum(), xs)
for where in ("none", "g", "v"):
    for f in (1, 10, 100, 1000, 10000):
        if where == "none" and f > 1: continue
        for base in (1.0, 1e-3):
            v, g = v0.clone(), g0 * base
            if where == "g": g[:, 100:700:100] *= f
            if where == "v": v[:, 100:700:100] = (v[:, 100:700:100].float() * f).clamp(-60000, 60000).half()
            ref = run(impls.reference, v, g); rec = {}
            for n, fn in (("kernel", volta_attn.attn), ("stock", impls.stock)):
                got = run(fn, v, g)
                for t, a, b in zip("qkv", got, ref):
                    a, b = a.float(), b.float(); e = (a - b).norm(dim=-1) / (b.norm(dim=-1) + 1e-30)
                    rec[f"{n}_{t}"] = [round(((a - b).norm() / b.norm()).item(), 5), round(e.median().item(), 5)]
            log(suite="k1_outlier", where=where, factor=f, base=base, **rec)
