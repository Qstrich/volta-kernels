"""Kernel 2 vs stock: (a) expand+cat prefix, one SDPA; (b) split: prefix SDPA over all N*Ls queries at once + suffix SDPA, merged by log-sum-exp."""
import sys, torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend as S
from common import *
import volta_kv, impls_kv
hold_ballast(); torch.set_grad_enabled(False); P, D = 196, 64
eff = torch.ops.aten._scaled_dot_product_efficient_attention
def split(q, ks, vs, kp, vp):
    Nc, Ls, H, _ = q.shape
    qa = q.reshape(1, Nc * Ls, H, D).transpose(1, 2)
    o1, l1 = eff(qa, kp[None].transpose(1, 2), vp[None].transpose(1, 2), None, True)[:2]
    o2, l2 = eff(q.transpose(1, 2), ks.transpose(1, 2), vs.transpose(1, 2), None, True)[:2]
    l1 = l1[..., :Nc * Ls].reshape(H, Nc, Ls).transpose(0, 1); l2 = l2[..., :Ls]
    m = torch.maximum(l1, l2); w1, w2 = (l1 - m).exp(), (l2 - m).exp()
    o1 = o1.reshape(H, Nc, Ls, D).transpose(0, 1)
    return ((o1.float() * w1[..., None] + o2.float() * w2[..., None]) / (w1 + w2)[..., None]).half().transpose(1, 2)
for T in (2, 4, 8):
    for h in (6, 16):
        for Nc in (1, 8, 32, 128):
            Lpre = T * P
            kp, vp = (torch.randn(Lpre, h, D, device="cuda", dtype=torch.float16) for _ in range(2))
            q, ks, vs = (torch.randn(Nc, P, h, D, device="cuda", dtype=torch.float16) for _ in range(3))
            ref = impls_kv.reference(q, ks, vs, kp, vp)
            r, err = {}, {}
            for n, f in (("expand", lambda: impls_kv.stock(q, ks, vs, kp, vp)), ("split", lambda: split(q, ks, vs, kp, vp)),
                         ("kernel", lambda: volta_kv.attn_kv(q, ks, vs, kp, vp))):
                try:
                    with sdpa_kernel([S.EFFICIENT_ATTENTION]):
                        err[n] = (f().float() - ref).abs().max().item(); r[n] = timeit(f)
                except torch.OutOfMemoryError: r[n] = "OOM"; torch.cuda.empty_cache()
            best = min(x["ms_med"] for n, x in r.items() if n != "kernel" and isinstance(x, dict))
            log(suite="k2", T=T, heads=h, N=Nc, err=err, **r, speedup=best / r["kernel"]["ms_med"])
            del ref; torch.cuda.empty_cache()
