"""Where kernel 1 forward+backward time goes: each stage timed alone, plus the CUDA kernels from the torch profiler."""
import sys, torch, torch.nn.functional as F, volta_ext, volta_attn as va
from torch.profiler import profile, ProfilerActivity as A
from common import *
hold_ballast(); P, D = 196, 64
for T, h, B in ((2, 16, 16), (4, 16, 16), (8, 16, 16), (8, 6, 4)):
    L = T * P
    q, k, v, g = (torch.randn(B, L, h, D, device="cuda", dtype=torch.float16) for _ in range(4))
    sq, sk = (torch.rand(D, device="cuda") + .5 for _ in range(2))
    for scaled in (False, True):
        s = (sq, sk) if scaled else (None, None)
        o, qn, kn, st = volta_ext.attn_fwd_stats(q, k, v, P, None, *s); Lp = qn.shape[2]
        go = F.pad((g.float() * o.float()).sum(-1).transpose(1, 2), (0, Lp - L)).contiguous()
        vp, gp = va._pad(v, Lp), va._pad(g, Lp)
        dq, dk, dv = volta_ext.attn_bwd(qn, kn, vp, gp, st, go, L, P, None, 64.0)
        def scale():
            m = v.abs().amax().float() * g.abs().amax().float(); return float(256 / m) if m > 0 and torch.isfinite(m) else 1.
        stages = dict(
            fwd=lambda: volta_ext.attn_fwd_stats(q, k, v, P, None, *s),
            go=lambda: F.pad((g.float() * o.float()).sum(-1).transpose(1, 2), (0, Lp - L)).contiguous(),
            scale=scale, pad=lambda: (va._pad(v, Lp), va._pad(g.half(), Lp)),
            bwd_kernels=lambda: volta_ext.attn_bwd(qn, kn, vp, gp, st, go, L, P, None, 64.0),
            norm_bwd=lambda: (va._norm_bwd(q, s[0], dq, L, True, scaled), va._norm_bwd(k, s[1], dk, L, True, scaled)),
            dv_out=lambda: dv[:, :, :L].transpose(1, 2).half())
        r = {n: timeit(f)["ms_med"] for n, f in stages.items()}
        log(suite="k1_bwd_prof", T=T, heads=h, B=B, scaled=scaled, total=sum(r.values()), **r)
    xs = [t.detach().requires_grad_() for t in (q, k, v)]
    f = lambda: torch.autograd.grad(va.attn(*xs, P), xs, g)
    for _ in range(3): f()
    with profile(activities=[A.CPU, A.CUDA]) as p:
        for _ in range(5): f()
        torch.cuda.synchronize()
    print(p.key_averages().table(sort_by="self_cuda_time_total", row_limit=10, max_name_column_width=60), flush=True)
