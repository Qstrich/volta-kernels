"""Kernel 1 forward+backward; compare with k1_bwd_stock (same shapes)."""
import torch, volta_attn
from common import *
hold_ballast(); P, D = 196, 64
for T in (2, 4, 8):
    for h in (6, 16):
        for B in (1, 4, 16):
            L = T * P
            q, k, v = (torch.randn(B, L, h, D, device="cuda", dtype=torch.float16, requires_grad=True) for _ in range(3))
            g = torch.randn(B, L, h, D, device="cuda", dtype=torch.float16)
            for scaled in (False, True):
                sq, sk = ((torch.rand(D, device="cuda") + 0.5).requires_grad_() for _ in range(2)) if scaled else (None, None)
                xs = [q, k, v] + ([sq, sk] if scaled else [])
                try: r = timeit(lambda: torch.autograd.grad(volta_attn.attn(q, k, v, P, None, sq, sk), xs, g))
                except torch.OutOfMemoryError: r = "OOM"; torch.cuda.empty_cache()
                log(suite="k1_bwd", T=T, heads=h, B=B, scaled=scaled, kernel=r)
