"""Stock forward+backward targets for kernel 1: masked and per-frame SDPA with FP32 QK-norm, grads to q,k,v (and scales)."""
import torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend as S
from common import *
hold_ballast(); P, D = 196, 64
def norm(x, s):
    x = F.rms_norm(x.float(), (D,)); return (x if s is None else x * s).half()
for T in (2, 4, 8):
    for h in (6, 16):
        for B in (1, 4, 16):
            L = T * P; m = block_mask(T)
            q, k, v = (torch.randn(B, L, h, D, device="cuda", dtype=torch.float16, requires_grad=True) for _ in range(3))
            g = torch.randn(B, L, h, D, device="cuda", dtype=torch.float16)
            for scaled in (False, True):
                sq, sk = ((torch.rand(D, device="cuda") + 0.5).requires_grad_() for _ in range(2)) if scaled else (None, None)
                xs = [q, k, v] + ([sq, sk] if scaled else [])
                def parts(): return norm(q, sq).transpose(1, 2), norm(k, sk).transpose(1, 2), v.transpose(1, 2)
                def masked():
                    a, b, c = parts(); return F.scaled_dot_product_attention(a, b, c, attn_mask=m)
                def perframe():
                    a, b, c = parts()
                    return torch.cat([F.scaled_dot_product_attention(a[:, :, t*P:(t+1)*P], b[:, :, :(t+1)*P], c[:, :, :(t+1)*P]) for t in range(T)], 2)
                r = {}
                with sdpa_kernel([S.EFFICIENT_ATTENTION]):
                    for n, f in (("masked", masked), ("perframe", perframe)):
                        try: r[n] = timeit(lambda: torch.autograd.grad(f().transpose(1, 2), xs, g))
                        except torch.OutOfMemoryError: r[n] = "OOM"; torch.cuda.empty_cache()
                log(suite="k1_bwd_stock", T=T, heads=h, B=B, scaled=scaled, **r)
