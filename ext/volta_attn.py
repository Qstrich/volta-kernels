import torch, volta_ext

class _Attn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, P, lens, sq, sk):
        o, qn, kn, stat = volta_ext.attn_fwd_stats(q, k, v, P, lens, sq, sk)
        ctx.save_for_backward(q, k, v, lens, sq, sk, o, qn, kn, stat); ctx.P = P
        return o
    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        q, k, v, lens, sq, sk, o, qn, kn, stat = ctx.saved_tensors
        gq, gk, gv, gsq, gsk = volta_ext.attn_bwd(q, k, v, g.half(), o, qn, kn, stat, ctx.P, lens, sq, sk)
        n = ctx.needs_input_grad
        shp = lambda d, s: d.view_as(s).to(s.dtype)
        return (gq if n[0] else None, gk if n[1] else None, gv if n[2] else None, None, None,
                shp(gsq, sq) if n[5] else None, shp(gsk, sk) if n[6] else None)

def attn(q, k, v, P, lens=None, sq=None, sk=None):
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (q, k, v, sq, sk)):
        return _Attn.apply(q, k, v, P, lens, sq, sk)
    return volta_ext.attn_fwd(q, k, v, P, lens, sq, sk)
