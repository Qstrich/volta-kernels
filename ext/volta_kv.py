import os, torch, volta_ext
IMPL = os.environ.get("VOLTA_KV_IMPL", "mma4")      # mma<W>[s<S>]: raw mma.sync, W warps per block, prefix split S (default auto); wmma64/wmma128: v1 kernel
def attn_kv(q, ks, vs, kp, vp, P=None):
    """Prefix-shared KV-cache attention (inference). See tests/impls_kv.py for the contract."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, ks, vs, kp, vp)):
        raise NotImplementedError("kernel 2 is inference only")
    P = q.shape[1] if P is None else P
    if IMPL.startswith("mma"):
        w, _, sp = IMPL[3:].partition("s")
        return volta_ext.attn_kv2(q, ks, vs, kp, vp, P, int(w), int(sp or 0))
    return volta_ext.attn_kv(q, ks, vs, kp, vp, P, int(IMPL[4:]))
