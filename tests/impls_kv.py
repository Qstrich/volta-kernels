"""Kernel 2 interface: attn_kv(q, ks, vs, kp, vp, P) -> out [N, Ls, H, 64] FP16, inference only.
  q, ks, vs: [N, Ls, H, 64] FP16, one suffix per candidate. kp, vp: [Lpre, H, 64] FP16, one prefix shared by all N.
  Logits q.k / 8, FP32 softmax. Suffix query i sees every prefix key and suffix keys j with j//P <= i//P (P=None: all).
"""
import importlib, math, torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend as S

def mask(Lpre, Ls, P, dev):
    i = torch.arange(Ls, device=dev)
    suf = torch.ones(Ls, Ls, dtype=torch.bool, device=dev) if P is None else (i[None] // P <= i[:, None] // P)
    return torch.cat([torch.ones(Ls, Lpre, dtype=torch.bool, device=dev), suf], 1)

def full_kv(ks, vs, kp, vp):
    N = ks.shape[0]
    return (torch.cat([kp[None].expand(N, -1, -1, -1), ks], 1), torch.cat([vp[None].expand(N, -1, -1, -1), vs], 1))

def reference(q, ks, vs, kp, vp, P=None, dtype=torch.float32):
    k, v = full_kv(ks, vs, kp, vp)
    q, k, v = (x.to(dtype).transpose(1, 2) for x in (q, k, v))
    a = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    a = a.masked_fill(~mask(kp.shape[0], q.shape[2], P, q.device), float("-inf")).softmax(-1)
    return (a @ v).transpose(1, 2)

def _stock(q, ks, vs, kp, vp, P=None, m=mask):
    k, v = full_kv(ks, vs, kp, vp)
    am = None if P is None else m(kp.shape[0], q.shape[1], P, q.device)
    with sdpa_kernel([S.EFFICIENT_ATTENTION]):
        return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=am).transpose(1, 2)
def stock(q, ks, vs, kp, vp, P=None): return _stock(q, ks, vs, kp, vp, P)

# --- deliberately broken: the suite must fail every one of these ---
def bad_no_prefix(q, ks, vs, kp, vp, P=None): return _stock(q, ks, vs, kp[:0], vp[:0], P)
def bad_prefix_short(q, ks, vs, kp, vp, P=None): return _stock(q, ks, vs, kp[:-1], vp[:-1], P) if kp.shape[0] else stock(q, ks, vs, kp, vp, P)
def bad_suffix_full(q, ks, vs, kp, vp, P=None): return _stock(q, ks, vs, kp, vp, None)
def bad_suffix_token_causal(q, ks, vs, kp, vp, P=None): return _stock(q, ks, vs, kp, vp, 1)
def bad_suffix_shared(q, ks, vs, kp, vp, P=None):                 # candidate 0's suffix KV used by everyone
    return _stock(q, ks[:1].expand_as(ks), vs[:1].expand_as(vs), kp, vp, P)
def bad_scale(q, ks, vs, kp, vp, P=None): return _stock(q * 1.005, ks, vs, kp, vp, P)
def bad_nan_to_num(q, ks, vs, kp, vp, P=None): return stock(q, ks, vs, kp, vp, P).nan_to_num()
def bad_prefix_hidden_from_later(q, ks, vs, kp, vp, P=None):      # prefix visible only to the first suffix frame
    def m(Lpre, Ls, P, dev):
        t = mask(Lpre, Ls, P, dev); f = torch.arange(Ls, device=dev) // (P or Ls); t[:, :Lpre] &= (f == 0)[:, None]; return t
    return _stock(q, ks, vs, kp, vp, P or q.shape[1], m)
def bad_fp16_softmax(q, ks, vs, kp, vp, P=None):
    k, v = full_kv(ks, vs, kp, vp)
    a = (q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2)) / 8
    a = a.masked_fill(~mask(kp.shape[0], q.shape[1], P, q.device), float("-inf"))
    return (a.softmax(-1) @ v.transpose(1, 2)).transpose(1, 2)

def get(name):
    if name == "kernel": return importlib.import_module("volta_kv").attn_kv
    return globals()[name]
MUTANTS = [n for n in list(globals()) if n.startswith("bad_")]
