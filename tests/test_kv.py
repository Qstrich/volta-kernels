"""Parity suite for kernel 2 (prefix-shared KV cache). Read-only to the optimisation loop. VOLTA_IMPL=stock|kernel|bad_*"""
import os, pytest, torch, impls_kv as I
IMPL = os.environ.get("VOLTA_IMPL", "kernel"); attn = I.get(IMPL)
TOL, D = 1e-3, 64

def data(N, Lpre, Ls, H, seed=0, qs=1.0, vmax=1.0):
    g = torch.Generator("cuda").manual_seed(seed)
    r = lambda *s: torch.randn(*s, H, D, device="cuda", generator=g)
    u = lambda *s: (torch.rand(*s, H, D, device="cuda", generator=g) * 2 - 1) * vmax
    return (r(N, Ls) * qs).half(), (r(N, Ls) * qs).half(), u(N, Ls).half(), (r(Lpre) * qs).half(), u(Lpre).half()
def run(x, P=None):
    with torch.no_grad(): return attn(*x, P)
def check(x, P=None, tol=TOL):
    o = run(x, P); r = I.reference(*x, P)
    assert o.dtype == torch.float16 and o.shape == x[0].shape and torch.isfinite(o).all()
    err = (o.float() - r).abs().max().item() / max(1.0, max(x[2].abs().max().item(), x[4].abs().max().item() if x[4].numel() else 0))
    assert err < tol, f"err {err:.2e}"
    return o

@pytest.mark.parametrize("T", [1, 2, 4, 8])
@pytest.mark.parametrize("N,H", [(1, 6), (8, 6), (33, 16)])
def test_project_shapes(T, N, H): check(data(N, 196 * T, 196, H), 196)

@pytest.mark.parametrize("Ls,P", [(392, 196), (100, 30), (196, None), (65, 1)])
def test_multiframe_suffix(Ls, P): check(data(3, 392, Ls, 6, seed=Ls), P)

@pytest.mark.parametrize("Lpre", [0, 1, 63, 64, 65, 197, 1000])
@pytest.mark.parametrize("Ls", [1, 63, 64, 65, 200])
@pytest.mark.parametrize("N,H", [(1, 1), (3, 5)])
def test_odd_sizes(Lpre, Ls, N, H): check(data(N, Lpre, Ls, H, seed=Lpre * 7 + Ls), 64)

def test_noncontiguous():
    q, ks, vs, kp, vp = data(4, 300, 150, 6, seed=1)
    nc = lambda x: x.transpose(1, 2).contiguous().transpose(1, 2)       # [N,H,L,64] storage, as attention layers often have
    kp2 = torch.cat([kp, kp], -1)[..., :D]                              # row stride 128
    vp2 = vp[None].expand(2, -1, -1, -1)[1]
    o = check((nc(q), nc(ks), vs[:, :, :].clone().transpose(0, 0), kp2, vp2), 50)
    assert torch.equal(o, run((q, ks, vs, kp, vp), 50))

@pytest.mark.parametrize("qs", [1e-3, 30.0, 300.0])
def test_qk_magnitude(qs): check(data(3, 400, 196, 4, seed=2, qs=qs), 196)
@pytest.mark.parametrize("vmax", [4.0, 100.0, 30000.0])
def test_large_v(vmax): check(data(3, 400, 196, 4, seed=3, vmax=vmax), 98)
def test_constant_v():
    q, ks, vs, kp, vp = data(4, 392, 196, 6, seed=4); vs[:] = 1; vp[:] = 1
    assert (check((q, ks, vs, kp, vp), 98) - 1).abs().max() < TOL
@pytest.mark.parametrize("gain,where", [(16.0, "prefix"), (16.0, "suffix"), (60.0, "prefix")])
def test_extreme_logits(gain, where):
    """Saturated softmax: each query matches exactly one key (in the prefix or its own suffix frame); logits ~8 gain^2."""
    Lpre, Ls, H, N = 256, 128, 4, 3; g = torch.Generator("cuda").manual_seed(5)
    Q = torch.linalg.qr(torch.randn(D, D, device="cuda", generator=g))[0] * gain
    rows = Q[torch.arange(Ls, device="cuda") % D]
    q = rows[None, :, None].expand(N, Ls, H, D).half().contiguous()
    ks = (-q).contiguous(); kp = (-Q[torch.arange(Lpre, device="cuda") % D])[:, None].expand(Lpre, H, D).half().contiguous()
    if where == "prefix": kp[:D] = -kp[:D]
    else: ks[:] = q
    _, _, vs, _, vp = data(N, Lpre, Ls, H, seed=6)
    check((q, ks, vs, kp, vp), 64 if where == "suffix" else None, tol=4e-3)

def test_candidates_independent():
    x = list(data(5, 392, 196, 6, seed=7)); o = run(x, 98)
    for t in (0, 1, 2): x[t] = x[t].clone(); x[t][2] = torch.randn_like(x[t][2]) * 7
    o2 = run(x, 98); keep = torch.tensor([0, 1, 3, 4], device="cuda")
    assert torch.equal(o[keep], o2[keep]) and not torch.equal(o[2], o2[2])
def test_suffix_causal():
    P = 64; x = list(data(3, 300, 4 * P, 6, seed=8)); o = run(x, P)
    for t in range(1, 4):
        y = list(x)
        for i in (1, 2): y[i] = x[i].clone(); y[i][:, t * P:] = torch.randn_like(y[i][:, t * P:]) * 50
        assert torch.equal(o[:, :t * P], run(y, P)[:, :t * P])
def test_prefix_order_matters():
    x = list(data(2, 300, 100, 4, seed=9)); o = run(x)
    x[3] = x[3].flip(0); x[4] = x[4].flip(0)                     # same set of (k, v) pairs: output must be (nearly) unchanged
    assert (run(x).float() - o.float()).abs().max() < TOL
    x[4] = x[4].flip(0)                                          # pairs broken: output must change
    assert (run(x).float() - o.float()).abs().max() > 1e-2

@pytest.mark.parametrize("which", ["q", "ks", "vs", "kp", "vp"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite(which, bad):
    x = list(data(3, 200, 130, 4, seed=10)); i = "q ks vs kp vp".split().index(which)
    x[i] = x[i].clone()
    if which in ("kp", "vp"): x[i][77, 2, 5] = bad
    else: x[i][1, 70, 2, 5] = bad
    o = run(x, 64); strict = bad != bad or which not in ("ks", "kp")   # an Inf key may get logit -Inf (weight 0): only NaN keys must poison
    if which == "q": assert not torch.isfinite(o[1, 70, 2]).any(); n = (1,)
    elif which == "ks": assert not strict or not torch.isfinite(o[1, 64:, 2]).any(); n = (1,)
    elif which == "vs": assert not torch.isfinite(o[1, 64:, 2, 5]).any(); n = (1,)
    elif which == "kp": assert not strict or not torch.isfinite(o[:, :, 2]).any(); n = (0, 1, 2)
    else: assert not torch.isfinite(o[:, :, 2, 5]).any(); n = (0, 1, 2)
    ok = torch.ones(3, 4, dtype=torch.bool); ok[list(n), 2] = False
    assert torch.isfinite(o.transpose(1, 2)[ok.cuda()]).all()
    if which == "q": assert torch.isfinite(o[1, :70]).all() and torch.isfinite(o[1, 71:]).all()

def test_deterministic():
    x = data(4, 500, 196, 6, seed=11); assert torch.equal(run(x, 98), run(x, 98))
def test_fp64_spot():
    x = data(3, 784, 196, 6, seed=12)
    assert (run(x, 98).double() - I.reference(*x, 98, dtype=torch.float64)).abs().max() < TOL
def test_reference_fp64():
    x = data(3, 400, 196, 4, seed=13)
    assert (I.reference(*x, 98) - I.reference(*x, 98, dtype=torch.float64)).abs().max() < 2e-6
