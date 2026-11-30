"""Additive stress for the scaled path's lazy max (locked suite untouched): row maxima that move across key tiles."""
import os, pytest, torch, impls
attn = impls.get(os.environ.get("VOLTA_IMPL", "kernel")); D = 64
def run(a, sc, P=10**6, lens=None, L=None):
    """q_i = e0*8 (after rms); k_j has component a_j in [-1,1] along e0 so logit(j) = 8 * a_j * sc^2 (and FP16 rounding)."""
    L = len(a); H, B = 3, 2; g = torch.Generator("cuda").manual_seed(0)
    q = torch.zeros(B, L, H, D, device="cuda"); q[..., 0] = 1
    k = torch.zeros(B, L, H, D, device="cuda"); k[..., 0] = a[None, :, None]; k[..., 1] = (1 - a * a).clamp_min(0).sqrt()[None, :, None]
    v = torch.rand(B, L, H, D, device="cuda", generator=g) * 2 - 1
    q, k, v = q.half(), k.half(), v.half(); s = torch.full((D,), sc, device="cuda")
    with torch.no_grad():
        o = attn(q, k, v, P, lens, s, s); r = impls.reference(q, k, v, P, lens, s, s, dtype=torch.float64); st = impls.stock(q, k, v, P, lens, s, s)
    assert torch.isfinite(o).all()
    e = (o.double() - r).abs().max().item(); es = (st.double() - r).abs().max().item()
    assert e < max(1e-3, 1.5 * es), f"kernel {e:.2e} stock {es:.2e}"
ramp = lambda n: torch.linspace(-1, 1, n, device="cuda")
@pytest.mark.parametrize("sc", [0.5, 1.0, 1.5, 2.0, 4.0, 8.0])
@pytest.mark.parametrize("name", ["up", "down", "spike_last", "spike_first", "saw", "step9", "step11", "random"])
def test_moving_max(name, sc):
    n = 400; a = {"up": ramp(n), "down": ramp(n).flip(0), "saw": ramp(50).repeat(8), "random": torch.rand(n, device="cuda", generator=torch.Generator("cuda").manual_seed(3)) * 2 - 1}.get(name)
    if name == "spike_last": a = torch.full((n,), -1., device="cuda"); a[-1] = 1
    if name == "spike_first": a = torch.full((n,), -1., device="cuda"); a[0] = 1
    if name.startswith("step"):           # 4 plateaus separated by 9 or 11 logits (if reachable), just below/above the threshold of 10
        d = float(name[4:]) / (8 * sc * sc); a = torch.clamp(-1 + d * (torch.arange(n, device="cuda") // 100), -1, 1)
    run(a, sc)
def test_lens_and_frames():
    a = torch.rand(393, device="cuda", generator=torch.Generator("cuda").manual_seed(5)) * 2 - 1
    run(a, 3.0, P=49, lens=torch.tensor([393, 130], device="cuda"))
