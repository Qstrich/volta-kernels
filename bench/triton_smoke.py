"""Triton smoke test on V100: version, a vector add, an FP16 tl.dot matmul, and torch.compile of a small attention block."""
import json, os, traceback, torch
from common import hold_ballast
hold_ballast(); res = {"torch": torch.__version__, "cap": torch.cuda.get_device_capability()}
def step(name, f):
    try: res[name] = f()
    except Exception as e: res[name] = f"FAIL {type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"; traceback.print_exc()
step("triton", lambda: __import__("triton").__version__)
import triton, triton.language as tl
@triton.jit
def add_k(x, y, o, n, BS: tl.constexpr):
    i = tl.program_id(0) * BS + tl.arange(0, BS); m = i < n
    tl.store(o + i, tl.load(x + i, mask=m) + tl.load(y + i, mask=m), mask=m)
def add():
    x, y = torch.randn(10000, device="cuda"), torch.randn(10000, device="cuda"); o = torch.empty_like(x)
    add_k[(triton.cdiv(10000, 1024),)](x, y, o, 10000, BS=1024); torch.cuda.synchronize()
    return f"max err {(o - x - y).abs().max().item():.1e}"
step("vector_add", add)
@triton.jit
def mm_k(a, b, c, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm, rn, rk = pm * BM + tl.arange(0, BM), pn * BN + tl.arange(0, BN), tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        acc += tl.dot(tl.load(a + rm[:, None] * K + (k0 + rk)[None]), tl.load(b + (k0 + rk)[:, None] * N + rn[None]))
    tl.store(c + rm[:, None] * N + rn[None], acc.to(tl.float16))
def mm():
    n = 2048; a, b = (torch.randn(n, n, device="cuda", dtype=torch.float16) for _ in range(2)); c = torch.empty_like(a)
    f = lambda: mm_k[(n // 64, n // 64)](a, b, c, n, n, n, BM=64, BN=64, BK=32)
    f(); torch.cuda.synchronize()
    err = ((c.float() - a.float() @ b.float()).abs().max() / (a.float() @ b.float()).abs().max()).item()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
    for _ in range(20): f()
    e.record(); e.synchronize(); ms = s.elapsed_time(e) / 20
    return {"rel_err": err, "ms": ms, "tflops": 2 * n**3 / ms / 1e9}
step("fp16_dot", mm)
def comp():
    m = torch.nn.Sequential(torch.nn.LayerNorm(384), torch.nn.Linear(384, 1536), torch.nn.GELU(), torch.nn.Linear(1536, 384)).cuda().half()
    x = torch.randn(4096, 384, device="cuda", dtype=torch.float16)
    c = torch.compile(m); y = c(x); torch.cuda.synchronize()
    return f"max err {(y - m(x)).abs().max().item():.1e}"
step("torch_compile_mlp", comp)
print(json.dumps(res)); open(os.environ["OUT"] + "/triton_smoke.json", "w").write(json.dumps(res, indent=1))
