# volta-kernels

FP16 attention kernels for V100 (sm_70), written in CUDA C++ with raw `mma.sync` tensor-core instructions.
FlashAttention does not support Volta, so the baseline is PyTorch's memory-efficient SDPA.

| Kernel | Use | Speed vs best stock baseline | Memory |
|---|---|---|---|
| 1. Block-causal attention + QK RMS-norm | Training (forward + backward) | Forward 1.45-4.43x; forward+backward 1.53-2.31x | Below stock |
| 2. Prefix-shared KV-cache attention | Inference (N candidates share one prefix) | 1.05-2.93x | Far below stock from N=32 up (49 vs 932 MiB at N=128) |

All measured on one V100. Forward+backward figures cover sizes where the GPU, not Python launch overhead, is the
bottleneck (kernel ≥ 1.5 ms). Small sizes are faster too, but the timings are noisy.

## Kernel 1: block-causal attention with QK-norm

```python
from volta_attn import attn
out = attn(q, k, v, P, lens=None, sq=None, sk=None)   # autograd supported
```

- `q, k, v`: `[B, L, H, 64]` FP16. Token `i` is in frame `i // P`.
- Query `i` sees key `j` if `j // P <= i // P` and `j < lens[b]`. Output rows `>= lens[b]` are exactly zero.
- Q and K are RMS-normalized in FP32 (eps 2^-23), then multiplied by optional learned per-dimension FP32 scales `sq, sk` of shape `[64]`.
- Logits are `q·k / 8`, and the softmax runs in FP32.
- Gradients are returned for `q`, `k`, `v`, `sq` and `sk`.

Representative timings (T=8 frames of 196 tokens, 16 heads, batch 16, no learned scales):

| | Stock | Kernel | Speedup |
|---|---|---|---|
| Forward | 7.45 ms | 3.45 ms | 2.16x |
| Forward + backward | 37.95 ms | 17.02 ms | 2.23x |

## Kernel 2: prefix-shared KV-cache attention (inference only)

```python
from volta_kv import attn_kv
out = attn_kv(q, ks, vs, kp, vp, P=None)
```

- `kp, vp`: `[Lpre, H, 64]` FP16, one prefix shared by all `N` candidates.
- `q, ks, vs`: `[N, Ls, H, 64]` FP16, each candidate's own suffix.
- A suffix query sees the whole prefix, plus suffix keys `j` with `j // P <= i // P`. With `P=None`, it sees the whole suffix.
- Inputs are expected to be normalized already (no QK-norm). Logits are `q·k / 8`, and the softmax runs in FP32.

Representative timings (8-frame prefix, 196-token suffix, 16 heads):

| Candidates | Expand + SDPA | Split stock | Kernel |
|---|---|---|---|
| 1 | 0.200 ms | 0.475 ms | 0.114 ms |
| 8 | 1.037 ms | 0.680 ms | 0.645 ms |
| 32 | 3.473 ms | 2.284 ms | 1.764 ms |
| 128 | 13.342 ms | 8.691 ms | 6.655 ms |

"Split stock" runs one SDPA over the shared prefix for all candidates and one per candidate over the suffix,
then merges the two by log-sum-exp. It is the faster stock baseline for long prefixes with many candidates;
expand + SDPA is faster for short prefixes or few candidates. Speedups are measured against whichever is faster.

## What changed, in order

1. **Baselines and ceilings.** Only the memory-efficient and math SDPA backends run on V100, since flash and cuDNN
   need sm80+. Measured ceilings: 92 TFLOPS FP16 matmul, 808 GB/s HBM.
2. **Kernel 1 forward, WMMA.** The frame mask is computed from token indices, and the QK-norm runs in a short
   pre-pass. A lazy running max rescales only when a logit grows by more than about 10 (natural-log units), so
   learned scales cost almost nothing.
3. **Kernel 1 backward, WMMA.** The first version left the norm gradient and padding in PyTorch, which made it
   slower than stock at large sizes. Moving them into two small CUDA passes, and dropping a CPU sync, made it
   1.30-1.73x faster than stock.
4. **Kernel 2, WMMA.** Beat expand + SDPA, but was up to 25% slower than the split stock version.
5. **Kernel 2 rewritten with `mma.sync` m8n8k4.** Attention weights stay in registers instead of going through
   shared memory. Candidates' query rows are packed together, so a 196-row suffix no longer pads to 256. When
   there are few candidates, the prefix is split across blocks and the partial results merged.
6. **Kernel 1 forward and backward rewritten with `mma.sync`.** The same approach brought the largest training
   shape from 23.15 to 17.02 ms.

Things that did not help (register caps, 32- or 128-row WMMA blocks, 1, 2 or 8 warps per block, Q in shared memory,
forced prefix splits) are listed in the report for each step.

Selecting implementations (for comparison only; the defaults are the fastest):

| Variable | Values | Default |
|---|---|---|
| `VOLTA_K1_IMPL` | `0` WMMA, `2`/`4` mma.sync with 2/4 warps per block | `4` |
| `VOLTA_K1B_IMPL` | same, for the backward | `4` |
| `VOLTA_KV_IMPL` | `mma<W>[s<S>]` (W warps per block, S prefix splits, default auto), `wmma64`, `wmma128` | `mma4` |

## Layout

| Path | Contents |
|---|---|
| `docker/Dockerfile` | CUDA 12.6.3 devel, Ubuntu 24.04, Python 3.12, torch 2.12.1+cu126 |
| `ext/` | Kernels (`attn_fwd.cu`, `attn_bwd.cu`, `attn_kv.cu`, `attn_kv2.cu`), bindings (`triad.cu`), Python wrappers, `build.sh` |
| `tests/` | Locked parity suites: `test_parity.py` (kernel 1), `test_kv.py` (kernel 2), `test_lazy.py` (rescale stress) |
| `bench/` | Benchmarks and GPU job scripts |
| `probe/` | Probe of the `mma.sync` m8n8k4 register layout |

## Build, test, benchmark

Build without a GPU:

```bash
docker build -t volta-kernels:cu126 docker/
docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD:$PWD -w $PWD volta-kernels:cu126 ext/build.sh
```

GPU work goes through the gpuq queue. This command runs all tests, then the kernel 1 forward and backward
benchmarks:

```bash
gpuq.py submit NAME --image volta-kernels:cu126 --code $PWD --shards 1 --out OUTDIR \
  --cmd "env IMPLS='4' bash bench/job_k1_impls.sh OUTDIR"
```

`bench/job_k2.sh OUTDIR` does the same for kernel 2. Stock and kernel are always timed in the same job on the same GPU.

## Correctness

- The reference is the same math in FP32, with FP64 spot checks.
- Output tolerance is max abs error < 1e-3, divided by max|V| when |V| > 1. Gradients must be within 2e-3 relative error.
- Both suites cover odd sizes, uneven batch lengths, extreme logits, large values, NaN/Inf, causality and determinism.
- The suites were written and locked (`PARITY.sha256`, `PARITY_KV.sha256`) before any kernel work. Stock passes
  them, and every deliberately broken version (15 for kernel 1, 9 for kernel 2) fails.

Current status: 265/265 pass.

## Limits

- Head dim 64 only, and sm_70 only.
- Kernel 2 is inference only.
- Tested on random data. No real training run yet.
- One precision edge case: if a few tokens' output gradients are about 10^4 times the rest, the median per-token
  error of dQ is 0.4% (stock 0.06%). It stays at or below 0.08% up to 10^3x.
- At small sizes, Python launch overhead dominates both stock and kernel; CUDA graphs would help there.
- GPU performance counters (ncu) were unavailable, so tuning was by measurement only.
