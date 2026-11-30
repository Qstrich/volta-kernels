// Kernel 2, v2: raw mma.sync m8n8k4 (sm_70). Probability tile stays in registers (one shfl_xor exchange per 8 keys).
// Query rows of all candidates are flattened (fr = n*Ls8 + i, Ls8 = Ls rounded up to 8, so each quad pair's 8 rows share one candidate): the shared prefix is processed for any 8 rows at once,
// then each block runs over the suffixes of the candidates its rows belong to.
// m8n8k4 layouts (probed, step6/probe): quad pair qp=(lane%16)/4, t=lane%4, hi=lane>=16.
//   A: thread holds row t+4hi, k 0..3.  B: thread holds col t+4hi, k 0..3.
//   C (f32): rows R=(t&1)+4hi and R+2; c_i = (R + 2*((i>>1)&1), C0 + (i&1) + 4*(i>>2)), C0 = 2*(t>>1).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
constexpr int D = 64, KT = 64, KP = 72;          // key tile, padded smem row (halves)
constexpr float SC = 0.125f * 1.4426950408889634f, LAZY = 14.f;   // base-2 logits; rescale when a logit tops the shift by 2^14
struct Str { long b, l, h; };

__device__ __forceinline__ void mma(float* d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pack(float a, float b) { half2 h = __floats2half2_rn(a, b); return *(unsigned*)&h; }

template <int WARPS> __global__ void __launch_bounds__(WARPS * 32) kv2_k(
    const half* __restrict__ q, Str sq, const half* __restrict__ ks, Str sks, const half* __restrict__ vs, Str svs,
    const half* __restrict__ kp, Str skp, const half* __restrict__ vp, Str svp, half* __restrict__ o, int H, int Lpre, int Ls, int Ls8, int NL, int P,
    float* __restrict__ po, float2* __restrict__ pml, int tps) {   // split prefix: blockIdx.z handles prefix tiles [z*tps, (z+1)*tps); last z also the suffix
  constexpr int NT = WARPS * 32, RB = WARPS * 32;
  __shared__ __align__(16) half Ks[KT * KP], Vt[D * KP];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, t = lane & 3, hi = lane >> 4, qp = (lane & 15) >> 2;
  const int col = t + 4 * hi, R = (t & 1) + 4 * hi, C0 = 2 * (t >> 1), h = blockIdx.y;
  const int row0 = blockIdx.x * RB, rq = row0 + (w * 4 + qp) * 8;   // this quad pair's 8 rows
  // Q as A fragments: row rq+col, 16 k-steps x 2 regs
  unsigned Qa[16][2];
  const int qc = rq / Ls8;                         // this quad pair's candidate
  { const int i = rq + col - qc * Ls8;
    if (rq < NL && i < Ls) { const int n = qc; const uint4* p = (const uint4*)(q + n * sq.b + i * sq.l + h * sq.h);
      for (int c = 0; c < 8; c++) { uint4 u = p[c]; Qa[2 * c][0] = u.x; Qa[2 * c][1] = u.y; Qa[2 * c + 1][0] = u.z; Qa[2 * c + 1][1] = u.w; } }
    else for (int c = 0; c < 16; c++) Qa[c][0] = Qa[c][1] = 0u; }
  int cand[2], flim[2];                            // accumulator rows R, R+2: candidate and suffix-key limit
  for (int r = 0; r < 2; r++) { const int i = rq + R + 2 * r - qc * Ls8;
    if (rq < NL && i < Ls) { cand[r] = qc; flim[r] = min((i / P + 1) * P, Ls); } else { cand[r] = -1; flim[r] = 0; } }
  float O[8][8], mx[2] = {-INFINITY, -INFINITY}, sum[2] = {0.f, 0.f};
  for (int a = 0; a < 8; a++) for (int b = 0; b < 8; b++) O[a][b] = 0.f;

  auto load = [&](const half* kg, long kl, const half* vg, long vl, int j0, int jn) {   // keys j0..j0+63 of a source with jn keys
    __syncthreads();
    for (int x = tid; x < KT * 8; x += NT) {
      const int r = x >> 3, c = x & 7, j = j0 + r; uint4 kk = make_uint4(0, 0, 0, 0), vv = kk;
      if (j < jn) { kk = ((const uint4*)(kg + (long)j * kl))[c]; vv = ((const uint4*)(vg + (long)j * vl))[c]; }
      *(uint4*)(Ks + r * KP + c * 8) = kk;
      const half* hv = (const half*)&vv;
      for (int e = 0; e < 8; e++) Vt[(c * 8 + e) * KP + r] = hv[e];
    }
    __syncthreads();
  };
  // one 64-key tile; vis(r, j) for key j within the tile (0..63)
  auto tile = [&](auto vis, bool masked, int vc) {   // vc >= 0: V is candidate vc's; zero it for other quad pairs (0*NaN)
    for (int c2 = 0; c2 < KT; c2 += 16) {
      float s[2][8];
      for (int ch = 0; ch < 2; ch++) {
        for (int b = 0; b < 8; b++) s[ch][b] = 0.f;
        const uint4* kb = (const uint4*)(Ks + (c2 + ch * 8 + col) * KP);
        for (int c = 0; c < 8; c++) { uint4 u = kb[c]; mma(s[ch], Qa[2 * c][0], Qa[2 * c][1], u.x, u.y); mma(s[ch], Qa[2 * c + 1][0], Qa[2 * c + 1][1], u.z, u.w); }
      }
      bool need = false;
      for (int ch = 0; ch < 2; ch++) for (int i = 0; i < 8; i++) {
        const int r = (i >> 1) & 1, j = c2 + ch * 8 + C0 + (i & 1) + 4 * (i >> 2);
        float x = s[ch][i] * SC; if (masked && !vis(r, j)) x = -INFINITY;
        s[ch][i] = x; need |= x > mx[r] + LAZY;
      }
      if (__any_sync(0xffffffffu, need)) {
        float m[2] = {-INFINITY, -INFINITY};
        for (int ch = 0; ch < 2; ch++) for (int i = 0; i < 8; i++) { const int r = (i >> 1) & 1; m[r] = fmaxf(m[r], s[ch][i]); }
        for (int r = 0; r < 2; r++) {
          m[r] = fmaxf(m[r], __shfl_xor_sync(0xffffffffu, m[r], 2));
          const float nw = m[r] > mx[r] + LAZY ? m[r] : mx[r], f = mx[r] == nw ? 1.f : exp2f(mx[r] - nw);   // per-row decision: rows stay independent
          sum[r] *= f; mx[r] = nw;
          for (int a = 0; a < 8; a++) { O[a][2 * r] *= f; O[a][2 * r + 1] *= f; O[a][4 + 2 * r] *= f; O[a][5 + 2 * r] *= f; }
        }
      }
      for (int ch = 0; ch < 2; ch++) {
        float p[8];
        for (int i = 0; i < 8; i++) {
          const int r = (i >> 1) & 1; const float x = s[ch][i];
          p[i] = x == -INFINITY ? 0.f : __half2float(__float2half(exp2f(x - mx[r])));
          sum[r] += p[i];
        }
        // rows R: (p0,p1) cols C0.., (p4,p5) cols C0+4..; rows R+2: (p2,p3), (p6,p7). t<2 keeps row R, t>=2 keeps row R+2.
        const bool lo = t < 2;
        const unsigned k0 = lo ? pack(p[0], p[1]) : pack(p[2], p[3]), k1 = lo ? pack(p[4], p[5]) : pack(p[6], p[7]);
        const unsigned s0 = lo ? pack(p[2], p[3]) : pack(p[0], p[1]), s1 = lo ? pack(p[6], p[7]) : pack(p[4], p[5]);
        const unsigned r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
        const unsigned A[2][2] = {{lo ? k0 : r0, lo ? r0 : k0}, {lo ? k1 : r1, lo ? r1 : k1}};
        for (int ks4 = 0; ks4 < 2; ks4++) {
          const int kb = c2 + ch * 8 + ks4 * 4;
          const bool vz = vc >= 0 && vc != qc;
          for (int a = 0; a < 8; a++) { uint2 u = *(const uint2*)(Vt + (a * 8 + col) * KP + kb); if (vz) u = make_uint2(0u, 0u); mma(O[a], A[ks4][0], A[ks4][1], u.x, u.y); }
        }
      }
    }
  };
  // phase 1: shared prefix (no mask except the tail of the last tile)
  const half *kpg = kp + h * skp.h, *vpg = vp + h * svp.h;
  const int z = blockIdx.z, nz = gridDim.z, jbeg = z * tps * KT, jend = min(Lpre, (z + 1) * tps * KT);
  for (int j0 = jbeg; j0 < jend; j0 += KT) {
    load(kpg, skp.l, vpg, svp.l, j0, Lpre);
    const int jn = Lpre - j0;
    if (jn >= KT) tile([&](int, int) { return true; }, false, -1);
    else tile([&](int, int j) { return j < jn; }, true, -1);
  }
  // phase 2: suffixes of the candidates present in this block
  const int last = min(row0 + RB, NL) - 1, cf = row0 / Ls8, cl = last / Ls8;
  for (int c = cf; c <= cl && z == nz - 1; c++) {
    const int imax = c == cl ? min(last - c * Ls8, Ls - 1) : Ls - 1, lim = min((imax / P + 1) * P, Ls);
    const half *kg = ks + c * sks.b + h * sks.h, *vg = vs + c * svs.b + h * svs.h;
    for (int j0 = 0; j0 < lim; j0 += KT) {
      load(kg, sks.l, vg, svs.l, j0, Ls);
      tile([&](int r, int j) { return cand[r] == c && j0 + j < flim[r]; }, true, c);
    }
  }
  for (int r = 0; r < 2; r++) {
    sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 2);
    if (cand[r] < 0) continue;
    const int i = rq + R + 2 * r - qc * Ls8;
    if (nz > 1) {                                  // partial result: unnormalized O, shift and sum
      const long pr = ((long)z * NL + rq + R + 2 * r) * H + h; float* pp = po + pr * D;
      for (int a = 0; a < 8; a++) {
        *(float2*)(pp + a * 8 + C0) = make_float2(O[a][2 * r], O[a][2 * r + 1]);
        *(float2*)(pp + a * 8 + C0 + 4) = make_float2(O[a][4 + 2 * r], O[a][5 + 2 * r]);
      }
      if (!(t >> 1)) pml[pr] = make_float2(mx[r], sum[r]);
      continue;
    }
    const float inv = 1.f / sum[r]; half* op = o + (((long)qc * Ls + i) * H + h) * D;
    for (int a = 0; a < 8; a++) {
      *(unsigned*)(op + a * 8 + C0) = pack(O[a][2 * r] * inv, O[a][2 * r + 1] * inv);
      *(unsigned*)(op + a * 8 + C0 + 4) = pack(O[a][4 + 2 * r] * inv, O[a][5 + 2 * r] * inv);
    }
  }
}

// merge nz partials: one warp per (row, head), 2 dims per lane
__global__ void kv2_merge(const float* __restrict__ po, const float2* __restrict__ pml, half* __restrict__ o, int nz, int NL, int H, int Ls, int Ls8) {
  const long x = (long)blockIdx.x * 8 + (threadIdx.x >> 5); const int lane = threadIdx.x & 31;
  if (x >= (long)NL * H) return;
  const int fr = (int)(x / H), h = (int)(x - (long)fr * H), n = fr / Ls8, i = fr - n * Ls8;
  if (i >= Ls) return;
  float M = -INFINITY; for (int z = 0; z < nz; z++) M = fmaxf(M, pml[z * (long)NL * H + x].x);
  float a0 = 0.f, a1 = 0.f, l = 0.f;
  for (int z = 0; z < nz; z++) {
    const long pr = z * (long)NL * H + x; const float2 ml = pml[pr];
    const float wgt = ml.x == -INFINITY ? 0.f : exp2f(ml.x - M);
    const float2 v = ((const float2*)(po + pr * D))[lane];
    a0 += v.x * wgt; a1 += v.y * wgt; l += ml.y * wgt;
  }
  ((half2*)(o + (((long)n * Ls + i) * H + h) * D))[lane] = __floats2half2_rn(a0 / l, a1 / l);
}
static bool aligned(const at::Tensor& t) {
  if (t.stride(-1) != 1 || (uintptr_t)t.data_ptr() % 16) return false;
  for (int i = 0; i < t.dim() - 1; i++) if (t.stride(i) % 8 && t.size(i) > 1) return false;
  return true;
}
at::Tensor attn_kv2(at::Tensor q, at::Tensor ks, at::Tensor vs, at::Tensor kp, at::Tensor vp, long P, long warps, long nsplit) {   // nsplit 0: auto
  TORCH_CHECK(q.dim() == 4 && q.size(3) == D && q.sizes() == ks.sizes() && q.sizes() == vs.sizes(), "q,ks,vs must be [N,Ls,H,64] and equal");
  TORCH_CHECK(kp.dim() == 3 && kp.sizes() == vp.sizes() && kp.size(1) == q.size(2) && kp.size(2) == D, "kp,vp must be [Lpre,H,64]");
  for (auto& t : {q, ks, vs, kp, vp}) TORCH_CHECK(t.is_cuda() && t.dtype() == at::kHalf, "inputs must be cuda FP16");
  TORCH_CHECK(warps == 1 || warps == 2 || warps == 4 || warps == 8);
  const int Nc = q.size(0), Ls = q.size(1), H = q.size(2), Lpre = kp.size(0);
  const int Ls8 = (Ls + 7) / 8 * 8;
  TORCH_CHECK(Nc > 0 && Ls > 0 && H > 0 && P >= 1 && (long)Nc * Ls8 < (1L << 31) && H < 65536);
  auto pr = [](at::Tensor t) { return aligned(t) ? t : t.contiguous(); };
  q = pr(q); ks = pr(ks); vs = pr(vs); kp = pr(kp); vp = pr(vp);
  at::Tensor o = at::empty({Nc, Ls, H, D}, q.options());
  auto s4 = [](const at::Tensor& t) { return Str{t.stride(0), t.stride(1), t.stride(2)}; };
  auto s3 = [](const at::Tensor& t) { return Str{0, t.stride(0), t.stride(1)}; };
  auto p = [](const at::Tensor& t) { return (const half*)t.data_ptr(); };
  const int NL = Nc * Ls8, rb = (int)warps * 32, gx = (NL + rb - 1) / rb, nt = (Lpre + KT - 1) / KT;
  int nz = (int)nsplit;
  if (nz <= 0) { const long want = 2L * at::cuda::getCurrentDeviceProperties()->multiProcessorCount, have = (long)gx * H;   // aim for 2 waves
                 nz = have >= want ? 1 : (int)std::min<long>((want + have - 1) / have, std::max(nt, 1)); }
  nz = std::max(1, std::min(nz, std::max(nt, 1)));
  const int tps = nt ? (nt + nz - 1) / nz : 0; if (tps) nz = (nt + tps - 1) / tps;
  at::Tensor po, pml;
  if (nz > 1) { po = at::empty({nz, NL, H, D}, q.options().dtype(at::kFloat)); pml = at::empty({nz, NL, H, 2}, q.options().dtype(at::kFloat)); }
  auto st = c10::cuda::getCurrentCUDAStream().stream();
  auto k = warps == 1 ? kv2_k<1> : warps == 2 ? kv2_k<2> : warps == 4 ? kv2_k<4> : kv2_k<8>;
  k<<<dim3(gx, H, nz), rb, 0, st>>>(p(q), s4(q), p(ks), s4(ks), p(vs), s4(vs), p(kp), s3(kp), p(vp), s3(vp),
      (half*)o.data_ptr(), H, Lpre, Ls, Ls8, NL, (int)std::min<long>(P, Ls),
      nz > 1 ? po.data_ptr<float>() : nullptr, nz > 1 ? (float2*)pml.data_ptr() : nullptr, tps);
  if (nz > 1) kv2_merge<<<(int)(((long)NL * H + 7) / 8), 256, 0, st>>>(po.data_ptr<float>(), (const float2*)pml.data_ptr(), (half*)o.data_ptr(), nz, NL, H, Ls, Ls8);
  cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
  return o;
}
