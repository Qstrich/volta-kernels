// Kernel 1 forward: fused block-causal attention with QK RMS-norm, FP16 tensor cores (WMMA), FP32 softmax. sm_70.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <mma.h>
#include <cuda_fp16.h>
using namespace nvcuda;
#ifndef LAZY
#define LAZY 1
#endif
#ifndef EX2
#define EX2 1
#endif
#ifndef MROW
#define MROW 64
#endif
constexpr int M = MROW, N = 64, D = 64, WARPS = M / 16, THR = M * 2, NWARP = 8;   // NWARP: norm pre-pass
#if EX2
__device__ __forceinline__ float ex(float x) { return exp2f(x * 1.4426950408889634f); }
#else
__device__ __forceinline__ float ex(float x) { return expf(x); }
#endif
struct Str { long b, l, h; };   // element strides of a [B,L,H,64] tensor (last dim contiguous)

// ---- pre-pass: x -> rms_norm(x) * s in FP32, stored FP16 as [B,H,Lp,64]; rows >= L are zero ----
__global__ void norm_k(const half* __restrict__ x, Str st, half* __restrict__ out, const float* s, int B, int H, int L, int Lp) {
  const int lane = threadIdx.x & 31, tok = blockIdx.x * NWARP + (threadIdx.x >> 5);
  const int b = tok / (H * Lp), rem = tok - b * H * Lp, h = rem / Lp, l = rem - h * Lp;
  if (b >= B) return;
  half2* dst = (half2*)(out + (long)tok * D) + lane;
  if (l >= L) { *dst = __float2half2_rn(0.f); return; }
  const half2 v = ((const half2*)(x + b * st.b + l * st.l + h * st.h))[lane];
  float a0 = __low2float(v), a1 = __high2float(v), ss = a0 * a0 + a1 * a1;
  for (int k = 16; k; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
  const float r = 1.f / sqrtf(ss * (1.f / D) + 1.1920928955078125e-7f);
  a0 *= r; a1 *= r;
  if (s) { a0 *= s[lane * 2]; a1 *= s[lane * 2 + 1]; }
  *dst = __floats2half2_rn(a0, a1);
}

typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> FA;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> FBc;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> FBr;
typedef wmma::fragment<wmma::accumulator, 16, 16, 16, float> FC;

// one value per accumulator element -> per-row reduction across the warp, result back per element
template <bool MAX> __device__ __forceinline__ void row_reduce(float* v, const int* id, float* buf, float* rowv, int lane) {
  for (int e = 0; e < 8; e++) buf[id[e]] = v[e];
  __syncwarp();
  if (lane < 16) {
    float a = buf[lane * 16];
    for (int c = 1; c < 16; c++) { float x = buf[lane * 16 + c]; a = MAX ? fmaxf(a, x) : a + x; }
    rowv[lane] = a;
  }
  __syncwarp();
  for (int e = 0; e < 8; e++) v[e] = rowv[id[e] >> 4];
}

template <bool SC, bool ST> __global__ void attn_k(const half* __restrict__ q, const half* __restrict__ k, const half* __restrict__ v, Str sv,
                                          half* __restrict__ o, const int* lens, int H, int L, int Lp, int P, float2* stat) {
  __shared__ half Ks[N * D], Vs[N * D], Ps[WARPS * 16 * 16];
  __shared__ float buf[WARPS * 256], rowv[WARPS * 16], idx[256];
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int nt = Lp / M, b = blockIdx.x / (H * nt), rem = blockIdx.x - b * H * nt, h = rem / nt, row0 = (rem - h * nt) * M;
  const int len = lens ? min(lens[b], L) : L;
  const int rmax = min(row0 + M, len) - 1;
  half* op = o + ((long)b * L * H + h) * D;                        // output [B,L,H,64] contiguous
  for (int i = tid; i < 256; i += THR) idx[i] = (float)i;
  __syncthreads();
  FC idf; wmma::load_matrix_sync(idf, idx, 16, wmma::mem_row_major);
  int id[8]; for (int e = 0; e < 8; e++) id[e] = (int)idf.x[e];
  const int r0 = row0 + 16 * w;
  FC O[4]; for (int d = 0; d < 4; d++) wmma::fill_fragment(O[d], 0.f);
  float sum[8], mx[8]; int lim[8];
  for (int e = 0; e < 8; e++) {
    int ri = r0 + (id[e] >> 4);
    lim[e] = ri < len ? min((ri / P + 1) * P, len) : 0;
    sum[e] = 0.f; mx[e] = -INFINITY;
  }
  if (rmax >= row0) {
    const int lmax = min((rmax / P + 1) * P, len);
    const int lmin = row0 + M <= len ? min((row0 / P + 1) * P, len) : 0;
    const long base = ((long)b * H + h) * Lp * D;
    FA Qf[4]; for (int d = 0; d < 4; d++) wmma::load_matrix_sync(Qf[d], q + base + (long)r0 * D + d * 16, D);
    const uint4* kg = (const uint4*)(k + base);
    const half* vg = v + b * sv.b + h * sv.h;
    float* mybuf = buf + w * 256; float* myrow = rowv + w * 16; half* myP = Ps + w * 256;
    for (int j0 = 0; j0 < lmax; j0 += N) {
      __syncthreads();
      for (int i = tid; i < N * D / 8; i += THR) {               // 512 uint4 per tile, 256 threads
        int row = i >> 3, c = i & 7;
        ((uint4*)Ks)[i] = kg[(long)(j0 + row) * 8 + c];
        ((uint4*)Vs)[i] = j0 + row < L ? ((const uint4*)(vg + (long)(j0 + row) * sv.l))[c] : make_uint4(0, 0, 0, 0);
      }
      __syncthreads();
      const bool nm = j0 + N > lmin;
      for (int n = 0; n < 4; n++) {                                 // 16 keys at a time: S is one fragment, not four
        FC S; wmma::fill_fragment(S, 0.f);
        for (int d = 0; d < 4; d++) { FBc kb; wmma::load_matrix_sync(kb, Ks + n * 16 * D + d * 16, D); 
          wmma::mma_sync(S, Qf[d], kb, S); }
        const int jb = j0 + n * 16;
        if (SC) {
          // mx[row] is the shift. LAZY: raise it to the running max only when some logit exceeds it by > 10 (FP16 tops out at e^11);
          // smaller weights are relative to a row max >= the shift, so FP16 underflow is harmless.
          bool need = !LAZY;
          float m[8];
          for (int e = 0; e < 8; e++) {
            m[e] = !nm || jb + (id[e] & 15) < lim[e] ? S.x[e] * 0.125f : -INFINITY;
            need |= m[e] > mx[e] + 10.f;
          }
          if (__any_sync(0xffffffffu, need)) {
            row_reduce<true>(m, id, mybuf, myrow, lane);
            for (int e = 0; e < 8; e++) {
              float nw = fmaxf(mx[e], m[e]), f = mx[e] == nw ? 1.f : ex(mx[e] - nw);
              sum[e] *= f; for (int d = 0; d < 4; d++) O[d].x[e] *= f;
              mx[e] = nw;
            }
          }
        }
        for (int e = 0; e < 8; e++) {
          float x = S.x[e] * 0.125f;
          if (SC) x -= mx[e];
          half ph = __float2half(ex(x));
          if (nm && jb + (id[e] & 15) >= lim[e]) ph = __float2half(0.f);
          sum[e] += __half2float(ph);
          myP[(id[e] >> 4) * 16 + (id[e] & 15)] = ph;
        }
        __syncwarp();
        FA pf; wmma::load_matrix_sync(pf, myP, 16);
        __syncwarp();
        for (int d = 0; d < 4; d++) { FBr vb; wmma::load_matrix_sync(vb, Vs + n * 16 * D + d * 16, D); wmma::mma_sync(O[d], pf, vb, O[d]); }
      }
    }
    row_reduce<false>(sum, id, mybuf, myrow, lane);
  }
  for (int e = 0; e < 8; e++) {
    int ri = r0 + (id[e] >> 4);
    if (ri >= L) continue;
    const float inv = 1.f / sum[e];
    if (ST && !(id[e] & 15)) stat[((long)b * H + h) * Lp + ri] = make_float2(SC && lim[e] ? mx[e] : 0.f, lim[e] ? inv : 0.f);
    for (int d = 0; d < 4; d++) op[(long)ri * H * D + d * 16 + (id[e] & 15)] = __float2half(lim[e] ? O[d].x[e] * inv : 0.f);
  }
}


// ---- v5: raw mma.sync m8n8k4 (layout in attn_kv2.cu). Quad pair = 8 query rows; block = WARPS*32 rows of one (b, h). ----
constexpr int KT2 = 64, KP2 = 72;
__device__ __forceinline__ void mma884(float* d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pk2(float a, float b) { half2 h = __floats2half2_rn(a, b); return *(unsigned*)&h; }
template <bool SC, bool ST, int WARPS> __global__ void __launch_bounds__(WARPS * 32) attn5_k(const half* __restrict__ q, const half* __restrict__ k,
    const half* __restrict__ v, Str sv, half* __restrict__ o, const int* lens, int H, int L, int Lp, int P, float2* stat) {
  constexpr int NT = WARPS * 32, RB = WARPS * 32; constexpr float C2 = 0.125f * 1.4426950408889634f;
  __shared__ __align__(16) half Ks[KT2 * KP2], Vt[D * KP2];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, t = lane & 3, hi = lane >> 4, qp = (lane & 15) >> 2;
  const int col = t + 4 * hi, R = (t & 1) + 4 * hi, C0 = 2 * (t >> 1), h = blockIdx.y, b = blockIdx.z, row0 = blockIdx.x * RB;
  const int len = lens ? min(lens[b], L) : L, rq = row0 + (w * 4 + qp) * 8;
  const long base = ((long)b * H + h) * Lp;
  unsigned Qa[16][2];
  { const uint4* p = (const uint4*)(q + (base + rq + col) * D);
    for (int c = 0; c < 8; c++) { uint4 u = p[c]; Qa[2 * c][0] = u.x; Qa[2 * c][1] = u.y; Qa[2 * c + 1][0] = u.z; Qa[2 * c + 1][1] = u.w; } }
  int lim[2]; for (int r = 0; r < 2; r++) { const int i = rq + R + 2 * r; lim[r] = i < len ? min((i / P + 1) * P, len) : 0; }
  float O[8][8], mx[2] = {SC ? -INFINITY : 0.f, SC ? -INFINITY : 0.f}, sum[2] = {0.f, 0.f};
  for (int a = 0; a < 8; a++) for (int c = 0; c < 8; c++) O[a][c] = 0.f;
  const int rmax = min(row0 + RB, len) - 1;
  if (rmax >= row0) {
    const int lmax = min((rmax / P + 1) * P, len), lmin = row0 + RB <= len ? min((row0 / P + 1) * P, len) : 0;
    const half* kg = k + base * D; const half* vg = v + b * sv.b + h * sv.h;
    for (int j0 = 0; j0 < lmax; j0 += KT2) {
      __syncthreads();
      for (int x = tid; x < KT2 * 8; x += NT) {
        const int r = x >> 3, c = x & 7, j = j0 + r;
        const uint4 kk = ((const uint4*)(kg + (long)j * D))[c];          // k is padded to Lp (zeros), j < Lp always
        const uint4 vv = j < L ? ((const uint4*)(vg + (long)j * sv.l))[c] : make_uint4(0, 0, 0, 0);
        *(uint4*)(Ks + r * KP2 + c * 8) = kk;
        const half* hv = (const half*)&vv;
        for (int e = 0; e < 8; e++) Vt[(c * 8 + e) * KP2 + r] = hv[e];
      }
      __syncthreads();
      const bool nm = j0 + KT2 > lmin;
      const int cend = min(KT2, lmax - j0);
      for (int c2 = 0; c2 < cend; c2 += 16) {
        float s[2][8];
        for (int ch = 0; ch < 2; ch++) {
          for (int c = 0; c < 8; c++) s[ch][c] = 0.f;
          const uint4* kb = (const uint4*)(Ks + (c2 + ch * 8 + col) * KP2);
          for (int c = 0; c < 8; c++) { uint4 u = kb[c]; mma884(s[ch], Qa[2 * c][0], Qa[2 * c][1], u.x, u.y); mma884(s[ch], Qa[2 * c + 1][0], Qa[2 * c + 1][1], u.z, u.w); }
        }
        bool need = false;
        for (int ch = 0; ch < 2; ch++) for (int i = 0; i < 8; i++) {
          const int r = (i >> 1) & 1, j = j0 + c2 + ch * 8 + C0 + (i & 1) + 4 * (i >> 2);
          float x = s[ch][i] * C2; if (nm && j >= lim[r]) x = -INFINITY;
          s[ch][i] = x; if (SC) need |= x > mx[r] + 14.f;
        }
        if (SC && __any_sync(0xffffffffu, need)) {
          float m[2] = {-INFINITY, -INFINITY};
          for (int ch = 0; ch < 2; ch++) for (int i = 0; i < 8; i++) { const int r = (i >> 1) & 1; m[r] = fmaxf(m[r], s[ch][i]); }
          for (int r = 0; r < 2; r++) {
            m[r] = fmaxf(m[r], __shfl_xor_sync(0xffffffffu, m[r], 2));
            const float nw = m[r] > mx[r] + 14.f ? m[r] : mx[r], f = mx[r] == nw ? 1.f : exp2f(mx[r] - nw);
            sum[r] *= f; mx[r] = nw;
            for (int a = 0; a < 8; a++) { O[a][2 * r] *= f; O[a][2 * r + 1] *= f; O[a][4 + 2 * r] *= f; O[a][5 + 2 * r] *= f; }
          }
        }
        for (int ch = 0; ch < 2; ch++) {
          float p[8];
          for (int i = 0; i < 8; i++) { const int r = (i >> 1) & 1; const float x = s[ch][i];
            p[i] = x == -INFINITY ? 0.f : __half2float(__float2half(exp2f(x - mx[r]))); sum[r] += p[i]; }
          const bool lo = t < 2;
          const unsigned k0 = lo ? pk2(p[0], p[1]) : pk2(p[2], p[3]), k1 = lo ? pk2(p[4], p[5]) : pk2(p[6], p[7]);
          const unsigned s0 = lo ? pk2(p[2], p[3]) : pk2(p[0], p[1]), s1 = lo ? pk2(p[6], p[7]) : pk2(p[4], p[5]);
          const unsigned r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
          const unsigned A[2][2] = {{lo ? k0 : r0, lo ? r0 : k0}, {lo ? k1 : r1, lo ? r1 : k1}};
          for (int ks4 = 0; ks4 < 2; ks4++) {
            const int kb = c2 + ch * 8 + ks4 * 4;
            for (int a = 0; a < 8; a++) { const uint2 u = *(const uint2*)(Vt + (a * 8 + col) * KP2 + kb); mma884(O[a], A[ks4][0], A[ks4][1], u.x, u.y); }
          }
        }
      }
    }
  }
  for (int r = 0; r < 2; r++) {
    sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 2);
    const int i = rq + R + 2 * r; if (i >= L) continue;
    const float inv = lim[r] ? 1.f / sum[r] : 0.f;
    if (ST && !(t >> 1)) stat[base + i] = make_float2(SC && lim[r] ? mx[r] * 0.6931471805599453f : 0.f, inv);   // natural-log units for attn_bwd
    half* op = o + (((long)b * L + i) * H + h) * D;
    for (int a = 0; a < 8; a++) {
      *(unsigned*)(op + a * 8 + C0) = pk2(O[a][2 * r] * inv, O[a][2 * r + 1] * inv);
      *(unsigned*)(op + a * 8 + C0 + 4) = pk2(O[a][4 + 2 * r] * inv, O[a][5 + 2 * r] * inv);
    }
  }
}
static int k1_impl() { static int v = [] { const char* e = getenv("VOLTA_K1_IMPL"); return e ? atoi(e) : 4; }(); return v; }   // 0: WMMA v3; 2/4: mma.sync with 2/4 warps
static Str strides(const at::Tensor& t) { return {t.stride(0), t.stride(1), t.stride(2)}; }
static at::Tensor prep(const at::Tensor& t) {
  bool ok = t.stride(3) == 1 && ((uintptr_t)t.data_ptr() % 16 == 0) && t.stride(0) % 8 == 0 && t.stride(1) % 8 == 0 && t.stride(2) % 8 == 0;
  return ok ? t : t.contiguous();
}
static void chk() { cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e)); }

std::vector<at::Tensor> attn_run(bool stats, at::Tensor q, at::Tensor k, at::Tensor v, long P, c10::optional<at::Tensor> lens, c10::optional<at::Tensor> sq, c10::optional<at::Tensor> sk) {
  TORCH_CHECK(q.dim() == 4 && q.size(3) == D && q.sizes() == k.sizes() && q.sizes() == v.sizes(), "q,k,v must be [B,L,H,64] and equal");
  for (auto& t : {q, k, v}) TORCH_CHECK(t.is_cuda() && t.dtype() == at::kHalf, "q,k,v must be cuda FP16");
  const int B = q.size(0), L = q.size(1), H = q.size(2), Lp = (L + 127) / 128 * 128, ki = k1_impl();
  TORCH_CHECK(P >= 1 && B > 0 && L > 0 && H > 0); const int Pi = (int)std::min<long>(P, L);
  TORCH_CHECK((long)B * H * Lp < (1L << 31) - 8);
  at::Tensor ln, s1, s2;
  if (lens) { TORCH_CHECK(lens->numel() == B); ln = lens->to(q.device(), at::kInt).contiguous(); }
  if (sq) { TORCH_CHECK(sq->numel() == D); s1 = sq->to(q.device(), at::kFloat).contiguous(); }
  if (sk) { TORCH_CHECK(sk->numel() == D); s2 = sk->to(q.device(), at::kFloat).contiguous(); }
  q = prep(q); k = prep(k); v = prep(v);
  auto st = c10::cuda::getCurrentCUDAStream().stream();
  at::Tensor qs = at::empty({B, H, Lp, D}, q.options()), ks = at::empty({B, H, Lp, D}, q.options()), o = at::empty({B, L, H, D}, q.options());
  const int nb = (int)(((long)B * H * Lp + NWARP - 1) / NWARP);
  norm_k<<<nb, 256, 0, st>>>(q.data_ptr<c10::Half>() ? (const half*)q.data_ptr() : nullptr, strides(q), (half*)qs.data_ptr(), s1.defined() ? s1.data_ptr<float>() : nullptr, B, H, L, Lp);
  norm_k<<<nb, 256, 0, st>>>((const half*)k.data_ptr(), strides(k), (half*)ks.data_ptr(), s2.defined() ? s2.data_ptr<float>() : nullptr, B, H, L, Lp);
  const int nblk = B * H * (Lp / M); const int* lp = ln.defined() ? ln.data_ptr<int>() : nullptr;
  at::Tensor sts; float2* sp = nullptr;
  if (stats) { sts = at::empty({B, H, Lp, 2}, q.options().dtype(at::kFloat)); sp = (float2*)sts.data_ptr(); }
#define GO(SC, ST) attn_k<SC, ST><<<nblk, THR, 0, st>>>((const half*)qs.data_ptr(), (const half*)ks.data_ptr(), (const half*)v.data_ptr(), strides(v), (half*)o.data_ptr(), lp, H, L, Lp, Pi, sp)
#define GO5(SC, ST, W) attn5_k<SC, ST, W><<<dim3(Lp / (W * 32), H, B), W * 32, 0, st>>>((const half*)qs.data_ptr(), (const half*)ks.data_ptr(), (const half*)v.data_ptr(), strides(v), (half*)o.data_ptr(), lp, H, L, Lp, Pi, sp)
#define ALL(G, ...) if (sq || sk) { if (stats) G(true, true __VA_ARGS__); else G(true, false __VA_ARGS__); } else { if (stats) G(false, true __VA_ARGS__); else G(false, false __VA_ARGS__); }
  if (ki == 0) { ALL(GO) } else if (ki == 2) { ALL(GO5, , 2) } else { TORCH_CHECK(ki == 4, "VOLTA_K1_IMPL must be 0, 2 or 4"); ALL(GO5, , 4) }
  chk(); if (stats) return {o, qs, ks, sts}; return {o};
}
typedef c10::optional<at::Tensor> OT;
at::Tensor attn_fwd(at::Tensor q, at::Tensor k, at::Tensor v, long P, OT l, OT a, OT b) { return attn_run(false, q, k, v, P, l, a, b)[0]; }
std::vector<at::Tensor> attn_fwd_stats(at::Tensor q, at::Tensor k, at::Tensor v, long P, OT l, OT a, OT b) { return attn_run(true, q, k, v, P, l, a, b); }
