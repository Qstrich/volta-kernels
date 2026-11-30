// Kernel 1 backward, attention part. All inputs [B,H,Lp,64] FP16 padded; go/stat FP32. Grads are FP32 w.r.t. normalized Q,K and V.
//   W = A * (G V^T - go) / 8,  dQ = W K,  dK = W^T Q,  dV = A^T G.  KV=false: own rows are queries; KV=true: own rows are keys.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <mma.h>
#include <cuda_fp16.h>
using namespace nvcuda;
constexpr int D = 64, M = 64, N = 64, THR = 128;
constexpr float AS = 1024.f;                       // keeps A = ~1/L out of FP16 subnormals; undone on output
typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> FA;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> FBc;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> FBr;
typedef wmma::fragment<wmma::accumulator, 16, 16, 16, float> FC;

template <bool KV> __global__ void bwd_k(const half* __restrict__ X, const half* __restrict__ Y, const half* __restrict__ Xo, const half* __restrict__ Yo,
    const float2* __restrict__ stat, const float* __restrict__ go, float* __restrict__ dX, half* __restrict__ dV,
    const int* lens, int H, int L, int Lp, int P, const float* scp) {
  const float sc = *scp;
  __shared__ half Xs[N * D], Ys[N * D], Ps[4 * 256], Ws[4 * 256];
  __shared__ float idx[256], s0[N], s1[N], s2[N];
  const int tid = threadIdx.x, w = tid >> 5;
  const int nt = Lp / M, b = blockIdx.x / (H * nt), rem = blockIdx.x - b * H * nt, h = rem / nt, row0 = (rem - h * nt) * M;
  const int len = lens ? min(lens[b], L) : L, r0 = row0 + 16 * w;
  const long hb = ((long)b * H + h) * Lp, base = hb * D;
  for (int i = tid; i < 256; i += THR) idx[i] = (float)i;
  __syncthreads();
  FC idf; wmma::load_matrix_sync(idf, idx, 16, wmma::mem_row_major);
  int id[8]; for (int e = 0; e < 8; e++) id[e] = (int)idf.x[e];
  FC O[4], OV[4];
  for (int d = 0; d < 4; d++) { wmma::fill_fragment(O[d], 0.f); if (KV) wmma::fill_fragment(OV[d], 0.f); }
  const int rmax = min(row0 + M, len) - 1;
  if (rmax >= row0) {
    const int lo = KV ? row0 / P * P / N * N : 0, hi = KV ? len : min((rmax / P + 1) * P, len);
    FA Xf[4], Yf[4];
    for (int d = 0; d < 4; d++) { wmma::load_matrix_sync(Xf[d], X + base + (long)r0 * D + d * 16, D); wmma::load_matrix_sync(Yf[d], Y + base + (long)r0 * D + d * 16, D); }
    float rm[8], ri_[8], rg[8];
    if (!KV) for (int e = 0; e < 8; e++) { const long r = hb + r0 + (id[e] >> 4); rm[e] = stat[r].x; ri_[e] = stat[r].y; rg[e] = go[r]; }
    int lm[8];                              // visible range of the other axis: KV ? [lm, len) : [0, lm)
    for (int e = 0; e < 8; e++) { const int r = r0 + (id[e] >> 4); lm[e] = KV ? (r < len ? r / P * P : 1 << 30) : (r < len ? min((r / P + 1) * P, len) : 0); }
    const int edge = KV ? rmax / P * P : (row0 + M <= len ? min((row0 / P + 1) * P, len) : 0);
    half *myP = Ps + w * 256, *myW = Ws + w * 256;
    for (int j0 = lo; j0 < hi; j0 += N) {
      __syncthreads();
      for (int i = tid; i < N * D / 8; i += THR) {
        ((uint4*)Xs)[i] = ((const uint4*)(Xo + base + (long)j0 * D))[i];
        ((uint4*)Ys)[i] = ((const uint4*)(Yo + base + (long)j0 * D))[i];
      }
      if (KV && tid < N) { const float2 t = stat[hb + j0 + tid]; s0[tid] = t.x; s1[tid] = t.y; s2[tid] = go[hb + j0 + tid]; }
      __syncthreads();
      const bool nm = KV ? (j0 < edge || j0 + N > len || row0 + M > len) : j0 + N > edge;
      for (int n = 0; n < 4; n++) {
        FC S, C; wmma::fill_fragment(S, 0.f); wmma::fill_fragment(C, 0.f);
        for (int d = 0; d < 4; d++) {
          FBc t; wmma::load_matrix_sync(t, Xs + n * 16 * D + d * 16, D); wmma::mma_sync(S, Xf[d], t, S);
          wmma::load_matrix_sync(t, Ys + n * 16 * D + d * 16, D); wmma::mma_sync(C, Yf[d], t, C);
        }
        for (int e = 0; e < 8; e++) {
          const int c = n * 16 + (id[e] & 15);
          const bool vis = !nm || (KV ? j0 + c >= lm[e] && j0 + c < len : j0 + c < lm[e]);
          const float mx = KV ? s0[c] : rm[e], inv = KV ? s1[c] : ri_[e], g = KV ? s2[c] : rg[e];
          const float a = vis ? exp2f((S.x[e] * 0.125f - mx) * 1.4426950408889634f) * inv : 0.f;
          const int at = (id[e] >> 4) * 16 + (id[e] & 15);
          if (KV) myP[at] = __float2half(a * AS);
          myW[at] = __float2half(vis ? a * (C.x[e] - g) * 0.125f * sc : 0.f);
        }
        __syncwarp();
        FA pf, wf; wmma::load_matrix_sync(wf, myW, 16); if (KV) wmma::load_matrix_sync(pf, myP, 16);
        __syncwarp();
        for (int d = 0; d < 4; d++) {
          FBr t; wmma::load_matrix_sync(t, Xs + n * 16 * D + d * 16, D); wmma::mma_sync(O[d], wf, t, O[d]);
          if (KV) { wmma::load_matrix_sync(t, Ys + n * 16 * D + d * 16, D); wmma::mma_sync(OV[d], pf, t, OV[d]); }
        }
      }
    }
  }
  const float isc = 1.f / sc;
  for (int e = 0; e < 8; e++) for (int d = 0; d < 4; d++) {
    const long at = base + (long)(r0 + (id[e] >> 4)) * D + d * 16 + (id[e] & 15);
    dX[at] = O[d].x[e] * isc;
    const int ri = r0 + (id[e] >> 4);
    if (KV && ri < L) dV[(((long)b * L + ri) * H + h) * D + d * 16 + (id[e] & 15)] = __float2half(OV[d].x[e] * (1.f / AS));
  }
}


// ---- v5 backward: raw mma.sync m8n8k4 (layouts in attn_kv2.cu). Quad pair = 8 own rows. KV=false: own = queries (dQ);
// KV=true: own = keys (dK, dV). Other-axis tiles of 64 rows in shared memory, row-major and transposed. ----
constexpr int KT5 = 64, KP5 = 72, TS5 = KT5 * KP5;
__device__ __forceinline__ void mma5(float* d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pk5(float a, float b) { half2 h = __floats2half2_rn(a, b); return *(unsigned*)&h; }
// p[8] in accumulator layout -> A fragments (2 k-steps of 4) for the 8x8 block, via one exchange with lane^2
__device__ __forceinline__ void to_a(const float* p, int t, unsigned (&A)[2][2]) {
  const bool lo = t < 2;
  const unsigned k0 = lo ? pk5(p[0], p[1]) : pk5(p[2], p[3]), k1 = lo ? pk5(p[4], p[5]) : pk5(p[6], p[7]);
  const unsigned s0 = lo ? pk5(p[2], p[3]) : pk5(p[0], p[1]), s1 = lo ? pk5(p[6], p[7]) : pk5(p[4], p[5]);
  const unsigned r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
  A[0][0] = lo ? k0 : r0; A[0][1] = lo ? r0 : k0; A[1][0] = lo ? k1 : r1; A[1][1] = lo ? r1 : k1;
}
template <bool KV, int WARPS> __global__ void __launch_bounds__(WARPS * 32) bwd5_k(const half* __restrict__ X, const half* __restrict__ Y,
    const half* __restrict__ Xo, const half* __restrict__ Yo, const float2* __restrict__ stat, const float* __restrict__ go,
    float* __restrict__ dX, half* __restrict__ dV, const int* lens, int H, int L, int Lp, int P, const float* scp) {
  constexpr int NT = WARPS * 32, RB = WARPS * 32; constexpr float C2 = 0.125f * 1.4426950408889634f, LG = 1.4426950408889634f;
  extern __shared__ __align__(16) unsigned char sm5[];
  half *Xs = (half*)sm5, *Ys = Xs + TS5, *Xt = Ys + TS5, *Yt = Xt + TS5;            // Yt only for KV
  half *OX = Xt + (KV ? 2 : 1) * TS5, *OY = OX + RB * KP5;                          // own rows (KV only)
  float *s0 = (float*)(KV ? OY + RB * KP5 : Xt + TS5), *s1 = s0 + KT5, *s2 = s1 + KT5;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, t = lane & 3, hi = lane >> 4, qp = (lane & 15) >> 2;
  const int col = t + 4 * hi, R = (t & 1) + 4 * hi, C0 = 2 * (t >> 1), h = blockIdx.y, b = blockIdx.z, row0 = blockIdx.x * RB;
  const int len = lens ? min(lens[b], L) : L, lr = (w * 4 + qp) * 8, rq = row0 + lr;
  const long hb = ((long)b * H + h) * Lp, base = hb * D;
  const float sc = *scp, isc = 1.f / sc;
  float AC[8][8], AV[KV ? 8 : 1][8];
  for (int a = 0; a < 8; a++) for (int c = 0; c < 8; c++) { AC[a][c] = 0.f; if (KV) AV[a][c] = 0.f; }
  unsigned Xa[KV ? 1 : 16][2], Ya[KV ? 1 : 16][2];
  float rm[2], ri[2], rg[2]; int lm[2];
  for (int r = 0; r < 2; r++) { const int i = rq + R + 2 * r;
    if (KV) lm[r] = i < len ? i / P * P : (1 << 30);
    else { lm[r] = i < len ? min((i / P + 1) * P, len) : 0; const float2 st = stat[hb + i]; rm[r] = st.x * LG; ri[r] = st.y; rg[r] = go[hb + i]; } }
  const int rmax = min(row0 + RB, len) - 1;
  if (rmax >= row0) {
    if (!KV) {
      const uint4 *px = (const uint4*)(X + base + (long)(rq + col) * D), *py = (const uint4*)(Y + base + (long)(rq + col) * D);
      for (int c = 0; c < 8; c++) { uint4 u = px[c], v = py[c];
        Xa[2 * c][0] = u.x; Xa[2 * c][1] = u.y; Xa[2 * c + 1][0] = u.z; Xa[2 * c + 1][1] = u.w;
        Ya[2 * c][0] = v.x; Ya[2 * c][1] = v.y; Ya[2 * c + 1][0] = v.z; Ya[2 * c + 1][1] = v.w; }
    } else {
      for (int x = tid; x < RB * 8; x += NT) { const int r = x >> 3, c = x & 7;
        *(uint4*)(OX + r * KP5 + c * 8) = ((const uint4*)(X + base + (long)(row0 + r) * D))[c];
        *(uint4*)(OY + r * KP5 + c * 8) = ((const uint4*)(Y + base + (long)(row0 + r) * D))[c]; }
    }
    const int lo = KV ? row0 / P * P / KT5 * KT5 : 0, hi_ = KV ? len : min((rmax / P + 1) * P, len);
    const int edge = KV ? rmax / P * P : (row0 + RB <= len ? min((row0 / P + 1) * P, len) : 0);
    for (int j0 = lo; j0 < hi_; j0 += KT5) {
      __syncthreads();
      for (int x = tid; x < KT5 * 8; x += NT) {
        const int r = x >> 3, c = x & 7;
        const uint4 xx = ((const uint4*)(Xo + base + (long)(j0 + r) * D))[c], yy = ((const uint4*)(Yo + base + (long)(j0 + r) * D))[c];
        *(uint4*)(Xs + r * KP5 + c * 8) = xx; *(uint4*)(Ys + r * KP5 + c * 8) = yy;
        const half *hx = (const half*)&xx, *hy = (const half*)&yy;
        for (int e = 0; e < 8; e++) { Xt[(c * 8 + e) * KP5 + r] = hx[e]; if (KV) Yt[(c * 8 + e) * KP5 + r] = hy[e]; }
      }
      if (KV && tid < KT5) { const float2 st = stat[hb + j0 + tid]; s0[tid] = st.x * LG; s1[tid] = st.y; s2[tid] = go[hb + j0 + tid]; }
      __syncthreads();
      const bool nm = KV ? (j0 < edge || j0 + KT5 > len || row0 + RB > len) : j0 + KT5 > edge;
      const int cend = KV ? KT5 : min(KT5, hi_ - j0);
      for (int c8 = 0; c8 < cend; c8 += 8) {
        float S[8], C[8];
        for (int c = 0; c < 8; c++) S[c] = C[c] = 0.f;
        const uint4 *kx = (const uint4*)(Xs + (c8 + col) * KP5), *ky = (const uint4*)(Ys + (c8 + col) * KP5);
        for (int c = 0; c < 8; c++) {
          const uint4 u = kx[c], v = ky[c];
          if (KV) {
            const uint4 a = *(const uint4*)(OX + (lr + col) * KP5 + c * 8), g = *(const uint4*)(OY + (lr + col) * KP5 + c * 8);
            mma5(S, a.x, a.y, u.x, u.y); mma5(S, a.z, a.w, u.z, u.w); mma5(C, g.x, g.y, v.x, v.y); mma5(C, g.z, g.w, v.z, v.w);
          } else {
            mma5(S, Xa[2 * c][0], Xa[2 * c][1], u.x, u.y); mma5(S, Xa[2 * c + 1][0], Xa[2 * c + 1][1], u.z, u.w);
            mma5(C, Ya[2 * c][0], Ya[2 * c][1], v.x, v.y); mma5(C, Ya[2 * c + 1][0], Ya[2 * c + 1][1], v.z, v.w);
          }
        }
        float pa[8], pw[8];
        for (int i = 0; i < 8; i++) {
          const int r = (i >> 1) & 1, cc = c8 + C0 + (i & 1) + 4 * (i >> 2), j = j0 + cc;
          const bool vis = !nm || (KV ? j >= lm[r] && j < len : j < lm[r]);
          const float m = KV ? s0[cc] : rm[r], inv = KV ? s1[cc] : ri[r], g = KV ? s2[cc] : rg[r];
          const float a = vis ? exp2f(S[i] * C2 - m) * inv : 0.f;
          pa[i] = a * AS; pw[i] = vis ? a * (C[i] - g) * 0.125f * sc : 0.f;
        }
        unsigned Aw[2][2], Aa[2][2]; to_a(pw, t, Aw); if (KV) to_a(pa, t, Aa);
        for (int ks4 = 0; ks4 < 2; ks4++) {
          const int kb = c8 + ks4 * 4;
          for (int a = 0; a < 8; a++) {
            const uint2 u = *(const uint2*)(Xt + (a * 8 + col) * KP5 + kb); mma5(AC[a], Aw[ks4][0], Aw[ks4][1], u.x, u.y);
            if (KV) { const uint2 v = *(const uint2*)(Yt + (a * 8 + col) * KP5 + kb); mma5(AV[a], Aa[ks4][0], Aa[ks4][1], v.x, v.y); }
          }
        }
      }
    }
  }
  for (int r = 0; r < 2; r++) {
    const int i = rq + R + 2 * r; float* px = dX + base + (long)i * D;
    for (int a = 0; a < 8; a++) {
      *(float2*)(px + a * 8 + C0) = make_float2(AC[a][2 * r] * isc, AC[a][2 * r + 1] * isc);
      *(float2*)(px + a * 8 + C0 + 4) = make_float2(AC[a][4 + 2 * r] * isc, AC[a][5 + 2 * r] * isc);
    }
    if (KV && i < L) { half* pv = dV + (((long)b * L + i) * H + h) * D;
      for (int a = 0; a < 8; a++) {
        *(unsigned*)(pv + a * 8 + C0) = pk5(AV[a][2 * r] * (1.f / AS), AV[a][2 * r + 1] * (1.f / AS));
        *(unsigned*)(pv + a * 8 + C0 + 4) = pk5(AV[a][4 + 2 * r] * (1.f / AS), AV[a][5 + 2 * r] * (1.f / AS));
      } }
  }
}
template <bool KV, int W> static void launch5(int B, int H, int Lp, cudaStream_t st, const half* X, const half* Y, const half* Xo, const half* Yo,
    const float2* sp, const float* gq, float* dX, half* dV, const int* lp, int L, int P, const float* scp) {
  const int smem = ((KV ? 4 : 3) * TS5 + (KV ? 2 * W * 32 * KP5 : 0)) * 2 + 3 * KT5 * 4;
  static bool once = [&] { cudaFuncSetAttribute(bwd5_k<KV, W>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); return true; }(); (void)once;
  bwd5_k<KV, W><<<dim3(Lp / (W * 32), H, B), W * 32, smem, st>>>(X, Y, Xo, Yo, sp, gq, dX, dV, lp, H, L, Lp, P, scp);
}
static int k1b_impl() { static int v = [] { const char* e = getenv("VOLTA_K1B_IMPL"); return e ? atoi(e) : 4; }(); return v; }   // 0: WMMA; 2/4: mma.sync warps

struct Str { long b, l, h; };
constexpr int NW = 8, TPW = 16;                        // warps per block; tokens per warp in the post-pass
// v,g -> padded [B,H,Lp,64]; go = g.o; mv,mg = per-token max |.| (scale inputs)
__global__ void pre_k(const half* __restrict__ v, Str sv, const half* __restrict__ g, Str sg, const half* __restrict__ o, Str so,
    half* __restrict__ vp, half* __restrict__ gp, float* __restrict__ go, float* __restrict__ mm, int B, int H, int L, int Lp) {
  const int lane = threadIdx.x & 31, tok = blockIdx.x * NW + (threadIdx.x >> 5);
  const int b = tok / (H * Lp), rem = tok - b * H * Lp, h = rem / Lp, l = rem - h * Lp;
  if (b >= B) return;
  half2 a = __float2half2_rn(0.f), c = a; float d = 0.f, m1 = 0.f, m2 = 0.f;
  if (l < L) {
    a = ((const half2*)(v + b * sv.b + l * sv.l + h * sv.h))[lane]; c = ((const half2*)(g + b * sg.b + l * sg.l + h * sg.h))[lane];
    const half2 q = ((const half2*)(o + b * so.b + l * so.l + h * so.h))[lane];
    d = __low2float(c) * __low2float(q) + __high2float(c) * __high2float(q);
    m1 = fmaxf(fabsf(__low2float(a)), fabsf(__high2float(a))); m2 = fmaxf(fabsf(__low2float(c)), fabsf(__high2float(c)));
    for (int k = 16; k; k >>= 1) { d += __shfl_xor_sync(~0u, d, k); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, k)); m2 = fmaxf(m2, __shfl_xor_sync(~0u, m2, k)); }
  }
  ((half2*)(vp + (long)tok * D))[lane] = a; ((half2*)(gp + (long)tok * D))[lane] = c;
  if (!lane) { go[tok] = d; mm[2 * tok] = m1; mm[2 * tok + 1] = m2; }
}
// gradient of rms_norm(x)*s; per-block partial sums of the scale gradient, summed by the caller (deterministic)
__global__ void post_k(const float* __restrict__ dX, const half* __restrict__ x, Str sx, const float* s, half* __restrict__ out, float* __restrict__ part,
    int B, int H, int L, int Lp) {
  __shared__ float acc[NW][D];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5; float p0 = 0.f, p1 = 0.f;
  for (int t = 0; t < TPW; t++) {
    const int tok = (blockIdx.x * NW + w) * TPW + t, b = tok / (H * Lp), rem = tok - b * H * Lp, h = rem / Lp, l = rem - h * Lp;
    if (b >= B || l >= L) continue;
    const half2 xv = ((const half2*)(x + b * sx.b + l * sx.l + h * sx.h))[lane]; const float2 gv = ((const float2*)(dX + (long)tok * D))[lane];
    float x0 = __low2float(xv), x1 = __high2float(xv), ss = x0 * x0 + x1 * x1;
    for (int k = 16; k; k >>= 1) ss += __shfl_xor_sync(~0u, ss, k);
    const float r = 1.f / sqrtf(ss * (1.f / D) + 1.1920928955078125e-7f);
    float g0 = gv.x, g1 = gv.y; x0 *= r; x1 *= r;
    if (part) { p0 += g0 * x0; p1 += g1 * x1; }
    if (s) { g0 *= s[lane * 2]; g1 *= s[lane * 2 + 1]; }
    float dt = g0 * x0 + g1 * x1;
    for (int k = 16; k; k >>= 1) dt += __shfl_xor_sync(~0u, dt, k);
    dt *= 1.f / D;
    ((half2*)(out + (((long)b * L + l) * H + h) * D))[lane] = __floats2half2_rn(r * (g0 - x0 * dt), r * (g1 - x1 * dt));
  }
  if (part) {
    acc[w][lane * 2] = p0; acc[w][lane * 2 + 1] = p1; __syncthreads();
    if (threadIdx.x < D) { float a = 0.f; for (int i = 0; i < NW; i++) a += acc[i][threadIdx.x]; part[(long)blockIdx.x * D + threadIdx.x] = a; }
  }
}
static Str strd(const at::Tensor& t) { return {t.stride(0), t.stride(1), t.stride(2)}; }
static at::Tensor al(const at::Tensor& t) {
  bool ok = t.stride(3) == 1 && (uintptr_t)t.data_ptr() % 16 == 0 && t.stride(0) % 8 == 0 && t.stride(1) % 8 == 0 && t.stride(2) % 8 == 0;
  return ok ? t : t.contiguous();
}
// returns {dq, dk, dv, dsq, dsk}; dsq/dsk undefined when the scale is absent
std::vector<at::Tensor> attn_bwd(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor g, at::Tensor o, at::Tensor qn, at::Tensor kn, at::Tensor stat,
    long P, c10::optional<at::Tensor> lens, c10::optional<at::Tensor> sq, c10::optional<at::Tensor> sk) {
  const int B = qn.size(0), H = qn.size(1), Lp = qn.size(2), L = q.size(1);
  for (auto& t : {q, k, v, g, o}) TORCH_CHECK(t.is_cuda() && t.dtype() == at::kHalf && t.dim() == 4 && t.sizes() == q.sizes());
  for (auto& t : {qn, kn}) TORCH_CHECK(t.is_cuda() && t.dtype() == at::kHalf && t.is_contiguous() && t.sizes() == qn.sizes());
  TORCH_CHECK(q.size(0) == B && q.size(2) == H && qn.size(3) == D && Lp % M == 0 && L <= Lp && stat.is_contiguous() && stat.dtype() == at::kFloat && stat.numel() == 2L * B * H * Lp);
  q = al(q); k = al(k); v = al(v); g = al(g); o = al(o);
  at::Tensor ln, s1, s2; if (lens) { TORCH_CHECK(lens->numel() == B); ln = lens->to(q.device(), at::kInt).contiguous(); }
  if (sq) s1 = sq->to(q.device(), at::kFloat).contiguous(); if (sk) s2 = sk->to(q.device(), at::kFloat).contiguous();
  auto of = q.options().dtype(at::kFloat); auto st = c10::cuda::getCurrentCUDAStream().stream();
  const long ntok = (long)B * H * Lp;
  at::Tensor vp = at::empty_like(qn), gp = at::empty_like(qn), go = at::empty({ntok}, of), mm = at::empty({ntok, 2}, of);
  auto p = [](const at::Tensor& t) { return (half*)t.data_ptr(); };
  pre_k<<<(int)((ntok + NW - 1) / NW), NW * 32, 0, st>>>(p(v), strd(v), p(g), strd(g), p(o), strd(o), p(vp), p(gp), go.data_ptr<float>(), mm.data_ptr<float>(), B, H, L, Lp);
  at::Tensor sc = at::nan_to_num(256.f / at::amax(mm, 0).prod(), 1.0, 1.0, 1.0).clamp(1e-12, 1e12);   // stays on the device: no sync
  const int nb = B * H * (Lp / M), Pi = (int)std::min<long>(P, L), np = (int)((ntok + NW * TPW - 1) / (NW * TPW)); const int* lp = ln.defined() ? ln.data_ptr<int>() : nullptr;
  const float2* sp = (const float2*)stat.data_ptr(); const float *gq = go.data_ptr<float>(), *scp = sc.data_ptr<float>();
  at::Tensor dX = at::empty(qn.sizes(), of), dv = at::empty({B, L, H, D}, q.options()), r[2], ds[2];
  for (int i = 0; i < 2; i++) {
    const int ki = k1b_impl(); TORCH_CHECK(ki == 0 || ki == 2 || ki == 4, "VOLTA_K1B_IMPL must be 0, 2 or 4"); TORCH_CHECK(ki == 0 || Lp % (ki * 32) == 0);
    if (ki == 0) {
      if (!i) bwd_k<false><<<nb, THR, 0, st>>>(p(qn), p(gp), p(kn), p(vp), sp, gq, dX.data_ptr<float>(), nullptr, lp, H, L, Lp, Pi, scp);
      else bwd_k<true><<<nb, THR, 0, st>>>(p(kn), p(vp), p(qn), p(gp), sp, gq, dX.data_ptr<float>(), p(dv), lp, H, L, Lp, Pi, scp);
    } else if (ki == 2) {
      if (!i) launch5<false, 2>(B, H, Lp, st, p(qn), p(gp), p(kn), p(vp), sp, gq, dX.data_ptr<float>(), nullptr, lp, L, Pi, scp);
      else launch5<true, 2>(B, H, Lp, st, p(kn), p(vp), p(qn), p(gp), sp, gq, dX.data_ptr<float>(), p(dv), lp, L, Pi, scp);
    } else {
      if (!i) launch5<false, 4>(B, H, Lp, st, p(qn), p(gp), p(kn), p(vp), sp, gq, dX.data_ptr<float>(), nullptr, lp, L, Pi, scp);
      else launch5<true, 4>(B, H, Lp, st, p(kn), p(vp), p(qn), p(gp), sp, gq, dX.data_ptr<float>(), p(dv), lp, L, Pi, scp);
    }
    const at::Tensor &x = i ? k : q, &s = i ? s2 : s1; at::Tensor part;
    r[i] = at::empty({B, L, H, D}, q.options());
    if (s.defined()) part = at::empty({np, D}, of);
    post_k<<<np, NW * 32, 0, st>>>(dX.data_ptr<float>(), p(x), strd(x), s.defined() ? s.data_ptr<float>() : nullptr, p(r[i]), part.defined() ? part.data_ptr<float>() : nullptr, B, H, L, Lp);
    if (part.defined()) ds[i] = part.sum(0);
  }
  cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
  return {r[0], r[1], dv, ds[0], ds[1]};
}
