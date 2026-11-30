// Kernel 2: prefix-shared KV-cache attention, inference. One prefix K/V [Lpre,H,64] read by N candidates with their own suffix.
// q,ks,vs [N,Ls,H,64]. Suffix query i sees all prefix keys and suffix keys j with j/P <= i/P. Logits /8, FP32 softmax, lazy running max.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <mma.h>
#include <cuda_fp16.h>
using namespace nvcuda;
constexpr int N = 64, D = 64;
__device__ __forceinline__ float ex(float x) { return exp2f(x * 1.4426950408889634f); }
struct Str { long b, l, h; };
typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> FA;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> FBc;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> FBr;
typedef wmma::fragment<wmma::accumulator, 16, 16, 16, float> FC;

template <bool MAX> __device__ __forceinline__ void row_reduce(float* v, const int* id, float* buf, float* rowv, int lane) {
  for (int e = 0; e < 8; e++) buf[id[e]] = v[e];
  __syncwarp();
  if (lane < 16) { float a = buf[lane * 16]; for (int c = 1; c < 16; c++) { float x = buf[lane * 16 + c]; a = MAX ? fmaxf(a, x) : a + x; } rowv[lane] = a; }
  __syncwarp();
  for (int e = 0; e < 8; e++) v[e] = rowv[id[e] >> 4];
}

template <int M> __global__ void __launch_bounds__(M * 2) kv_k(const half* __restrict__ q, Str sq, const half* __restrict__ ks, Str sks, const half* __restrict__ vs, Str svs,
                     const half* __restrict__ kp, Str skp, const half* __restrict__ vp, Str svp, half* __restrict__ o, int H, int Lpre, int Ls, int P) {
  constexpr int WARPS = M / 16, THR = M * 2;
  __shared__ half KV[(M > N ? M : N) * D + N * D], Ps[WARPS * 256];
  half *Ks = KV, *Vs = KV + N * D;
  __shared__ float buf[WARPS * 256], rowv[WARPS * 16], idx[256];
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int nt = (Ls + M - 1) / M, b = blockIdx.x / (H * nt), rem = blockIdx.x - b * H * nt, h = rem / nt, row0 = (rem - h * nt) * M;
  const int rmax = min(row0 + M, Ls) - 1, r0 = row0 + 16 * w;
  // Q tile -> shared (zero rows past Ls), fragments from there; Ks is reused as the staging buffer
  const half* qg = q + b * sq.b + h * sq.h;
  for (int i = tid; i < M * D / 8; i += THR) { int row = i >> 3, c = i & 7;
    ((uint4*)KV)[i] = row0 + row < Ls ? ((const uint4*)(qg + (long)(row0 + row) * sq.l))[c] : make_uint4(0, 0, 0, 0); }
  for (int i = tid; i < 256; i += THR) idx[i] = (float)i;
  __syncthreads();
  FA Qf[4]; for (int d = 0; d < 4; d++) wmma::load_matrix_sync(Qf[d], KV + 16 * w * D + d * 16, D);
  FC idf; wmma::load_matrix_sync(idf, idx, 16, wmma::mem_row_major);
  int id[8]; for (int e = 0; e < 8; e++) id[e] = (int)idf.x[e];
  FC O[4]; for (int d = 0; d < 4; d++) wmma::fill_fragment(O[d], 0.f);
  float sum[8], mx[8]; int lim[8];
  for (int e = 0; e < 8; e++) { int ri = r0 + (id[e] >> 4); lim[e] = Lpre + (ri < Ls ? min((ri / P + 1) * P, Ls) : Ls); sum[e] = 0.f; mx[e] = -INFINITY; }
  const int lmax = Lpre + min((rmax / P + 1) * P, Ls), lmin = Lpre + min((row0 / P + 1) * P, Ls);
  const half *ksg = ks + b * sks.b + h * sks.h, *vsg = vs + b * svs.b + h * svs.h, *kpg = kp + h * skp.h, *vpg = vp + h * svp.h;
  float* mybuf = buf + w * 256; float* myrow = rowv + w * 16; half* myP = Ps + w * 256;
  for (int j0 = 0; j0 < lmax; j0 += N) {
    __syncthreads();
    for (int i = tid; i < N * D / 8; i += THR) {
      int row = i >> 3, c = i & 7, j = j0 + row; uint4 kk = make_uint4(0, 0, 0, 0), vv = kk;
      if (j < Lpre) { kk = ((const uint4*)(kpg + (long)j * skp.l))[c]; vv = ((const uint4*)(vpg + (long)j * svp.l))[c]; }
      else if (j < lmax) { kk = ((const uint4*)(ksg + (long)(j - Lpre) * sks.l))[c]; vv = ((const uint4*)(vsg + (long)(j - Lpre) * svs.l))[c]; }
      ((uint4*)Ks)[i] = kk; ((uint4*)Vs)[i] = vv;
    }
    __syncthreads();
    const bool nm = j0 + N > lmin;
    for (int n = 0; n < 4; n++) {
      const int jb = j0 + n * 16;
      if (jb >= lmax) break;
      FC S; wmma::fill_fragment(S, 0.f);
      for (int d = 0; d < 4; d++) { FBc kb; wmma::load_matrix_sync(kb, Ks + n * 16 * D + d * 16, D); wmma::mma_sync(S, Qf[d], kb, S); }
      bool need = false; float m[8];
      for (int e = 0; e < 8; e++) { m[e] = !nm || jb + (id[e] & 15) < lim[e] ? S.x[e] * 0.125f : -INFINITY; need |= m[e] > mx[e] + 10.f; }
      if (__any_sync(0xffffffffu, need)) {
        row_reduce<true>(m, id, mybuf, myrow, lane);
        for (int e = 0; e < 8; e++) {
          float nw = fmaxf(mx[e], m[e]), f = mx[e] == nw ? 1.f : ex(mx[e] - nw);
          sum[e] *= f; for (int d = 0; d < 4; d++) O[d].x[e] *= f; mx[e] = nw;
        }
      }
      for (int e = 0; e < 8; e++) {
        half ph = __float2half(ex(S.x[e] * 0.125f - mx[e]));
        if (nm && jb + (id[e] & 15) >= lim[e]) ph = __float2half(0.f);
        sum[e] += __half2float(ph); myP[(id[e] >> 4) * 16 + (id[e] & 15)] = ph;
      }
      __syncwarp();
      FA pf; wmma::load_matrix_sync(pf, myP, 16);
      __syncwarp();
      for (int d = 0; d < 4; d++) { FBr vb; wmma::load_matrix_sync(vb, Vs + n * 16 * D + d * 16, D); wmma::mma_sync(O[d], pf, vb, O[d]); }
    }
  }
  row_reduce<false>(sum, id, mybuf, myrow, lane);
  half* op = o + ((long)b * Ls * H + h) * D;
  for (int e = 0; e < 8; e++) {
    int ri = r0 + (id[e] >> 4); if (ri >= Ls) continue;
    const float inv = 1.f / sum[e];
    for (int d = 0; d < 4; d++) op[(long)ri * H * D + d * 16 + (id[e] & 15)] = __float2half(O[d].x[e] * inv);
  }
}

static bool aligned(const at::Tensor& t) {
  if (t.stride(-1) != 1 || (uintptr_t)t.data_ptr() % 16) return false;
  for (int i = 0; i < t.dim() - 1; i++) if (t.stride(i) % 8 && t.size(i) > 1) return false;
  return true;
}
static at::Tensor prep(const at::Tensor& t) { return aligned(t) ? t : t.contiguous(); }
at::Tensor attn_kv(at::Tensor q, at::Tensor ks, at::Tensor vs, at::Tensor kp, at::Tensor vp, long P, long rows) {
  TORCH_CHECK(rows == 64 || rows == 128);
  TORCH_CHECK(q.dim() == 4 && q.size(3) == D && q.sizes() == ks.sizes() && q.sizes() == vs.sizes(), "q,ks,vs must be [N,Ls,H,64] and equal");
  TORCH_CHECK(kp.dim() == 3 && kp.sizes() == vp.sizes() && kp.size(1) == q.size(2) && kp.size(2) == D, "kp,vp must be [Lpre,H,64]");
  for (auto& t : {q, ks, vs, kp, vp}) TORCH_CHECK(t.is_cuda() && t.dtype() == at::kHalf, "inputs must be cuda FP16");
  const int Nc = q.size(0), Ls = q.size(1), H = q.size(2), Lpre = kp.size(0);
  TORCH_CHECK(Nc > 0 && Ls > 0 && H > 0 && P >= 1);
  q = prep(q); ks = prep(ks); vs = prep(vs); kp = prep(kp); vp = prep(vp);
  at::Tensor o = at::empty({Nc, Ls, H, D}, q.options());
  auto s4 = [](const at::Tensor& t) { return Str{t.stride(0), t.stride(1), t.stride(2)}; };
  auto s3 = [](const at::Tensor& t) { return Str{0, t.stride(0), t.stride(1)}; };
  auto p = [](const at::Tensor& t) { return (const half*)t.data_ptr(); };
  const long nb = (long)Nc * H * ((Ls + rows - 1) / rows); TORCH_CHECK(nb < (1L << 31));
  auto k = rows == 64 ? kv_k<64> : kv_k<128>;
  k<<<(int)nb, (int)rows * 2, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(p(q), s4(q), p(ks), s4(ks), p(vs), s4(vs), p(kp), s3(kp), p(vp), s3(vp),
      (half*)o.data_ptr(), H, Lpre, Ls, (int)std::min<long>(P, Ls));
  cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
  return o;
}
