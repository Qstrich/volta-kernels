// Probe the m8n8k4 f32 accumulator layout. Assumed A/B layout: lane L holds row/col (L%4)+4*(L>=16) of its quad pair qp = (L%16)/4.
// A row r = (r, 1, qp, 0), B col c = (8, c, 64, 0) -> D[r][c] = 8r + c + 64qp.
#include <cstdio>
#include <cuda_fp16.h>
__global__ void k(float* out) {
  int L = threadIdx.x, r = L % 4 + 4 * (L >= 16), qp = (L % 16) / 4;
  half2 a01 = __halves2half2(__int2half_rn(r), __int2half_rn(1)), a23 = __halves2half2(__int2half_rn(qp), __int2half_rn(0));
  half2 b01 = __halves2half2(__int2half_rn(8), __int2half_rn(r)), b23 = __halves2half2(__int2half_rn(64), __int2half_rn(0));
  unsigned A0 = *(unsigned*)&a01, A1 = *(unsigned*)&a23, B0 = *(unsigned*)&b01, B1 = *(unsigned*)&b23;
  float d[8] = {0};
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(A0), "r"(A1), "r"(B0), "r"(B1));
  for (int i = 0; i < 8; i++) out[L * 8 + i] = d[i];
}
int main() {
  float *d, h[256]; cudaMalloc(&d, 1024); k<<<1, 32>>>(d); cudaMemcpy(h, d, 1024, cudaMemcpyDeviceToHost);
  printf("err %s\n", cudaGetErrorString(cudaGetLastError()));
  for (int L = 0; L < 32; L++) { printf("lane %2d:", L); for (int i = 0; i < 8; i++) { int v = (int)h[L * 8 + i]; printf(" qp%d(r%d,c%d)", v / 64, v % 64 / 8, v % 8); } printf("\n"); }
}
