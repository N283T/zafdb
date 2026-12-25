// HMMER3 8-bit MSV filter in CUDA, one warp (32 threads) per target.
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;

struct Params { uint first; uint n; uint stride; uint bias; uint tbm; uint tec; uint base; uint overflow; };

#define N_CODES 29
#define STRIDE (CELLS * 32)
#ifndef DPT
#define DPT ushort
#endif
typedef DPT dp_t;

__device__ __forceinline__ dp_t warp_max_dp(dp_t mx) {
  unsigned int v = (unsigned int)mx;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  unsigned int out;
  asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(out) : "r"(v));
  return (dp_t)out;
#else
  #pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    unsigned int o = __shfl_xor_sync(0xffffffffu, v, d);
    if (o > v) v = o;
  }
  return (dp_t)v;
#endif
}

extern "C" __global__ void msv(const uchar* __restrict__ res,
                               const uint* __restrict__ starts,
                               const uchar* __restrict__ costs_dev,
                               const uchar* __restrict__ tjb_table,
                               ushort* __restrict__ out,
                               uint* __restrict__ counter,
                               Params p,
                               const uint* __restrict__ sel)
{
  const uint tid = threadIdx.x;
  const uint lane = tid & 31u;
  const uint tg_size = blockDim.x;
#if TG_COSTS
  __shared__ uchar costs[N_CODES * STRIDE];
  for (uint i = tid; i < N_CODES * STRIDE; i += tg_size) costs[i] = costs_dev[i];
  __syncthreads();
#else
  const uchar* costs = costs_dev;
#endif
  const uint kbase = lane * CELLS;
  const dp_t bias = (dp_t)p.bias;
  const dp_t tec = (dp_t)p.tec;
  const dp_t base = (dp_t)p.base;
  const dp_t ovl = (dp_t)p.overflow;
  for (;;) {
    uint s = 0;
    if (lane == 0u) s = p.first + atomicAdd(counter, 1u);
    s = __shfl_sync(0xffffffffu, s, 0);
    if (s >= p.n) return;
    const uint li = sel[s];
    const uint a = starts[li];
    const uint b = starts[li + 1];
    const dp_t tjbm = (dp_t)(((uint)tjb_table[b - a] + p.tbm) & 255u);
    dp_t dp[CELLS];
    for (uint j = 0; j < CELLS; j++) dp[j] = 0;
    dp_t xj = 0;
    dp_t xb = base > tjbm ? (dp_t)(base - tjbm) : (dp_t)0;
    bool ovf = false;
    for (uint i = a; i < b; i++) {
      const uint x = min((uint)res[i], 28u);
      const uchar* c = costs + x * STRIDE + kbase;
      dp_t left = (dp_t)__shfl_up_sync(0xffffffffu, (unsigned int)dp[CELLS - 1], 1);
      if (lane == 0u) left = 0;
      dp_t mx = 0;
      #pragma unroll
      for (int j = CELLS - 1; j >= 1; j--) {
        dp_t v = min((dp_t)(max(dp[j - 1], xb) + bias), (dp_t)255);
        const dp_t cj = c[j];
        v = v > cj ? (dp_t)(v - cj) : (dp_t)0;
        dp[j] = v;
        mx = max(mx, v);
      }
      {
        dp_t v = min((dp_t)(max(left, xb) + bias), (dp_t)255);
        const dp_t c0 = c[0];
        v = v > c0 ? (dp_t)(v - c0) : (dp_t)0;
        dp[0] = v;
        mx = max(mx, v);
      }
      const dp_t xe = warp_max_dp(mx);
      if (xe >= ovl) { ovf = true; break; }
      xj = max(xj, xe > tec ? (dp_t)(xe - tec) : (dp_t)0);
      const dp_t m = max(base, xj);
      xb = m > tjbm ? (dp_t)(m - tjbm) : (dp_t)0;
    }
    if (lane == 0u) out[li] = ovf ? (ushort)0xFFFF : (ushort)xj;
  }
}
