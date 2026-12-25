// HMMER3 8-bit MSV filter in CUDA, groups of W lanes per target.
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;

struct Params { uint first; uint n; uint stride; uint bias; uint tbm; uint tec; uint base; uint overflow; };

#define N_CODES 29
#define STRIDE (CELLS * W)
#define NONE 0xFFFFFFFFu
#ifndef DPT
#define DPT ushort
#endif
typedef DPT dp_t;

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
  const uint g = lane & (W - 1u);
  const int leader = (int)(lane - g);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint group_mask = ((1u << W) - 1u) << (uint)leader;
#endif
  const uint kbase = g * CELLS;
  const dp_t bias = (dp_t)p.bias;
  const dp_t tec = (dp_t)p.tec;
  const dp_t base = (dp_t)p.base;
  const dp_t ovl = (dp_t)p.overflow;

  uint li = NONE;
  uint i = 0, b = 0;
  dp_t tjbm = 0, xj = 0, xb = 0;
  bool need = true;
  bool exhausted = false;
  dp_t dp[CELLS];
  for (uint j = 0; j < CELLS; j++) dp[j] = 0;

  for (;;) {
    uint drawn = NONE;
    if (need && !exhausted && g == 0u) {
      const uint s = p.first + atomicAdd(counter, 1u);
      drawn = s < p.n ? sel[s] : NONE;
    }
    drawn = __shfl_sync(0xffffffffu, drawn, leader);
    if (need && !exhausted) {
      need = false;
      li = drawn;
      if (li == NONE) {
        exhausted = true;
      } else {
        i = starts[li];
        b = starts[li + 1];
        tjbm = (dp_t)(((uint)tjb_table[b - i] + p.tbm) & 255u);
        xj = 0;
        xb = base > tjbm ? (dp_t)(base - tjbm) : (dp_t)0;
        for (uint j = 0; j < CELLS; j++) dp[j] = 0;
      }
    }
    if (__all_sync(0xffffffffu, exhausted)) return;

    const bool active = !exhausted;
    const uint x = active ? min((uint)res[i], 28u) : 0u;
    const uchar* c = costs + x * STRIDE + kbase;
    dp_t left = (dp_t)__shfl_up_sync(0xffffffffu, (unsigned int)dp[CELLS - 1], 1);
    if (g == 0u) left = 0;
    unsigned int mx = 0;
    #pragma unroll
    for (int j = CELLS - 1; j >= 1; j--) {
      dp_t v = min((dp_t)(max(dp[j - 1], xb) + bias), (dp_t)255);
      const dp_t cj = c[j];
      v = v > cj ? (dp_t)(v - cj) : (dp_t)0;
      dp[j] = v;
      mx = max(mx, (unsigned int)v);
    }
    {
      dp_t v = min((dp_t)(max(left, xb) + bias), (dp_t)255);
      const dp_t c0 = c[0];
      v = v > c0 ? (dp_t)(v - c0) : (dp_t)0;
      dp[0] = v;
      mx = max(mx, (unsigned int)v);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned int xe_u;
    asm("redux.sync.max.u32 %0, %1, %2;" : "=r"(xe_u) : "r"(mx), "r"(group_mask));
    const dp_t xe = (dp_t)xe_u;
#else
    #pragma unroll
    for (int d = W / 2; d >= 1; d >>= 1) {
      unsigned int o = __shfl_xor_sync(0xffffffffu, mx, d);
      if (o > mx) mx = o;
    }
    const dp_t xe = (dp_t)mx;
#endif
    if (active) {
      bool finished = false;
      if (xe >= ovl) {
        if (g == 0u) out[li] = (ushort)0xFFFF;
        finished = true;
      } else {
        xj = max(xj, xe > tec ? (dp_t)(xe - tec) : (dp_t)0);
        const dp_t m = max(base, xj);
        xb = m > tjbm ? (dp_t)(m - tjbm) : (dp_t)0;
        i++;
        if (i == b) {
          if (g == 0u) out[li] = (ushort)xj;
          finished = true;
        }
      }
      need = finished;
    }
  }
}
