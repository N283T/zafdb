// HMMER3 8-bit SSV filter for RNA/DNA in CUDA, groups of W lanes per work item.
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;

struct SsvParams { uint first; uint n; uint stride; uint bias; uint xb; uint thresh; };
struct SsvWork { uint start; uint end; uint target_idx; uint rev; uint strand_base; };

#define N_CODES 18
#define STRIDE (CELLS * W)
#define NONE 0xFFFFFFFFu
#ifndef DPT
#define DPT ushort
#endif
typedef DPT dp_t;

__constant__ uchar RNA_COMP[18] = {
  3, 2, 1, 0, 4, 6, 5, 8, 7, 9, 10, 14, 13, 12, 11, 15, 16, 17
};

extern "C" __global__ void ssv(const uchar* __restrict__ res,
                               const SsvWork* __restrict__ work,
                               const uchar* __restrict__ costs_dev,
                               uint* __restrict__ first_hit,
                               uint* __restrict__ counter,
                               SsvParams p)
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
  const dp_t xb = (dp_t)p.xb;
  const dp_t thresh = (dp_t)p.thresh;

  uint i = 0, b = 0, target_idx = 0, pos = 0;
  bool rev = false;
  bool need = true;
  bool exhausted = false;
  dp_t dp[CELLS];
  for (uint j = 0; j < CELLS; j++) dp[j] = 0;

  for (;;) {
    uint drawn = NONE;
    if (need && !exhausted && g == 0u) {
      const uint s = p.first + atomicAdd(counter, 1u);
      drawn = s < p.n ? s : NONE;
    }
    drawn = __shfl_sync(0xffffffffu, drawn, leader);
    if (need && !exhausted) {
      need = false;
      if (drawn == NONE) {
        exhausted = true;
      } else {
        const SsvWork w = work[drawn];
        rev = w.rev != 0u;
        i = rev ? w.end : w.start;
        b = rev ? w.start : w.end;
        target_idx = w.target_idx;
        pos = w.strand_base;
        for (uint j = 0; j < CELLS; j++) dp[j] = 0;
        if (w.start >= w.end) need = true;
      }
    }
    if (__all_sync(0xffffffffu, exhausted)) return;

    const bool active = !exhausted && !need;
    uint x = 0;
    if (active) {
      const uint idx = rev ? (i - 1u) : i;
      const uint raw = min((uint)res[idx], 17u);
      x = rev ? (uint)RNA_COMP[raw] : raw;
    }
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
    mx = xe_u;
#else
    #pragma unroll
    for (int d = W / 2; d >= 1; d >>= 1) {
      unsigned int o = __shfl_xor_sync(0xffffffffu, mx, d);
      if (o > mx) mx = o;
    }
#endif
    if (active) {
      bool finished = false;
      if ((dp_t)mx >= thresh) {
        if (g == 0u) atomicMin(&first_hit[target_idx * 2u + (rev ? 1u : 0u)], pos);
        finished = true;
      } else {
        i = rev ? (i - 1u) : (i + 1u);
        pos++;
        if (i == b) finished = true;
      }
      need = finished;
    }
  }
}
