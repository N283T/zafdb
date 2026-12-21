// HMMER3 8-bit SSV filter for RNA/DNA, one SIMD-group (32 threads) per work item.
//
// Each SsvWork item is a segment [start, end) of a target sequence (possibly
// reverse-complemented when rev != 0). Uses constant xb and early-exits as soon
// as any row's E-state score reaches thresh, matching p7_SSVFilter_longtarget.
#include <metal_stdlib>
using namespace metal;

struct SsvParams { uint first; uint n; uint stride; uint bias; uint xb; uint thresh; };
struct SsvWork { uint start; uint end; uint target_idx; uint rev; uint strand_base; };

#define N_CODES 18
#define STRIDE (CELLS * 32)
#ifndef DPT
#define DPT ushort
#endif
typedef DPT dp_t;

constant uchar RNA_COMP[18] = {
  3, 2, 1, 0, 4, 6, 5, 8, 7, 9, 10, 14, 13, 12, 11, 15, 16, 17
};

kernel void ssv(device const uchar* res [[buffer(0)]],
                device const SsvWork* work [[buffer(1)]],
                device const uchar* costs_dev [[buffer(2)]],
                device atomic_uint* first_hit [[buffer(3)]],
                device atomic_uint* counter [[buffer(4)]],
                constant SsvParams& p [[buffer(5)]],
                ushort lane [[thread_index_in_simdgroup]],
                ushort tid [[thread_index_in_threadgroup]],
                ushort tg_size [[threads_per_threadgroup]])
{
#if TG_COSTS
  threadgroup uchar costs[N_CODES * STRIDE];
  for (uint i = tid; i < N_CODES * STRIDE; i += tg_size) costs[i] = costs_dev[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
#else
  device const uchar* costs = costs_dev;
#endif
  const uint kbase = uint(lane) * CELLS;
  const dp_t bias = dp_t(p.bias);
  const dp_t xb = dp_t(p.xb);
  const dp_t thresh = dp_t(p.thresh);
  for (;;) {
    uint s = 0;
    if (lane == 0) s = p.first + atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    s = simd_broadcast(s, 0);
    if (s >= p.n) return;
    const SsvWork w = work[s];
    const uint a = w.start;
    const uint b = w.end;
    const uint target_idx = w.target_idx;
    const bool rev = w.rev != 0u;
    if (a >= b) continue;
    dp_t dp[CELLS];
    for (uint j = 0; j < CELLS; j++) dp[j] = 0;
    uint i = rev ? b : a;
    uint pos = w.strand_base;
    for (;;) {
      uint idx;
      if (rev) {
        if (i == a) break;
        i--;
        idx = i;
      } else {
        if (i == b) break;
        idx = i;
        i++;
      }
      const uint raw = min(uint(res[idx]), 17u);
      const uint x = rev ? uint(RNA_COMP[raw]) : raw;
#if TG_COSTS
      threadgroup const uchar* c = costs + x * STRIDE + kbase;
#else
      device const uchar* c = costs + x * STRIDE + kbase;
#endif
      dp_t left = simd_shuffle_up(dp[CELLS - 1], ushort(1));
      if (lane == 0) left = 0;
      dp_t mx = 0;
      #pragma unroll
      for (int j = CELLS - 1; j >= 1; j--) {
        dp_t v = min(dp_t(max(dp[j - 1], xb) + bias), dp_t(255));
        const dp_t cj = c[j];
        v = v > cj ? dp_t(v - cj) : dp_t(0);
        dp[j] = v;
        mx = max(mx, v);
      }
      {
        dp_t v = min(dp_t(max(left, xb) + bias), dp_t(255));
        const dp_t c0 = c[0];
        v = v > c0 ? dp_t(v - c0) : dp_t(0);
        dp[0] = v;
        mx = max(mx, v);
      }
      const dp_t xe = simd_max(mx);
      if (xe >= thresh) {
        if (lane == 0) {
          atomic_fetch_min_explicit(&first_hit[target_idx * 2u + (rev ? 1u : 0u)], pos, memory_order_relaxed);
        }
        break;
      }
      pos++;
    }
  }
}
