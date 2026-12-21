// HMMER3 8-bit SSV filter for RNA/DNA, groups of W lanes per work item.
//
// Each SsvWork item is a segment [start, end) of a target sequence (possibly
// reverse-complemented when rev != 0). Uses constant xb and early-exits as soon
// as any row's E-state score reaches thresh, matching p7_SSVFilter_longtarget.
#include <metal_stdlib>
using namespace metal;

struct SsvParams { uint first; uint n; uint stride; uint bias; uint xb; uint thresh; };
struct SsvWork { uint start; uint end; uint target_idx; uint rev; uint strand_base; };

#define N_CODES 18
#define STRIDE (CELLS * W)
#define NONE 0xFFFFFFFFu
typedef ushort dp_t;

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
  const ushort g = lane % W;
  const ushort leader = lane - g;
  const uint kbase = uint(g) * CELLS;
  const dp_t bias = dp_t(p.bias);
  const dp_t xb = dp_t(p.xb);
  const dp_t thresh = dp_t(p.thresh);

  uint i = 0, b = 0, target_idx = 0, pos = 0;
  bool rev = false;
  bool need = true;
  bool exhausted = false;
  dp_t dp[CELLS];

  for (;;) {
    uint drawn = NONE;
    if (need && !exhausted && g == 0) {
      const uint s = p.first + atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
      drawn = s < p.n ? s : NONE;
    }
    drawn = simd_shuffle(drawn, leader);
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
        if (w.start >= w.end) {
          need = true;
          for (uint j = 0; j < CELLS; j++) dp[j] = 0;
        } else {
          for (uint j = 0; j < CELLS; j++) dp[j] = 0;
        }
      }
    }
    if (simd_all(exhausted)) return;

    const bool active = !exhausted && !need;
    uint x = 0;
    if (active) {
      const uint idx = rev ? (i - 1u) : i;
      const uint raw = min(uint(res[idx]), 17u);
      x = rev ? uint(RNA_COMP[raw]) : raw;
    }
#if TG_COSTS
    threadgroup const uchar* c = costs + x * STRIDE + kbase;
#else
    device const uchar* c = costs + x * STRIDE + kbase;
#endif
    dp_t left = simd_shuffle_up(dp[CELLS - 1], ushort(1));
    if (g == 0) left = 0;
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
#if W == 32
    const dp_t xe = simd_max(mx);
#else
    #pragma unroll
    for (ushort d = W / 2; d >= 1; d /= 2) mx = max(mx, simd_shuffle_xor(mx, d));
    const dp_t xe = mx;
#endif
    if (active) {
      bool finished = false;
      if (xe >= thresh) {
        if (g == 0) {
          atomic_fetch_min_explicit(&first_hit[target_idx * 2u + (rev ? 1u : 0u)], pos, memory_order_relaxed);
        }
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
