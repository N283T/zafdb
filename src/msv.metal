// HMMER3 8-bit MSV filter, one SIMD-group (32 threads) per target.
//
// Targets are chunk-local indices listed in `sel` (the selected databases'
// sequences); `starts` holds the residue offsets of all ids in the chunk.
//
// Defined by the host when compiling: CELLS (DP cells per thread),
// TG_COSTS (1 to copy the cost table to threadgroup memory) and optionally
// DPT (the integer type of DP values, default uint).
//
// Thread `lane` holds model positions lane*CELLS .. lane*CELLS+CELLS-1. The
// arithmetic is HMMER's saturating unsigned-byte arithmetic carried in wider
// integers with explicit clamping, so results equal the CPU kernel's exactly.
#include <metal_stdlib>
using namespace metal;

struct Params { uint first; uint n; uint stride; uint bias; uint tbm; uint tec; uint base; uint overflow; };

#define N_CODES 29
#define STRIDE (CELLS * 32)
#ifndef DPT
#define DPT uint
#endif
typedef DPT dp_t;

kernel void msv(device const uchar* res [[buffer(0)]],
                device const uint* starts [[buffer(1)]],
                device const uchar* costs_dev [[buffer(2)]],
                device const uchar* tjb_table [[buffer(3)]],
                device ushort* out [[buffer(4)]],
                device atomic_uint* counter [[buffer(5)]],
                constant Params& p [[buffer(6)]],
                device const uint* sel [[buffer(7)]],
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
  const dp_t tec = dp_t(p.tec);
  const dp_t base = dp_t(p.base);
  const dp_t ovl = dp_t(p.overflow);
  for (;;) {
    uint s = 0;
    if (lane == 0) s = p.first + atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    s = simd_broadcast(s, 0);
    if (s >= p.n) return;
    const uint li = sel[s];
    const uint a = starts[li];
    const uint b = starts[li + 1];
    const dp_t tjbm = dp_t((uint(tjb_table[b - a]) + p.tbm) & 255u);
    dp_t dp[CELLS];
    for (uint j = 0; j < CELLS; j++) dp[j] = 0;
    dp_t xj = 0;
    dp_t xb = base > tjbm ? dp_t(base - tjbm) : dp_t(0);
    bool ovf = false;
    for (uint i = a; i < b; i++) {
      const uint x = min(uint(res[i]), 28u);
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
      if (xe >= ovl) { ovf = true; break; }
      xj = max(xj, xe > tec ? dp_t(xe - tec) : dp_t(0));
      const dp_t m = max(base, xj);
      xb = m > tjbm ? dp_t(m - tjbm) : dp_t(0);
    }
    if (lane == 0) out[li] = ovf ? ushort(0xFFFF) : ushort(xj);
  }
}
