// HMMER3 8-bit MSV filter on the GPU.
//
// A SIMD-group of 32 threads is split into groups of W lanes (W = 4, 8, 16
// or 32); each group scores one target at a time, so short models still
// keep every lane busy. Lane g of a group holds model positions
// g*CELLS .. g*CELLS+CELLS-1; the diagonal predecessor of its first cell
// comes from lane g-1 through simd_shuffle_up, and the row maximum from a
// butterfly reduction within the group. All groups of a SIMD-group advance
// one row per iteration; a group that finishes its target writes the result
// and takes the next one, so control flow stays uniform for the shuffles.
//
// Targets are chunk-local indices listed in `sel`; `starts` holds the
// residue offsets of all ids in the chunk.
//
// The arithmetic is HMMER's saturating unsigned-byte arithmetic carried in
// 16-bit integers with explicit clamping, so results equal the CPU kernel's.
//
// Defined by the host: W, CELLS, TG_COSTS (1 to copy the cost table to
// threadgroup memory).
#include <metal_stdlib>
using namespace metal;

struct Params { uint first; uint n; uint stride; uint bias; uint tbm; uint tec; uint base; uint overflow; };

#define N_CODES 29
#define STRIDE (CELLS * W)
#define NONE 0xFFFFFFFFu
typedef ushort dp_t;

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
  const ushort g = lane % W;            // lane within the group
  const ushort leader = lane - g;       // first lane of the group
  const uint kbase = uint(g) * CELLS;
  const dp_t bias = dp_t(p.bias);
  const dp_t tec = dp_t(p.tec);
  const dp_t base = dp_t(p.base);
  const dp_t ovl = dp_t(p.overflow);

  // Per-group target state (identical across the group's lanes).
  uint li = NONE;       // chunk-local index of the current target
  uint i = 0, b = 0;    // next residue, end of target
  dp_t tjbm = 0, xj = 0, xb = 0;
  bool need = true;     // take a new target before the next row
  bool exhausted = false;
  dp_t dp[CELLS];

  for (;;) {
    // Refill: leaders of groups that need a target draw one; the index is
    // broadcast with a shuffle outside any divergent branch.
    uint drawn = NONE;
    if (need && !exhausted && g == 0) {
      const uint s = p.first + atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
      drawn = s < p.n ? sel[s] : NONE;
    }
    drawn = simd_shuffle(drawn, leader);
    if (need && !exhausted) {
      need = false;
      li = drawn;
      if (li == NONE) {
        exhausted = true;
      } else {
        i = starts[li];
        b = starts[li + 1];
        tjbm = dp_t((uint(tjb_table[b - i]) + p.tbm) & 255u);
        xj = 0;
        xb = base > tjbm ? dp_t(base - tjbm) : dp_t(0);
        for (uint j = 0; j < CELLS; j++) dp[j] = 0;
      }
    }
    if (simd_all(exhausted)) return;

    const bool active = !exhausted;
    const uint x = active ? min(uint(res[i]), 28u) : 0u;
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
      if (xe >= ovl) {
        if (g == 0) out[li] = ushort(0xFFFF);
        finished = true;
      } else {
        xj = max(xj, xe > tec ? dp_t(xe - tec) : dp_t(0));
        const dp_t m = max(base, xj);
        xb = m > tjbm ? dp_t(m - tjbm) : dp_t(0);
        i++;
        if (i == b) {
          if (g == 0) out[li] = ushort(xj);
          finished = true;
        }
      }
      need = finished;
    }
  }
}
