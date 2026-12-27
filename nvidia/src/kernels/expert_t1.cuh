// One warp owns an output row. Eight adjacent lanes decode consecutive
// 32-weight groups of a block. quant_act supplies unpermuted bytes here.
template <bool IQ2>
__device__ __forceinline__ int routed_group(const uint8_t *p, int ib, const int *x) {
  unsigned q, h;
  if constexpr (IQ2) {
    uint2 pair = __ldg((const uint2 *)p + ib);
    q = pair.x;
    h = pair.y;
  } else {
    q = __ldg((const unsigned *)p + ib);
    h = __ldg((const unsigned short *)(p + 32) + ib);
  }
  int4 a = __ldg((const int4 *)x), b = __ldg((const int4 *)x + 1);
  int dot = 0, sum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    unsigned gi = (q >> (8 * j)) & 255;
    int lo = comp4(j < 2 ? a : b, 2 * (j & 1));
    int hi = comp4(j < 2 ? a : b, 2 * (j & 1) + 1);
    if constexpr (IQ2) {
      unsigned si = (h >> (7 * j)) & 127;
      uint2 grid = ((const uint2 *)iq_tab)[gi];
      uint2 mask = ((const uint2 *)(iq_tab + 512))[si];
      dot = __dp4a(int((grid.x ^ mask.x) + (mask.x & 0x01010101u)), lo, dot);
      dot = __dp4a(int((grid.y ^ mask.y) + (mask.y & 0x01010101u)), hi, dot);
    } else {
      unsigned grid = __ldg(iq1s_grid4 + (gi | (((h >> (3 * j)) & 7) << 8)));
      dot = __dp4a(int(grid & 0x0f0f0f0f), lo, dot);
      dot = __dp4a(int((grid >> 4) & 0x0f0f0f0f), hi, dot);
      sum = __dp4a(0x01010101, lo, sum);
      sum = __dp4a(0x01010101, hi, sum);
    }
  }
  if constexpr (IQ2) return dot * int(2 * (h >> 28) + 1);
  // Grid stores g+1. Remove the bias and apply the signed 1/8 shift
  // before the per-group scale. quant_act's 64-wide sums span two scales.
  return (8 * dot - ((h & 0x8000) ? 9 : 7) * sum) * int(2 * ((h >> 12) & 7) + 1);
}

template <bool IQ2>
__device__ __forceinline__ float routed_row(const uint8_t *m, int rows, int row, int nb,
                                            const int8_t *xq, const float *xd) {
  constexpr int bytes = IQ2 ? 64 : 48;
  const __half *d = (const __half *)(m + (size_t)rows * nb * bytes);
  int lane = threadIdx.x & 31, ib = lane & 7;
  float acc = 0.f;
  for (int base = 0; base < nb; base += 4) {
    int block = base + lane / 8;
    int dot = 0;
    float scale = 0.f;
    if (block < nb) {
      int idx = row * nb + block;
      dot = routed_group<IQ2>(m + (size_t)idx * bytes, ib, (const int *)xq + block * 64 + ib * 8);
      scale = 0.125f * __half2float(__ldg(d + idx)) * xd[block];
    }
#pragma unroll
    for (int i = 4; i; i >>= 1) dot += __shfl_down_sync(0xffffffff, dot, i, 8);
    // Match KS=2 exactly: lanes 0 and 8 accumulate even and odd blocks
    // respectively, including the original multiply-add rounding.
    acc += scale * float(dot);
    int next = __shfl_down_sync(0xffffffff, dot, 16);
    float sd = __shfl_down_sync(0xffffffff, scale, 16);
    acc += sd * float(next);
  }
  return acc + __shfl_down_sync(0xffffffff, acc, 8);
}

extern "C" __global__ void __launch_bounds__(128, 8) moe_gu_iq1s_t1(
    const ExpSlot *tab, int layer, int E, const int *plan, const float *wts, int K,
    const uint8_t *store, const int8_t *xq, const float *xd, const short *xs,
    float *h, int inter, int dim, float lim) {
  if ((int)blockIdx.y >= plan[0]) return;
  int row = blockIdx.x * 4 + threadIdx.x / 32;
  const int *ent = plan + 1 + blockIdx.y * PLAN_W;
  const ExpSlot &s = tab[layer * E + ent[0]];
  float gate = routed_row<false>(store + s.gate, inter, row, dim / 256, xq, xd);
  float up = routed_row<false>(store + s.up, inter, row, dim / 256, xq, xd);
  if (!(threadIdx.x & 31)) {
    int jt = ent[2];
    float gv = fminf(gate, lim), uv = fminf(fmaxf(up, -lim), lim);
    h[jt * inter + row] = bf16r(gv / (1.f + expf(-gv)) * uv * wts[jt]);
  }
}

template <bool IQ2>
__device__ __forceinline__ void routed_down(const ExpSlot *tab, int layer, int E, const int *plan,
    const uint8_t *store, const int8_t *hq, const float *hd, float *out, int inter, int dim) {
  int n = plan[0], row = blockIdx.x * 4 + threadIdx.x / 32;
  if (IQ2 && n) {
    tab_copy(iq_tab, iq2xxs_grid, 512);
    tab_copy(iq_tab + 512, ksigns_mask32, 256);
    __syncthreads();
  }
  float total = 0.f;
  for (int u = 0; u < n; ++u) {
    const int *ent = plan + 1 + u * PLAN_W;
    const uint8_t *m = store + tab[layer * E + ent[0]].down;
    int off = ent[2] * inter;
    total += routed_row<IQ2>(m, dim, row, inter / 256, hq + off, hd + off / 256);
  }
  if (!(threadIdx.x & 31)) out[row] = total;
}

extern "C" __global__ void __launch_bounds__(128, 8) moe_down_iq1s_t1(
    const ExpSlot *tab, int layer, int E, const int *plan, const uint8_t *store,
    const int8_t *hq, const float *hd, float *out, int inter, int dim) {
  routed_down<false>(tab, layer, E, plan, store, hq, hd, out, inter, dim);
}

extern "C" __global__ void __launch_bounds__(128, 8) moe_down_iq2xxs_t1(
    const ExpSlot *tab, int layer, int E, const int *plan, const uint8_t *store,
    const int8_t *hq, const float *hd, float *out, int inter, int dim) {
  routed_down<true>(tab, layer, E, plan, store, hq, hd, out, inter, dim);
}
