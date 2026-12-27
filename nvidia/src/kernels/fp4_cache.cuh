#pragma once
// Even channel in the low nibble, scales after all codes (Basalt
// 6349b27, cache_rows.cuh). Use DSX's own division and rounding, including
// signed zero and subnormal E4M3 scales. No intermediate BF16 cache.
extern "C" __global__ void pack_fp4_cache(const float *x, uint8_t *dst, int n, int width, int group) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return; // width is a multiple of 32
  float v = x[i], a = fabsf(v);
  for (int d = group / 2; d; d >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, d));
  float s = group == 16 ? e4m3_round(fmaxf(a, 6.f * 0.001953125f) / 6.f)
                        : pow2_ceil(fmaxf(a, 6.f * 1.1754944e-38f) / 6.f);
  float q = e2m1_round(fminf(fmaxf(v / s, -6.f), 6.f));
  float m = fabsf(q);
  unsigned code = (m <= 2.f ? unsigned(m * 2.f) : m == 3.f ? 5 : m == 4.f ? 6 : 7)
                  | ((__float_as_uint(q) >> 28) & 8);
  unsigned odd = __shfl_down_sync(0xffffffff, code, 1);
  int c = i % width;
  uint8_t *row = dst + (size_t)(i / width) * (width / 2 + width / group);
  if (!(c & 1)) row[c / 2] = code | (odd << 4);
  if (!(c % group)) {
    unsigned bits = __float_as_uint(s);
    row[width / 2 + c / group] = group == 32 ? bits >> 23 :
        (s < 0.015625f ? unsigned(s * 512.f) : (bits >> 20) - 120 * 8);
  }
}

// Magnitudes in units of 1/2, selected by the low three bits.
// Use float multiplication before BF16 conversion even for tiny index scales.
__device__ __forceinline__ float cache_value(unsigned code, float scale) {
  unsigned twice = (0xc8643210u >> ((code & 7) * 4)) & 15;
  float v = float(twice) * .5f;
  return __uint_as_float(__float_as_uint(v) | ((code & 8) << 28)) * scale;
}

template<bool Index>
__device__ __forceinline__ uint2 cache_four(const __nv_bfloat16 *base, int row, int c) {
  const uint8_t *p = (const uint8_t *)base + (size_t)row * (Index ? 68 : 288);
  unsigned sc = p[(Index ? 64 : 256) + c / (Index ? 32 : 16)];
  float scale = Index ? __uint_as_float(sc << 23) :
      (sc < 8 ? float(sc) / 512.f : __uint_as_float((sc + 120 * 8) << 20));
  unsigned bits = *(const uint16_t *)(p + c / 2);
  uint2 out;
  out.x = pack_bf16(cache_value(bits, scale), cache_value(bits >> 4, scale));
  out.y = pack_bf16(cache_value(bits >> 8, scale), cache_value(bits >> 12, scale));
  return out;
}

__device__ __forceinline__ uint4 cache_eight(const __nv_bfloat16 *base, int row, int c) {
  uint2 a = cache_four<false>(base, row, c), b = cache_four<false>(base, row, c + 4);
  return make_uint4(a.x, a.y, b.x, b.y);
}

// Standalone reader for parity/bandwidth tests only.
extern "C" __global__ void unpack_fp4_cache(const __nv_bfloat16 *src, uint2 *dst, int n, int width) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n / 4) return;
  int r = i * 4 / width, c = i * 4 % width;
  dst[i] = width == 128 ? cache_four<true>(src, r, c) : cache_four<false>(src, r, c);
}
