// One CTA per query. Stable block order preserves Top-K tie breaks.
extern "C" __global__ void pf_keep_ids(const uint8_t *mask, int stride, const int *ns, int *ids) {
  __shared__ int sh[33];
  int t = blockIdx.x, nb = (ns[t] + 7) / 8, base = 0;
  ids += t * 2048;
  mask += (size_t)t * stride;
  for (int start = 0; start < nb; start += 1024) {
    int i = start + threadIdx.x, count;
    int keep = i < nb && mask[i];
    int offset = base + tk_scan(keep, sh, &count);
    if (keep && offset < 2048) ids[offset] = i;
    base += count;
    __syncthreads();
  }
  for (int i = base + threadIdx.x; i < 2048; i += 1024) ids[i] = -1;
}

// Each warp gathers two 8-key blocks in shared memory, then scores all 16 positions
// against 32 heads. Preserve original indices for the existing radix selector.
template<bool Packed>
__device__ __forceinline__ void pf_packed_impl(const float *q, const __nv_bfloat16 *k, const float *w,
                                      uint2 *pairs, const int *ns, const int *ids) {
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  const int t = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row = (blockIdx.x * 4 + warp) * 16;
  const int visible = ns[t];
  q += t * 4096;
  w += t * 32;
  ids += t * 2048 + row / 8;
  pairs += t * 16384 + row;
  __shared__ __align__(32) __nv_bfloat16 keys[4][16 * 128];
  __shared__ __align__(32) __nv_bfloat16 qh[32 * 128];
  __shared__ __align__(32) float dots[4][16 * 32];
  for (int j = threadIdx.x; j < 4096; j += 128) qh[j] = __float2bfloat16(q[j]);
  if constexpr (Packed) {
    // One lane expands four channels from a 68-byte index row. Use the
    // index codec (per-32 exponent), never the attention E4M3 codec.
    #pragma unroll 2
    for (int r = 0; r < 16; r++) {
      const int s = ids[r / 8] * 8 + (r & 7);
      ((uint2*)keys[warp])[r * 32 + lane] = (s >= 0 && s < visible)
          ? cache_four<true>(k, s, lane * 4) : make_uint2(0, 0);
    }
  } else {
    for (int i = lane; i < 256; i += 32) {
      const int s = ids[i / 128] * 8 + ((i / 16) & 7);
      ((uint4*)keys[warp])[i] = (s >= 0 && s < visible)
          ? ((const uint4*)k)[(size_t)s * 16 + i % 16] : make_uint4(0,0,0,0);
    }
  }
  __syncthreads();
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
  for (int h = 0; h < 2; ++h) wmma::fill_fragment(acc[h], 0.f);
  #pragma unroll
  for (int j = 0; j < 128; j += 16) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
    wmma::load_matrix_sync(a, keys[warp] + j, 128);
    #pragma unroll
    for (int h = 0; h < 2; h++) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
      wmma::load_matrix_sync(b, qh + h * 16 * 128 + j, 128);
      wmma::mma_sync(acc[h], a, b, acc[h]);
    }
  }
  for (int h = 0; h < 2; h++) wmma::store_matrix_sync(dots[warp] + 16 * h, acc[h], 32, wmma::mem_row_major);
  __syncwarp();
  if (lane < 16) {
    float total = 0.f;
    for (int h = 0; h < 32; h++) total += fmaxf(0.f, dots[warp][lane * 32 + h]) * w[h];
    const int s = ids[lane / 8] * 8 + (lane & 7);
    pairs[lane] = s >= 0 && s < visible ? make_uint2(tk_key(total),s) : make_uint2(TK_KEY_NEGINF,0);
  }
#endif
}

extern "C" __global__ void pf_packed_tc(const float *q, const __nv_bfloat16 *k,
    const float *w, uint2 *pairs, const int *ns, const int *ids) {
  pf_packed_impl<false>(q, k, w, pairs, ns, ids);
}

extern "C" __global__ void pf_packed_tc_fp4(const float *q, const __nv_bfloat16 *k,
    const float *w, uint2 *pairs, const int *ns, const int *ids) {
  pf_packed_impl<true>(q, k, w, pairs, ns, ids);
}

// Same topk_level final pass as PR #40. Fix the pair input, position output
// and single-chunk dimensions at compile time to avoid generic selector spills.
extern "C" __global__ void __launch_bounds__(TK_THREADS, 1)
pf_topk(const uint2 *pairs, int *pos) {
  __shared__ __align__(16) int hist[2048];
  __shared__ int sh[37];
  __shared__ uint32_t list[TK_LIST];
  const size_t row = blockIdx.y;
  topk_body<TK_PER, true>(nullptr, nullptr, pairs + row * TK_CHUNK, TK_CHUNK, TK_CHUNK,
                    TK_CHUNK, 512, 1, 512, 2, 1, nullptr, pos + row * 512,
                    nullptr, hist, list, sh);
}
