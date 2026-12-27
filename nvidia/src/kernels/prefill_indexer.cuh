// PR #40: grid (ceil(n/64), queries), 128 threads. The non-parallel
// decode tile is the same 16-key WMMA reduction, including the scalar
// tail. Offset each query independently and disable decode block maxima.
// Packed instantiation stages 16 x 128 BF16 values per warp via cache_four<true>.
extern "C" __global__ void prefill_indexer_score_bf16(const float *q, const __nv_bfloat16 *k,
    const float *w, float *score, const int *ns, int n) {
  const size_t t = blockIdx.y;
  score_tiles<false, false>(q + t * 4096, k, w + t * 32, score + t * n, ns + t, n, nullptr);
}
extern "C" __global__ void prefill_indexer_score_bf16_fp4(const float *q, const __nv_bfloat16 *k,
    const float *w, float *score, const int *ns, int n) {
  const size_t t = blockIdx.y;
  score_tiles<false, true>(q + t * 4096, k, w + t * 32, score + t * n, ns + t, n, nullptr);
}
