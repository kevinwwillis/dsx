// One CTA owns a publication. The caller orders reuse after the reverse join.
// Only the receiver polls (local VRAM). Never poll a host or a VMM address.
__device__ __forceinline__ void st_release_sys_u32(unsigned *p, unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_acquire_sys_u32(const unsigned *p) {
  unsigned v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

struct alignas(128) PeerHeader {
  unsigned epoch, aborted, sender_failed;
};
static_assert(sizeof(PeerHeader) == 128);

// Optional route prefix. The body is either the contiguous q/d/s region,
// a raw activation for T16, or an arbitrary aligned payload (result / TP).
extern "C" __global__ void nv_push(PeerHeader *dst, unsigned epoch, const PeerHeader *in,
                                   const uint4 *body, int vectors, const unsigned *sel,
                                   const unsigned *wts, int picks, int stride) {
  int i = threadIdx.x;
  unsigned *base = (unsigned *)(dst + 1);
  if (i < picks) {
    base[i] = sel[i];
    base[stride + i] = wts[i];
  }
  uint4 *out = (uint4 *)(base + 2 * stride);
  for (int j = i; j < vectors; j += blockDim.x) out[j] = body[j];
  if (!i) dst->sender_failed = in && in->aborted;
  __syncthreads();
  if (!i) st_release_sys_u32(&dst->epoch, epoch);
}

// Latch locally so a missing peer costs at most one timeout per slot.
// The mapped diagnostic is written only on failure. Never pass untrusted
// indices to the expert table, even when a late packet races the timeout.
extern "C" __global__ void nv_wait(PeerHeader *slot, unsigned epoch, unsigned long long cycles,
                                   unsigned *fault, int *sel, int picks) {
  __shared__ int failed;
  if (!threadIdx.x) {
    unsigned bad = slot->aborted;
    if (!bad) {
      unsigned long long start = clock64();
      while (ld_acquire_sys_u32(&slot->epoch) != epoch) {
        if (clock64() - start >= cycles) {
          bad = 1;
          break;
        }
      }
      if (!bad) bad = slot->sender_failed;
      if (bad) {
        slot->aborted = 1;
        st_release_sys_u32(fault, 1);
      }
    }
    failed = bad;
  }
  __syncthreads();
  // TP2 sparse selections can span several CTA widths. Never let a
  // late packet supply stale row numbers after a timeout.
  for (int i = threadIdx.x; i < picks; i += blockDim.x)
    sel[i] = failed ? 0 : ((const int *)(slot + 1))[i];
}

extern "C" __global__ void nv_plan(const int *sel, const ExpSlot *tab, int layer, int E,
                                   int K, int T, int *plan) {
  __shared__ int first[64];
  expert_plan(sel, tab, layer, E, K, T, plan, first);
}
