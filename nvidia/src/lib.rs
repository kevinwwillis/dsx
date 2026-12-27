//! dsx: DeepSeek-V4.1-Flash(-1017) on one desktop (2x RTX 3090 or one RTX 5090, 128 GB RAM): dense half on the GPU,
//! routed experts spread over VRAM, a RAM arena and the file. The shared parts (config, readers, formats, CPU
//! reference, server) are in `dsx-core` and re-exported here under their old paths.

pub use dsx_core::{dspark, formats, gguf, iqgrid, looped, model, numerics, safetensors, t16};

#[cfg(feature = "cuda")]
pub mod attn;
pub mod cpu;
mod fp4_cache;
pub mod engram_gather;
#[cfg(feature = "cuda")]
pub mod experts;
#[cfg(feature = "cuda")]
pub mod gpu;
#[cfg(feature = "cuda")]
pub mod gpumodel;
#[cfg(feature = "cuda")]
pub mod handoff;
pub mod memledger;
/// Bounded host cache arena for parked conversation lineages (no CUDA dependency of its own).
pub mod hostcache;
/// Automatic expert tiering across media (learned use, persistent state, idle warming, SSD buffer for HDD models).
pub mod tier;
pub mod q6;
/// Growing conversation seats (`--turn-grow`): row, step and pool arithmetic and the order when memory runs out.
pub mod seats;
pub mod spec;
/// Speculative verify passes on one conversation: where their rows go and what a kept prefix commits (no CUDA).
pub mod spec_commit;
/// Zero-VRAM suffix drafter: drafts copied from the conversation's own tokens (no CUDA).
pub mod spec_suffix;
#[cfg(feature = "cuda")]
pub mod topk;

/// The server (from dsx-core) and the GPU engine behind it.
pub mod server {
    pub use dsx_core::server::*;
    pub mod prefix;
    /// pure cache policy: LRU/admission arithmetic, independent of the GPU
    pub mod session_policy;
    /// host cache manager for several conversation lineages (needs the GPU state capture in `gpumodel`)
    #[cfg(feature = "cuda")]
    pub mod session_cache;
    #[cfg(feature = "cuda")]
    pub mod real;
    /// pure take-turns policy: which slot and saved state a request starts from
    pub mod turns_policy;
    /// saved conversations that outlive the server: files, index, purge rules (`--chat-pool-dir`)
    pub mod chatpool;
    /// several conversations taking turns on one GPU model (`--parallel`)
    #[cfg(feature = "cuda")]
    pub mod turns;
}
