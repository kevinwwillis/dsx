//! Cache format is process-wide. Kernel lookup, VMM geometry, and the disk
//! worker must agree even if the environment changes after model creation.
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Layout {
    Bf16,
    Packed,
}

pub(crate) fn layout() -> Layout {
    static LAYOUT: OnceLock<Layout> = OnceLock::new();
    *LAYOUT.get_or_init(|| Layout::resolve(std::env::var("DSX_FP4_CACHE").ok().as_deref()))
}

impl Layout {
    fn resolve(value: Option<&str>) -> Self {
        if value == Some("0") { Self::Bf16 } else { Self::Packed }
    }

    pub fn packed(self) -> bool {
        self == Self::Packed
    }

    pub fn file_magic(self) -> &'static [u8; 8] {
        if self.packed() { b"DSXFILE3" } else { b"DSXFILE2" }
    }

    pub fn index_magic(self) -> &'static [u8; 8] {
        if self.packed() { b"DSXCIDX3" } else { b"DSXCIDX2" }
    }

    pub fn stride(self, width: usize, group: usize) -> usize {
        if self.packed() { width / 2 + width / group } else { width * 2 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seats::{CacheGeo, covers, seat_need};

    #[test]
    fn mapped_and_logical_sizes() {
        assert_eq!(Layout::resolve(None), Layout::Packed);
        assert_eq!(Layout::resolve(Some("1")), Layout::Packed);
        assert_eq!(Layout::resolve(Some("0")), Layout::Bf16);
        const MIB: usize = 1 << 20;
        for (layout, rows, mapped) in [
            (Layout::Packed, [288, 68], [118, 228]),
            (Layout::Bf16, [1024, 256], [400, 800]),
        ] {
            assert_eq!([layout.stride(512, 16), layout.stride(128, 32)], rows);
            for (ctx, mib) in [131072, 262144].into_iter().zip(mapped) {
                let mut seat = vec![];
                for ratio in [1, 2, 2, 2] {
                    for row_bytes in rows {
                        seat.push((CacheGeo { ratio, row_bytes, full: ctx / ratio * row_bytes,
                            step: 8192, gran: 2 * MIB }, 0));
                    }
                }
                assert_eq!(seat_need(&seat, ctx), mib * MIB);
                for n in [1, 8192, 8193, 125114, 125126, ctx] {
                    for (g, bytes) in &mut seat {
                        for (off, len) in g.segments(*bytes, n) {
                            assert_eq!(off, *bytes);
                            *bytes += len;
                        }
                        assert_eq!(*bytes, g.target(n));
                    }
                    assert!(covers(&seat, n));
                }
            }
        }
    }
}
