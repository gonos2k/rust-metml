//! Cache-line aligned host allocations, NUMA node tags, and huge-page policies.
//!
//! Strictly whitelisted `unsafe` firewall file inside `metml-pal`.

use metml_core::{AxiomError, AxiomResult};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ptr::NonNull;

/// 2-byte NUMA node identifier (`u16::MAX` = unspecified).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct NumaNodeId(pub u16);

impl NumaNodeId {
    pub const UNSPECIFIED: Self = Self(u16::MAX);
}

/// 1-byte huge page allocation policy.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HugePagePolicy {
    #[default]
    Default = 0,
    PreferTransparent = 1,
    Explicit2MiB = 2,
    Never = 3,
}

/// 64-byte cache-line (AVX-512 / DMA friendly) aligned host byte buffer.
#[derive(Debug)]
pub struct AlignedBuffer {
    ptr: NonNull<u8>,
    len: usize,
    alloc_len: usize,
    align: usize,
    numa_node: NumaNodeId,
}

unsafe impl Send for AlignedBuffer {}
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    pub const CACHE_LINE_ALIGN: usize = 64;

    /// Allocate `len` zeroed bytes aligned to `align` (must be a power of two; promoted to >= 64B).
    pub fn new_zeroed(len: usize, align: usize, numa_node: NumaNodeId) -> AxiomResult<Self> {
        if !align.is_power_of_two() {
            return Err(AxiomError::PalError(format!(
                "requested alignment must be a non-zero power of two, got {align}"
            )));
        }
        let eff_align = align.max(Self::CACHE_LINE_ALIGN);
        if len > isize::MAX as usize {
            return Err(AxiomError::PalError(format!(
                "allocation length {len} exceeds isize::MAX"
            )));
        }
        let alloc_len = len.max(eff_align);
        let layout = Layout::from_size_align(alloc_len, eff_align)
            .map_err(|e| AxiomError::PalError(format!("invalid layout: {e}")))?;
        // SAFETY: `alloc_len >= eff_align >= 64`, so `layout.size() > 0` and alignment is a valid power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| AxiomError::PalError(format!("OOM allocating {alloc_len} bytes")))?;
        Ok(Self {
            ptr,
            len,
            alloc_len,
            align: eff_align,
            numa_node,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn align(&self) -> usize {
        self.align
    }

    #[inline]
    pub fn numa_node(&self) -> NumaNodeId {
        self.numa_node
    }

    /// Re-zero the entire logical slice (used when recycling slabs across pool acquisitions).
    #[inline]
    pub fn zero_fill(&mut self) {
        self.as_mut_slice().fill(0);
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to `self.alloc_len >= self.len` initialized bytes live for `&self`.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` guarantees exclusive access to `self.alloc_len >= self.len` initialized bytes.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        if let Ok(layout) = Layout::from_size_align(self.alloc_len, self.align) {
            // SAFETY: `self.ptr` was allocated with `alloc_zeroed(layout)` using identical `(alloc_len, align)`.
            unsafe {
                dealloc(self.ptr.as_ptr(), layout);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_buffer_respects_64b_alignment_and_rejects_bad_inputs() {
        let mut buf = AlignedBuffer::new_zeroed(256, 64, NumaNodeId::UNSPECIFIED).unwrap();
        assert!((buf.as_slice().as_ptr() as usize).is_multiple_of(64));
        buf.as_mut_slice()[0] = 42;
        assert_eq!(buf.as_slice()[0], 42);
        buf.zero_fill();
        assert_eq!(buf.as_slice()[0], 0);

        // Adversarial: non-power-of-two alignments < 64 must NOT be silently masked by `.max(64)`
        assert!(AlignedBuffer::new_zeroed(128, 0, NumaNodeId::UNSPECIFIED).is_err());
        assert!(AlignedBuffer::new_zeroed(128, 3, NumaNodeId::UNSPECIFIED).is_err());
        assert!(AlignedBuffer::new_zeroed(128, 48, NumaNodeId::UNSPECIFIED).is_err());
        // Oversized length > isize::MAX must return clean PalError without panicking or wrapping
        assert!(
            AlignedBuffer::new_zeroed((isize::MAX as usize) + 1, 64, NumaNodeId::UNSPECIFIED)
                .is_err()
        );
    }
}
