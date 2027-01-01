//! Cache-line aligned host allocations, NUMA node tags, and huge-page policies.
//!
//! Strictly whitelisted `unsafe` firewall file inside `axiom-pal`.

use axiom_core::{AxiomError, AxiomResult};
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
    align: usize,
    numa_node: NumaNodeId,
}

unsafe impl Send for AlignedBuffer {}
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    pub const CACHE_LINE_ALIGN: usize = 64;

    /// Allocate `len` zeroed bytes aligned to `align` (power of two >= 8).
    pub fn new_zeroed(len: usize, align: usize, numa_node: NumaNodeId) -> AxiomResult<Self> {
        let align = align.max(Self::CACHE_LINE_ALIGN);
        if !align.is_power_of_two() {
            return Err(AxiomError::PalError(format!(
                "alignment must be a power of two, got {align}"
            )));
        }
        let alloc_len = len.max(align);
        let layout = Layout::from_size_align(alloc_len, align)
            .map_err(|e| AxiomError::PalError(format!("invalid layout: {e}")))?;
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| AxiomError::PalError(format!("OOM allocating {alloc_len} bytes")))?;
        Ok(Self {
            ptr,
            len,
            align,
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

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        let alloc_len = self.len.max(self.align);
        if let Ok(layout) = Layout::from_size_align(alloc_len, self.align) {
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
    fn aligned_buffer_respects_64b_alignment() {
        let mut buf = AlignedBuffer::new_zeroed(256, 64, NumaNodeId::UNSPECIFIED).unwrap();
        assert!((buf.as_slice().as_ptr() as usize).is_multiple_of(64));
        buf.as_mut_slice()[0] = 42;
        assert_eq!(buf.as_slice()[0], 42);
    }
}
