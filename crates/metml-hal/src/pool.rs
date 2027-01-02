//! Stream-ordered segregated power-of-2 slab memory pool for accelerator & host buffers.

use metml_core::{AxiomError, AxiomResult};
use metml_pal::{AlignedBuffer, NumaNodeId};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

/// Default upper bound on idle cached bytes retained by a `MemoryPool` (256 MiB).
pub const DEFAULT_MAX_CACHED_BYTES: usize = 256 * 1024 * 1024;

/// Live allocation & reuse telemetry for `MemoryPool`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub active_bytes: usize,
    pub peak_bytes: usize,
    pub cached_bytes: usize,
    pub alloc_hits: u64,
    pub alloc_misses: u64,
}

/// Owned cache-line aligned buffer tracked by a `MemoryPool`.
///
/// Fields are encapsulated so callers cannot forge `bucket_bytes` or release a slab into an
/// incompatible size class.
#[derive(Debug)]
pub struct PooledBuffer {
    pool_id: u64,
    bucket_bytes: usize,
    logical_bytes: usize,
    inner: AlignedBuffer,
}

impl PooledBuffer {
    #[inline]
    pub fn bucket_bytes(&self) -> usize {
        self.bucket_bytes
    }

    #[inline]
    pub fn logical_bytes(&self) -> usize {
        self.logical_bytes
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.inner.as_slice()[..self.logical_bytes]
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.inner.as_mut_slice()[..self.logical_bytes]
    }

    #[inline]
    pub fn aligned_buffer(&self) -> &AlignedBuffer {
        &self.inner
    }
}

/// Segregated size-class slab pool minimizing OS allocator churn during training iterations.
#[derive(Debug)]
pub struct MemoryPool {
    pool_id: u64,
    max_cached_bytes: usize,
    free_lists: BTreeMap<usize, Vec<AlignedBuffer>>,
    stats: PoolStats,
}

impl Default for MemoryPool {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryPool {
    pub fn new() -> Self {
        Self::with_max_cached_bytes(DEFAULT_MAX_CACHED_BYTES)
    }

    pub fn with_max_cached_bytes(max_cached_bytes: usize) -> Self {
        Self {
            pool_id: NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed),
            max_cached_bytes,
            free_lists: BTreeMap::new(),
            stats: PoolStats::default(),
        }
    }

    /// Acquire a zeroed cache-line aligned buffer of at least `bytes` length.
    pub fn acquire(&mut self, bytes: usize) -> AxiomResult<PooledBuffer> {
        if bytes > isize::MAX as usize {
            return Err(AxiomError::HalError(format!(
                "MemoryPool::acquire({bytes}) exceeds isize::MAX"
            )));
        }
        let bucket = bytes
            .max(AlignedBuffer::CACHE_LINE_ALIGN)
            .checked_next_power_of_two()
            .filter(|&b| b <= isize::MAX as usize)
            .ok_or_else(|| {
                AxiomError::HalError(format!(
                    "MemoryPool::acquire({bytes}) cannot form a power-of-two bucket <= isize::MAX"
                ))
            })?;

        let inner = if let Some(mut buf) = self.free_lists.get_mut(&bucket).and_then(Vec::pop) {
            self.stats.alloc_hits += 1;
            self.stats.cached_bytes = self.stats.cached_bytes.saturating_sub(bucket);
            // Zero recycled memory up to the requested logical slice to prevent stale data leaks.
            buf.as_mut_slice()[..bytes].fill(0);
            buf
        } else {
            self.stats.alloc_misses += 1;
            AlignedBuffer::new_zeroed(
                bucket,
                AlignedBuffer::CACHE_LINE_ALIGN,
                NumaNodeId::UNSPECIFIED,
            )?
        };
        self.stats.active_bytes = self.stats.active_bytes.saturating_add(bucket);
        if self.stats.active_bytes > self.stats.peak_bytes {
            self.stats.peak_bytes = self.stats.active_bytes;
        }
        Ok(PooledBuffer {
            pool_id: self.pool_id,
            bucket_bytes: bucket,
            logical_bytes: bytes,
            inner,
        })
    }

    /// Return a buffer to its originating pool's size-class free list for instant reuse.
    pub fn release(&mut self, buf: PooledBuffer) {
        if buf.pool_id != self.pool_id {
            // Foreign buffer from another pool instance: drop cleanly without corrupting local accounting.
            drop(buf);
            return;
        }
        self.stats.active_bytes = self.stats.active_bytes.saturating_sub(buf.bucket_bytes);
        if self
            .stats
            .cached_bytes
            .checked_add(buf.bucket_bytes)
            .is_some_and(|next| next <= self.max_cached_bytes)
        {
            self.stats.cached_bytes += buf.bucket_bytes;
            self.free_lists
                .entry(buf.bucket_bytes)
                .or_default()
                .push(buf.inner);
        }
    }

    pub fn stats(&self) -> PoolStats {
        self.stats
    }

    pub fn clear_cache(&mut self) {
        self.free_lists.clear();
        self.stats.cached_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_pool_reuses_and_zeroes_released_slabs() {
        let mut pool = MemoryPool::new();
        let mut b1 = pool.acquire(1000).unwrap();
        assert_eq!(pool.stats().alloc_misses, 1);
        b1.as_mut_slice().fill(0xAA);
        pool.release(b1);

        let b2 = pool.acquire(900).unwrap();
        assert_eq!(pool.stats().alloc_hits, 1);
        assert_eq!(b2.bucket_bytes(), 1024);
        assert!(b2.as_slice().iter().all(|&b| b == 0));
        pool.release(b2);
    }

    #[test]
    fn memory_pool_rejects_overflowing_power_of_two_requests_in_release() {
        let mut pool = MemoryPool::new();
        assert!(matches!(
            pool.acquire(usize::MAX),
            Err(AxiomError::HalError(_))
        ));
        assert!(matches!(
            pool.acquire((usize::MAX >> 1) + 2),
            Err(AxiomError::HalError(_))
        ));
        assert!(matches!(
            pool.acquire((isize::MAX as usize) + 1),
            Err(AxiomError::HalError(_))
        ));
    }

    #[test]
    fn memory_pool_guards_cross_pool_release_and_cache_cap() {
        let mut p1 = MemoryPool::with_max_cached_bytes(1024);
        let mut p2 = MemoryPool::with_max_cached_bytes(1024);
        let b_foreign = p1.acquire(512).unwrap();
        p2.release(b_foreign);
        assert_eq!(p2.stats().cached_bytes, 0);

        let b_oversize = p2.acquire(2048).unwrap();
        p2.release(b_oversize);
        assert_eq!(p2.stats().cached_bytes, 0);
    }
}
