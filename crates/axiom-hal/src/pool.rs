//! Stream-ordered segregated power-of-2 slab memory pool for accelerator & host buffers.

use axiom_core::AxiomResult;
use axiom_pal::{AlignedBuffer, NumaNodeId};
use std::collections::BTreeMap;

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
#[derive(Debug)]
pub struct PooledBuffer {
    pub bucket_bytes: usize,
    pub logical_bytes: usize,
    pub inner: AlignedBuffer,
}

/// Segregated size-class slab pool minimizing OS allocator churn during training iterations.
#[derive(Debug, Default)]
pub struct MemoryPool {
    free_lists: BTreeMap<usize, Vec<AlignedBuffer>>,
    stats: PoolStats,
}

impl MemoryPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Acquire a cache-line aligned buffer of at least `bytes` length.
    pub fn acquire(&mut self, bytes: usize) -> AxiomResult<PooledBuffer> {
        let bucket = bytes.max(64).next_power_of_two();
        let inner = if let Some(buf) = self.free_lists.get_mut(&bucket).and_then(Vec::pop) {
            self.stats.alloc_hits += 1;
            self.stats.cached_bytes -= bucket;
            buf
        } else {
            self.stats.alloc_misses += 1;
            AlignedBuffer::new_zeroed(bucket, AlignedBuffer::CACHE_LINE_ALIGN, NumaNodeId::UNSPECIFIED)?
        };
        self.stats.active_bytes += bucket;
        if self.stats.active_bytes > self.stats.peak_bytes {
            self.stats.peak_bytes = self.stats.active_bytes;
        }
        Ok(PooledBuffer {
            bucket_bytes: bucket,
            logical_bytes: bytes,
            inner,
        })
    }

    /// Return a buffer to its size-class free list for instant reuse on the next step.
    pub fn release(&mut self, buf: PooledBuffer) {
        self.stats.active_bytes = self.stats.active_bytes.saturating_sub(buf.bucket_bytes);
        self.stats.cached_bytes += buf.bucket_bytes;
        self.free_lists
            .entry(buf.bucket_bytes)
            .or_default()
            .push(buf.inner);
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
    fn memory_pool_reuses_released_slabs() {
        let mut pool = MemoryPool::new();
        let b1 = pool.acquire(1000).unwrap();
        assert_eq!(pool.stats().alloc_misses, 1);
        pool.release(b1);
        let b2 = pool.acquire(900).unwrap();
        assert_eq!(pool.stats().alloc_hits, 1);
        assert_eq!(b2.bucket_bytes, 1024);
        pool.release(b2);
    }
}
