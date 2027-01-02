//! Paged KV Cache (vLLM-style fixed physical blocks with multi-layer slab storage, Copy-on-Write,
//! and monotonic generation epochs) & Reference-Counted Radix Prefix Cache with LRU eviction.

use metml_core::{AxiomError, AxiomResult};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_KV_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Physical KV block handle inside a `PagedKvCache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvBlockId(pub usize);

#[derive(Debug, Clone)]
struct PhysicalKvBlock {
    k: Vec<f32>, // [n_layers, block_size, kv_dim]
    v: Vec<f32>, // [n_layers, block_size, kv_dim]
    filled: usize,
    ref_count: usize,
    alloc_epoch: u64,
}

/// Zero-fragmentation fixed-block KV cache shared across concurrent requests.
///
/// Each physical block stores `[n_layers, block_size, kv_dim]` key/value slices and carries
/// a monotonically increasing `alloc_epoch` + `ref_count` so freed/reallocated blocks can
/// never be confused with previously cached prefix blocks (`C-DL-02` prevention).
#[derive(Debug, Clone)]
pub struct PagedKvCache {
    pub block_size: usize,
    pub kv_dim: usize,
    n_layers: usize,
    blocks: Vec<PhysicalKvBlock>,
    free_list: Vec<KvBlockId>,
}

impl PagedKvCache {
    pub fn new(num_blocks: usize, block_size: usize, kv_dim: usize) -> Self {
        Self::with_layers(num_blocks, block_size, kv_dim, 1)
    }

    pub fn with_layers(
        num_blocks: usize,
        block_size: usize,
        kv_dim: usize,
        n_layers: usize,
    ) -> Self {
        let block_size = block_size.max(1);
        let n_layers = n_layers.max(1);
        let slab_len = n_layers
            .checked_mul(block_size)
            .and_then(|v| v.checked_mul(kv_dim))
            .expect("PagedKvCache slab size overflow");
        let mut blocks = Vec::with_capacity(num_blocks);
        let mut free_list = Vec::with_capacity(num_blocks);
        for id in 0..num_blocks {
            blocks.push(PhysicalKvBlock {
                k: vec![0.0; slab_len],
                v: vec![0.0; slab_len],
                filled: 0,
                ref_count: 0,
                alloc_epoch: 0,
            });
            free_list.push(KvBlockId(num_blocks - 1 - id));
        }
        Self {
            block_size,
            kv_dim,
            n_layers,
            blocks,
            free_list,
        }
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    /// Ensure physical slabs can hold at least `required_layers` transformer layers,
    /// preserving any existing cached layers (`0..self.n_layers`) in-place.
    pub fn ensure_layers(&mut self, required_layers: usize) {
        let req = required_layers.max(1);
        if req <= self.n_layers {
            return;
        }
        let new_slab = req
            .checked_mul(self.block_size)
            .and_then(|v| v.checked_mul(self.kv_dim))
            .expect("PagedKvCache ensure_layers overflow");
        for blk in &mut self.blocks {
            blk.k.resize(new_slab, 0.0);
            blk.v.resize(new_slab, 0.0);
        }
        self.n_layers = req;
    }

    pub fn free_blocks(&self) -> usize {
        self.free_list.len()
    }

    pub fn total_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn block_epoch(&self, id: KvBlockId) -> Option<u64> {
        let blk = self.blocks.get(id.0)?;
        if blk.ref_count > 0 {
            Some(blk.alloc_epoch)
        } else {
            None
        }
    }

    pub fn block_filled(&self, id: KvBlockId) -> usize {
        self.blocks.get(id.0).map_or(0, |b| b.filled)
    }

    pub fn block_ref_count(&self, id: KvBlockId) -> usize {
        self.blocks.get(id.0).map_or(0, |b| b.ref_count)
    }

    pub fn is_block_live_at_epoch(&self, id: KvBlockId, epoch: u64) -> bool {
        epoch != 0
            && self
                .blocks
                .get(id.0)
                .is_some_and(|b| b.ref_count > 0 && b.alloc_epoch == epoch)
    }

    pub fn sequence_len(&self, page_table: &[KvBlockId]) -> usize {
        page_table
            .iter()
            .map(|&id| self.blocks.get(id.0).map_or(0, |b| b.filled))
            .sum()
    }

    pub fn allocate_block(&mut self) -> AxiomResult<KvBlockId> {
        let id = self.free_list.pop().ok_or_else(|| {
            AxiomError::HalError("PagedKvCache out of physical KV blocks".to_string())
        })?;
        let epoch = NEXT_KV_EPOCH.fetch_add(1, Ordering::Relaxed);
        let blk = &mut self.blocks[id.0];
        blk.k.fill(0.0);
        blk.v.fill(0.0);
        blk.filled = 0;
        blk.ref_count = 1;
        blk.alloc_epoch = epoch;
        Ok(id)
    }

    /// Allocate a physical KV block, automatically evicting an unpinned LRU leaf from `radix`
    /// if the free list is exhausted.
    pub fn allocate_block_with_eviction(
        &mut self,
        radix: &mut RadixPrefixCache,
    ) -> AxiomResult<KvBlockId> {
        if self.free_list.is_empty() {
            let _ = radix.evict_lru(self, 1);
        }
        self.allocate_block()
    }

    /// Share an existing live KV block across another request or prefix cache (`ref_count += 1`).
    pub fn retain_block(&mut self, id: KvBlockId) {
        let blk = self
            .blocks
            .get_mut(id.0)
            .expect("retain_block out-of-range KvBlockId");
        assert!(
            blk.ref_count > 0,
            "cannot retain freed KvBlockId({}) with ref_count == 0",
            id.0
        );
        blk.ref_count += 1;
    }

    /// Release one reference to `id`; when `ref_count` drops to `0`, zero-scrubs KV memory,
    /// invalidates `alloc_epoch`, and returns the block to `free_list`.
    pub fn release_block(&mut self, id: KvBlockId) {
        if let Some(blk) = self.blocks.get_mut(id.0) {
            if blk.ref_count > 0 {
                blk.ref_count -= 1;
                if blk.ref_count == 0 {
                    blk.k.fill(0.0);
                    blk.v.fill(0.0);
                    blk.filled = 0;
                    blk.alloc_epoch = 0;
                    self.free_list.push(id);
                }
            }
        }
    }

    /// Release all blocks referenced by `page_table` and clear `page_table`.
    pub fn release_sequence(&mut self, page_table: &mut Vec<KvBlockId>) {
        for id in page_table.drain(..) {
            self.release_block(id);
        }
    }

    /// Reserve one new token slot `(block_id, slot_in_block)` at the tail of `page_table`,
    /// performing Copy-on-Write if the tail block is partially filled and shared (`ref_count > 1`).
    pub fn reserve_token_slot(
        &mut self,
        page_table: &mut Vec<KvBlockId>,
    ) -> AxiomResult<(KvBlockId, usize)> {
        for &id in page_table.iter() {
            if id.0 >= self.blocks.len() || self.blocks[id.0].ref_count == 0 {
                return Err(AxiomError::InvalidArgument(format!(
                    "page_table contains invalid or freed KvBlockId({})",
                    id.0
                )));
            }
        }
        match page_table.last().copied() {
            None => {
                let new_id = self.allocate_block()?;
                page_table.push(new_id);
            }
            Some(last_id) if self.blocks[last_id.0].filled >= self.block_size => {
                let new_id = self.allocate_block()?;
                page_table.push(new_id);
            }
            Some(last_id) if self.blocks[last_id.0].ref_count > 1 => {
                // Copy-on-Write clone of partially filled shared block
                let new_id = self.allocate_block()?;
                let old_filled = self.blocks[last_id.0].filled;
                let k_clone = self.blocks[last_id.0].k.clone();
                let v_clone = self.blocks[last_id.0].v.clone();
                self.blocks[new_id.0].k.copy_from_slice(&k_clone);
                self.blocks[new_id.0].v.copy_from_slice(&v_clone);
                self.blocks[new_id.0].filled = old_filled;
                self.release_block(last_id);
                *page_table.last_mut().unwrap() = new_id;
            }
            Some(_) => {}
        }

        let bid = *page_table.last().unwrap();
        let blk = &mut self.blocks[bid.0];
        let slot = blk.filled;
        blk.filled += 1;
        Ok((bid, slot))
    }

    /// Write `(k_vec, v_vec)` (`len == kv_dim`) for `layer` into `(id, slot)`.
    pub fn write_layer_slot(
        &mut self,
        id: KvBlockId,
        slot: usize,
        layer: usize,
        k_vec: &[f32],
        v_vec: &[f32],
    ) -> AxiomResult<()> {
        if k_vec.len() != self.kv_dim || v_vec.len() != self.kv_dim {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![self.kv_dim],
                actual: vec![k_vec.len()],
            });
        }
        if layer >= self.n_layers || slot >= self.block_size {
            return Err(AxiomError::InvalidArgument(format!(
                "write_layer_slot out of range (layer={layer}/{}, slot={slot}/{})",
                self.n_layers, self.block_size
            )));
        }
        let blk = self.blocks.get_mut(id.0).ok_or_else(|| {
            AxiomError::InvalidArgument(format!("invalid KvBlockId({})", id.0))
        })?;
        if blk.ref_count == 0 || slot >= blk.filled {
            return Err(AxiomError::InvalidArgument(
                "write_layer_slot targets unallocated slot".to_string(),
            ));
        }
        let layer_stride = self.block_size * self.kv_dim;
        let off = layer * layer_stride + slot * self.kv_dim;
        blk.k[off..off + self.kv_dim].copy_from_slice(k_vec);
        blk.v[off..off + self.kv_dim].copy_from_slice(v_vec);
        Ok(())
    }

    /// Read `(k_slice, v_slice)` (`len == kv_dim`) at sequence token position `token_pos` for `layer`.
    pub fn read_sequence_layer_kv(
        &self,
        page_table: &[KvBlockId],
        token_pos: usize,
        layer: usize,
    ) -> AxiomResult<(&[f32], &[f32])> {
        let blk_idx = token_pos / self.block_size;
        let slot = token_pos % self.block_size;
        let &bid = page_table.get(blk_idx).ok_or_else(|| {
            AxiomError::InvalidArgument(format!(
                "token_pos {token_pos} exceeds page_table length {}",
                page_table.len()
            ))
        })?;
        let blk = self.blocks.get(bid.0).ok_or_else(|| {
            AxiomError::InvalidArgument(format!("invalid KvBlockId({})", bid.0))
        })?;
        if blk.ref_count == 0 || slot >= blk.filled || layer >= self.n_layers {
            return Err(AxiomError::InvalidArgument(format!(
                "invalid KV slot read (bid={}, slot={slot}/{}, layer={layer}/{})",
                bid.0, blk.filled, self.n_layers
            )));
        }
        let layer_stride = self.block_size * self.kv_dim;
        let off = layer * layer_stride + slot * self.kv_dim;
        Ok((&blk.k[off..off + self.kv_dim], &blk.v[off..off + self.kv_dim]))
    }

    /// Append one token's Layer-0 K/V vectors (`len == kv_dim`) to a sequence's page table.
    pub fn append_token(
        &mut self,
        page_table: &mut Vec<KvBlockId>,
        k_vec: &[f32],
        v_vec: &[f32],
    ) -> AxiomResult<()> {
        if k_vec.len() != self.kv_dim || v_vec.len() != self.kv_dim {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![self.kv_dim],
                actual: vec![k_vec.len()],
            });
        }
        let (bid, slot) = self.reserve_token_slot(page_table)?;
        self.write_layer_slot(bid, slot, 0, k_vec, v_vec)
    }

    /// Gather all cached Layer-0 `(K, V)` vectors for a sequence's page table.
    pub fn gather_kv(&self, page_table: &[KvBlockId]) -> (Vec<f32>, Vec<f32>, usize) {
        self.gather_layer_kv(page_table, 0)
            .unwrap_or_else(|_| (Vec::new(), Vec::new(), 0))
    }

    /// Gather all cached `(K, V)` vectors for `layer` across `page_table`.
    pub fn gather_layer_kv(
        &self,
        page_table: &[KvBlockId],
        layer: usize,
    ) -> AxiomResult<(Vec<f32>, Vec<f32>, usize)> {
        if layer >= self.n_layers {
            return Err(AxiomError::InvalidArgument(format!(
                "layer {layer} >= n_layers {}",
                self.n_layers
            )));
        }
        let total_tokens = self.sequence_len(page_table);
        let mut ks = Vec::with_capacity(total_tokens * self.kv_dim);
        let mut vs = Vec::with_capacity(total_tokens * self.kv_dim);
        let layer_stride = self.block_size * self.kv_dim;
        let base = layer * layer_stride;
        for &id in page_table {
            let blk = self.blocks.get(id.0).ok_or_else(|| {
                AxiomError::InvalidArgument(format!("invalid KvBlockId({})", id.0))
            })?;
            if blk.ref_count == 0 {
                return Err(AxiomError::InvalidArgument(format!(
                    "gather_layer_kv encountered freed KvBlockId({})",
                    id.0
                )));
            }
            let len = blk.filled * self.kv_dim;
            ks.extend_from_slice(&blk.k[base..base + len]);
            vs.extend_from_slice(&blk.v[base..base + len]);
        }
        Ok((ks, vs, total_tokens))
    }
}

#[derive(Debug, Clone, Copy)]
struct CachedBlockRef {
    id: KvBlockId,
    /// `0` for legacy unretained metadata entries; `> 0` for epoch-verified retained entries.
    epoch: u64,
    retained: bool,
}

/// Trie node in a Radix Prefix Cache mapping shared token-block chunks to reusable `KvBlockId`s.
#[derive(Debug, Clone, Default)]
struct RadixNode {
    children: BTreeMap<Vec<usize>, RadixNode>,
    entry: Option<CachedBlockRef>,
    last_access_tick: u64,
}

/// Radix Prefix Cache sharing precomputed system-prompt KV blocks across requests (SGLang-style),
/// coupled with `PagedKvCache` reference counting, generation-epoch validation, and LRU eviction.
#[derive(Debug, Clone)]
pub struct RadixPrefixCache {
    block_size: usize,
    root: RadixNode,
    clock: u64,
    pub prefix_hits: u64,
    pub prefix_misses: u64,
}

impl RadixPrefixCache {
    pub fn new(block_size: usize) -> Self {
        Self {
            block_size: block_size.max(1),
            root: RadixNode::default(),
            clock: 0,
            prefix_hits: 0,
            prefix_misses: 0,
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Reference-counted & epoch-verified prefix insertion (`[C-DL-02]` safe API):
    /// retains every full KV block in `kv_cache` so subsequent `release_sequence` by the producer
    /// cannot cause use-after-free or cross-request KV leakage.
    pub fn insert_prefix_retained(
        &mut self,
        tokens: &[usize],
        page_table: &[KvBlockId],
        kv_cache: &mut PagedKvCache,
    ) -> AxiomResult<usize> {
        if self.block_size != kv_cache.block_size {
            return Err(AxiomError::InvalidArgument(format!(
                "RadixPrefixCache block_size ({}) != PagedKvCache block_size ({})",
                self.block_size, kv_cache.block_size
            )));
        }
        let tick = self.next_tick();
        let mut cur = &mut self.root;
        let mut cached_blocks = 0usize;

        for (chunk, &bid) in tokens.chunks_exact(self.block_size).zip(page_table.iter()) {
            let Some(epoch) = kv_cache.block_epoch(bid) else {
                break;
            };
            if kv_cache.block_filled(bid) != self.block_size {
                break;
            }
            cur = cur.children.entry(chunk.to_vec()).or_default();
            cur.last_access_tick = tick;

            if let Some(old) = cur.entry {
                if old.id == bid && old.epoch == epoch && old.retained {
                    cached_blocks += 1;
                    continue;
                }
                if old.retained && kv_cache.is_block_live_at_epoch(old.id, old.epoch) {
                    kv_cache.release_block(old.id);
                }
            }
            kv_cache.retain_block(bid);
            cur.entry = Some(CachedBlockRef {
                id: bid,
                epoch,
                retained: true,
            });
            cached_blocks += 1;
        }
        Ok(cached_blocks * self.block_size)
    }

    /// Match the longest live cached prefix against `kv_cache`, verifying block epochs and
    /// incrementing `ref_count` (`retain_block`) on every returned block for the caller's page table.
    pub fn match_prefix_retained(
        &mut self,
        tokens: &[usize],
        kv_cache: &mut PagedKvCache,
    ) -> (usize, Vec<KvBlockId>) {
        let tick = self.next_tick();
        let mut cur = &mut self.root;
        let mut blocks = Vec::new();

        for chunk in tokens.chunks_exact(self.block_size) {
            let Some(child) = cur.children.get_mut(chunk) else {
                break;
            };
            let Some(entry) = child.entry else {
                break;
            };
            let valid = if entry.epoch > 0 {
                kv_cache.is_block_live_at_epoch(entry.id, entry.epoch)
                    && kv_cache.block_filled(entry.id) == self.block_size
            } else {
                kv_cache.block_ref_count(entry.id) > 0
                    && kv_cache.block_filled(entry.id) == self.block_size
            };
            if !valid {
                child.entry = None;
                break;
            }
            kv_cache.retain_block(entry.id);
            child.last_access_tick = tick;
            blocks.push(entry.id);
            cur = child;
        }

        if blocks.is_empty() {
            self.prefix_misses += 1;
        } else {
            self.prefix_hits += 1;
        }
        (blocks.len() * self.block_size, blocks)
    }

    /// Evict up to `max_blocks` least-recently-used unpinned leaf blocks (`ref_count == 1`),
    /// releasing their physical KV blocks back to `kv_cache`. Returns number of blocks freed.
    pub fn evict_lru(&mut self, kv_cache: &mut PagedKvCache, max_blocks: usize) -> usize {
        let mut evicted = 0usize;
        while evicted < max_blocks {
            let mut oldest: Option<(Vec<Vec<usize>>, u64)> = None;
            let mut path_buf = Vec::new();
            Self::find_oldest_evictable_leaf(&self.root, kv_cache, &mut path_buf, &mut oldest);
            let Some((victim_path, _)) = oldest else {
                break;
            };
            if Self::remove_leaf_at_path(&mut self.root, &victim_path, kv_cache) {
                evicted += 1;
            } else {
                break;
            }
        }
        evicted
    }

    fn find_oldest_evictable_leaf(
        node: &RadixNode,
        kv_cache: &PagedKvCache,
        path: &mut Vec<Vec<usize>>,
        best: &mut Option<(Vec<Vec<usize>>, u64)>,
    ) {
        for (key, child) in &node.children {
            path.push(key.clone());
            if child.children.is_empty() {
                let evictable = match child.entry {
                    None => true,
                    Some(e) if e.retained => {
                        !kv_cache.is_block_live_at_epoch(e.id, e.epoch)
                            || kv_cache.block_ref_count(e.id) == 1
                    }
                    Some(_) => true,
                };
                if evictable
                    && best
                        .as_ref()
                        .is_none_or(|(_, best_tick)| child.last_access_tick < *best_tick)
                {
                    *best = Some((path.clone(), child.last_access_tick));
                }
            } else {
                Self::find_oldest_evictable_leaf(child, kv_cache, path, best);
            }
            path.pop();
        }
    }

    fn remove_leaf_at_path(
        node: &mut RadixNode,
        path: &[Vec<usize>],
        kv_cache: &mut PagedKvCache,
    ) -> bool {
        if path.len() == 1 {
            if let Some(removed) = node.children.remove(&path[0]) {
                if let Some(e) = removed.entry {
                    if e.retained && kv_cache.is_block_live_at_epoch(e.id, e.epoch) {
                        kv_cache.release_block(e.id);
                        return true;
                    }
                }
                return true;
            }
            return false;
        }
        if let Some(child) = node.children.get_mut(&path[0]) {
            let ok = Self::remove_leaf_at_path(child, &path[1..], kv_cache);
            if child.children.is_empty() && child.entry.is_none() {
                node.children.remove(&path[0]);
            }
            return ok;
        }
        false
    }

    /// Legacy metadata-only registration (for tests that do not pass `&mut PagedKvCache`).
    /// Prefer [`Self::insert_prefix_retained`] in serving loops to hold block refcounts.
    pub fn insert_prefix(&mut self, tokens: &[usize], page_table: &[KvBlockId]) {
        let tick = self.next_tick();
        let mut cur = &mut self.root;
        for (chunk, &bid) in tokens.chunks_exact(self.block_size).zip(page_table.iter()) {
            cur = cur.children.entry(chunk.to_vec()).or_default();
            cur.last_access_tick = tick;
            cur.entry = Some(CachedBlockRef {
                id: bid,
                epoch: 0,
                retained: false,
            });
        }
    }

    /// Legacy metadata-only prefix lookup. Prefer [`Self::match_prefix_retained`] in serving loops.
    pub fn match_prefix(&mut self, tokens: &[usize]) -> (usize, Vec<KvBlockId>) {
        let tick = self.next_tick();
        let mut cur = &mut self.root;
        let mut blocks = Vec::new();
        for chunk in tokens.chunks_exact(self.block_size) {
            if let Some(child) = cur.children.get_mut(chunk) {
                if let Some(entry) = child.entry {
                    child.last_access_tick = tick;
                    blocks.push(entry.id);
                    cur = child;
                    continue;
                }
            }
            break;
        }
        if blocks.is_empty() {
            self.prefix_misses += 1;
        } else {
            self.prefix_hits += 1;
        }
        (blocks.len() * self.block_size, blocks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_kv_and_radix_prefix_cache_prevent_uaf_and_evict_lru() {
        let mut cache = PagedKvCache::new(3, 2, 4);
        let mut radix = RadixPrefixCache::new(2);

        // Request A populates 2 blocks (4 tokens), caches prefix with refcount retention, then finishes!
        let mut table_a = Vec::new();
        for t in 0..4 {
            let v = vec![(t + 1) as f32; 4];
            cache.append_token(&mut table_a, &v, &v).unwrap();
        }
        let cached = radix
            .insert_prefix_retained(&[10, 20, 30, 40], &table_a, &mut cache)
            .unwrap();
        assert_eq!(cached, 4);
        let original_blocks = table_a.clone();

        // Request A releases its sequence; RadixPrefixCache STILL holds ref_count == 1!
        cache.release_sequence(&mut table_a);
        assert_eq!(cache.free_blocks(), 1);

        // Request B allocates the 1 remaining free block with secret KV values [99.0; 4]
        let mut table_b = Vec::new();
        cache
            .append_token(&mut table_b, &[99.0; 4], &[99.0; 4])
            .unwrap();
        assert_eq!(cache.free_blocks(), 0);

        // Request C matches Request A's prefix: gets exact original KV, zero leakage from Request B!
        let (matched, mut reused_c) =
            radix.match_prefix_retained(&[10, 20, 30, 40, 55], &mut cache);
        assert_eq!(matched, 4);
        assert_eq!(reused_c, original_blocks);
        let (ks, _, n_tok) = cache.gather_kv(&reused_c);
        assert_eq!(n_tok, 4);
        assert_eq!(&ks[0..4], &[1.0; 4]);
        assert!(!ks.contains(&99.0));

        // Release Request C, then request a new block via LRU eviction when free_blocks == 0!
        cache.release_sequence(&mut reused_c);
        assert_eq!(cache.free_blocks(), 0);
        let evicted_blk = cache.allocate_block_with_eviction(&mut radix).unwrap();
        cache.release_block(evicted_blk);
        assert_eq!(cache.free_blocks(), 1);

        // Evicted leaf block is no longer returned as a full 4-token hit (falls back to 2-token parent!)
        let (matched_after_evict, mut partial_c) =
            radix.match_prefix_retained(&[10, 20, 30, 40], &mut cache);
        assert_eq!(matched_after_evict, 2);
        cache.release_sequence(&mut partial_c);
        cache.release_sequence(&mut table_b);
    }

    #[test]
    fn unretained_legacy_insert_cannot_leak_reallocated_block_via_match_retained() {
        let mut cache = PagedKvCache::new(2, 2, 4);
        let mut radix = RadixPrefixCache::new(2);

        let mut table_a = Vec::new();
        cache.append_token(&mut table_a, &[1.0; 4], &[1.0; 4]).unwrap();
        cache.append_token(&mut table_a, &[2.0; 4], &[2.0; 4]).unwrap();
        let bid_a = table_a[0];

        // Legacy unretained insert, followed by full release and reallocation to Request B
        radix.insert_prefix(&[7, 8], &table_a);
        cache.release_sequence(&mut table_a);

        // Even if we had an epoch-tagged entry, test epoch mismatch rejection directly:
        let mut table_b = Vec::new();
        cache
            .append_token(&mut table_b, &[77.0; 4], &[77.0; 4])
            .unwrap();
        assert_eq!(table_b[0], bid_a); // Reallocated same physical ID, partially filled (1 < 2)
        let (hit, blocks) = radix.match_prefix_retained(&[7, 8], &mut cache);
        assert_eq!(hit, 0);
        assert!(blocks.is_empty());
    }
}
