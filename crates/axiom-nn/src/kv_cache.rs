//! Paged KV Cache (vLLM-style fixed physical blocks) & Radix Prefix Cache for LLM serving.

use axiom_core::{AxiomError, AxiomResult};
use std::collections::BTreeMap;

/// Physical KV block handle inside a `PagedKvCache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvBlockId(pub usize);

#[derive(Debug, Clone)]
struct PhysicalKvBlock {
    k: Vec<f32>, // [block_size * kv_dim]
    v: Vec<f32>, // [block_size * kv_dim]
    filled: usize,
    ref_count: usize,
}

/// Zero-fragmentation fixed-block KV cache shared across concurrent requests.
#[derive(Debug, Clone)]
pub struct PagedKvCache {
    pub block_size: usize,
    pub kv_dim: usize,
    blocks: Vec<PhysicalKvBlock>,
    free_list: Vec<KvBlockId>,
}

impl PagedKvCache {
    pub fn new(num_blocks: usize, block_size: usize, kv_dim: usize) -> Self {
        let mut blocks = Vec::with_capacity(num_blocks);
        let mut free_list = Vec::with_capacity(num_blocks);
        for id in 0..num_blocks {
            blocks.push(PhysicalKvBlock {
                k: vec![0.0; block_size * kv_dim],
                v: vec![0.0; block_size * kv_dim],
                filled: 0,
                ref_count: 0,
            });
            free_list.push(KvBlockId(num_blocks - 1 - id));
        }
        Self {
            block_size,
            kv_dim,
            blocks,
            free_list,
        }
    }

    pub fn free_blocks(&self) -> usize {
        self.free_list.len()
    }

    pub fn allocate_block(&mut self) -> AxiomResult<KvBlockId> {
        let id = self
            .free_list
            .pop()
            .ok_or_else(|| AxiomError::HalError("PagedKvCache out of physical KV blocks".to_string()))?;
        let blk = &mut self.blocks[id.0];
        blk.filled = 0;
        blk.ref_count = 1;
        Ok(id)
    }

    /// Share an existing KV block across another request (copy-on-write / prefix reuse).
    pub fn retain_block(&mut self, id: KvBlockId) {
        self.blocks[id.0].ref_count += 1;
    }

    pub fn release_block(&mut self, id: KvBlockId) {
        let blk = &mut self.blocks[id.0];
        if blk.ref_count > 0 {
            blk.ref_count -= 1;
            if blk.ref_count == 0 {
                blk.filled = 0;
                self.free_list.push(id);
            }
        }
    }

    /// Append one token's K/V vectors (`len == kv_dim`) to a sequence's page table.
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
        let need_new = match page_table.last() {
            None => true,
            Some(&id) => self.blocks[id.0].filled >= self.block_size || self.blocks[id.0].ref_count > 1,
        };
        if need_new {
            let new_id = self.allocate_block()?;
            page_table.push(new_id);
        }
        let bid = *page_table.last().unwrap();
        let blk = &mut self.blocks[bid.0];
        let off = blk.filled * self.kv_dim;
        blk.k[off..off + self.kv_dim].copy_from_slice(k_vec);
        blk.v[off..off + self.kv_dim].copy_from_slice(v_vec);
        blk.filled += 1;
        Ok(())
    }

    /// Gather all cached `(K, V)` vectors for a sequence's page table.
    pub fn gather_kv(&self, page_table: &[KvBlockId]) -> (Vec<f32>, Vec<f32>, usize) {
        let total_tokens: usize = page_table.iter().map(|id| self.blocks[id.0].filled).sum();
        let mut ks = Vec::with_capacity(total_tokens * self.kv_dim);
        let mut vs = Vec::with_capacity(total_tokens * self.kv_dim);
        for &id in page_table {
            let blk = &self.blocks[id.0];
            let len = blk.filled * self.kv_dim;
            ks.extend_from_slice(&blk.k[..len]);
            vs.extend_from_slice(&blk.v[..len]);
        }
        (ks, vs, total_tokens)
    }
}

/// Trie node in a Radix Prefix Cache mapping shared token-block hashes to reusable `KvBlockId`s.
#[derive(Debug, Clone, Default)]
struct RadixNode {
    children: BTreeMap<Vec<usize>, RadixNode>,
    block_id: Option<KvBlockId>,
}

/// Radix Prefix Cache sharing precomputed system-prompt KV blocks across requests (SGLang-style).
#[derive(Debug, Clone)]
pub struct RadixPrefixCache {
    block_size: usize,
    root: RadixNode,
    pub prefix_hits: u64,
    pub prefix_misses: u64,
}

impl RadixPrefixCache {
    pub fn new(block_size: usize) -> Self {
        Self {
            block_size: block_size.max(1),
            root: RadixNode::default(),
            prefix_hits: 0,
            prefix_misses: 0,
        }
    }

    /// Register full-block chunks of `tokens` with their corresponding `page_table` block IDs.
    pub fn insert_prefix(&mut self, tokens: &[usize], page_table: &[KvBlockId]) {
        let mut cur = &mut self.root;
        for (chunk, &bid) in tokens.chunks_exact(self.block_size).zip(page_table.iter()) {
            cur = cur.children.entry(chunk.to_vec()).or_default();
            cur.block_id = Some(bid);
        }
    }

    /// Match the longest cached prefix of `tokens`, returning `(matched_tokens, reusable_block_ids)`.
    pub fn match_prefix(&mut self, tokens: &[usize]) -> (usize, Vec<KvBlockId>) {
        let mut cur = &self.root;
        let mut blocks = Vec::new();
        for chunk in tokens.chunks_exact(self.block_size) {
            if let Some(child) = cur.children.get(chunk) {
                if let Some(bid) = child.block_id {
                    blocks.push(bid);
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
    fn paged_kv_and_radix_prefix_cache_share_system_prompt_blocks() {
        let mut cache = PagedKvCache::new(8, 2, 4);
        let mut table = Vec::new();
        for t in 0..4 {
            let v = vec![t as f32; 4];
            cache.append_token(&mut table, &v, &v).unwrap();
        }
        assert_eq!(table.len(), 2);

        let mut radix = RadixPrefixCache::new(2);
        radix.insert_prefix(&[10, 20, 30, 40], &table);

        let (matched, reused) = radix.match_prefix(&[10, 20, 30, 40, 99]);
        assert_eq!(matched, 4);
        assert_eq!(reused, table);
        assert_eq!(radix.prefix_hits, 1);
    }
}
