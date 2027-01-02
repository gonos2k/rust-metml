//! Pure-Rust Byte-Level BPE Tokenizer (UTF-8 lossless, deterministic tie-breaking, zero deps).

use std::collections::BTreeMap;

/// Byte-level Byte-Pair Encoding tokenizer (`0..=255` base byte vocabulary + learned merges).
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    vocab: Vec<Vec<u8>>,
    merges: Vec<(usize, usize, usize)>,
}

impl BpeTokenizer {
    /// Train a deterministic byte-level BPE tokenizer up to `target_vocab_size` (>= 256).
    pub fn train(corpus: &str, target_vocab_size: usize) -> Self {
        let mut vocab: Vec<Vec<u8>> = (0u8..=255).map(|b| vec![b]).collect();
        let mut merges = Vec::new();
        let target = target_vocab_size.max(256);

        let mut tokens: Vec<usize> = corpus.as_bytes().iter().map(|&b| b as usize).collect();

        while vocab.len() < target && tokens.len() >= 2 {
            // BTreeMap ensures deterministic lexicographic tie-breaking across runs
            let mut counts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
            for pair in tokens.windows(2) {
                *counts.entry((pair[0], pair[1])).or_insert(0) += 1;
            }
            let best = counts
                .into_iter()
                .filter(|(_, c)| *c >= 2)
                .max_by(|(p1, c1), (p2, c2)| c1.cmp(c2).then_with(|| p2.cmp(p1)));

            let Some(((a, b), _)) = best else {
                break;
            };
            let new_id = vocab.len();
            let mut merged_bytes = vocab[a].clone();
            merged_bytes.extend_from_slice(&vocab[b]);
            vocab.push(merged_bytes);
            merges.push((a, b, new_id));

            tokens = apply_merge(&tokens, a, b, new_id);
        }

        Self { vocab, merges }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn num_merges(&self) -> usize {
        self.merges.len()
    }

    /// Encode arbitrary UTF-8 text into BPE token IDs (never produces `<unk>`).
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut tokens: Vec<usize> = text.as_bytes().iter().map(|&b| b as usize).collect();
        for &(a, b, new_id) in &self.merges {
            if tokens.len() < 2 {
                break;
            }
            tokens = apply_merge(&tokens, a, b, new_id);
        }
        tokens
    }

    /// Decode BPE token IDs back to UTF-8 text (lossy only for truncated partial codepoints).
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            if let Some(tok) = self.vocab.get(id) {
                bytes.extend_from_slice(tok);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Strict lossless UTF-8 decode rejecting out-of-vocabulary IDs or invalid UTF-8 byte streams.
    pub fn decode_strict(&self, ids: &[usize]) -> metml_core::AxiomResult<String> {
        let mut bytes = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            let tok = self.vocab.get(id).ok_or_else(|| {
                metml_core::AxiomError::InvalidArgument(format!(
                    "BPE token id {id} >= vocab_size {}",
                    self.vocab.len()
                ))
            })?;
            bytes.extend_from_slice(tok);
        }
        String::from_utf8(bytes).map_err(|e| {
            metml_core::AxiomError::InvalidArgument(format!("invalid UTF-8 BPE sequence: {e}"))
        })
    }
}

fn apply_merge(tokens: &[usize], a: usize, b: usize, new_id: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        if i + 1 < tokens.len() && tokens[i] == a && tokens[i + 1] == b {
            out.push(new_id);
            i += 2;
        } else {
            out.push(tokens[i]);
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpe_roundtrips_english_and_korean_with_compression() {
        let text = "KIM 기상예보 500hPa 지위고도 예측! KIM 기상예보 500hPa 지위고도 예측!";
        let tok = BpeTokenizer::train(text, 290);
        assert!(tok.num_merges() > 5);
        let ids = tok.encode(text);
        assert!(ids.len() < text.len());
        assert_eq!(tok.decode(&ids), text);
    }
}
