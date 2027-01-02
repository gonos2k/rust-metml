//! Quantized linear projection supporting OCP FP8 E4M3 (full `[-448, 448]` dynamic range),
//! row-isolated OCP MXFP4, and row-isolated QLoRA NF4 weights.

use metml_core::{
    f32_to_fp8_e4m3, fp8_e4m3_to_f32, AxiomError, AxiomResult, MxFp4Block, Nf4Block,
};
use metml_hal::matmul_f32;
use metml_tensor::{checked_numel, Finite, Tensor};

/// Weight compression scheme for `QuantizedLinear`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantScheme {
    Fp8E4M3,
    MxFp4,
    Nf4,
}

#[derive(Debug, Clone)]
enum QuantStorage {
    Fp8 {
        row_scales: Vec<f32>,
        bytes: Vec<u8>,
    },
    MxFp4 {
        blocks_per_row: usize,
        blocks: Vec<MxFp4Block>,
    },
    Nf4 {
        blocks_per_row: usize,
        blocks: Vec<Nf4Block>,
    },
}

/// Weight-compressed linear layer (`y = x @ dequant(W)`) with row-isolated block quantization.
#[derive(Debug, Clone)]
pub struct QuantizedLinear {
    pub in_features: usize,
    pub out_features: usize,
    pub scheme: QuantScheme,
    storage: QuantStorage,
}

impl QuantizedLinear {
    /// Quantize a `[in_features, out_features]` FP32 weight matrix into `scheme`.
    ///
    /// Uses full OCP FP8 E4M3 normal dynamic range (`448.0`, per-row scale) and row-aligned
    /// 32-element blocks for `MxFp4` and `Nf4` so blocks never straddle row boundaries.
    pub fn from_fp32_weight(weight: &Tensor<Finite>, scheme: QuantScheme) -> AxiomResult<Self> {
        if weight.rank() != 2 {
            return Err(AxiomError::InvalidRank {
                expected: 2,
                actual: weight.rank(),
            });
        }
        let (in_features, out_features) = (weight.shape()[0], weight.shape()[1]);
        if in_features == 0 || out_features == 0 {
            return Err(AxiomError::InvalidArgument(
                "QuantizedLinear requires non-zero in_features and out_features".to_string(),
            ));
        }
        let total = checked_numel(&[in_features, out_features])?;
        let vals = weight.to_vec_f32();
        let storage = match scheme {
            QuantScheme::Fp8E4M3 => {
                let mut row_scales = Vec::with_capacity(in_features);
                let mut bytes = Vec::with_capacity(total);
                for row in vals.chunks_exact(out_features) {
                    let absmax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let scale = if absmax == 0.0 { 1.0 } else { absmax / 448.0 };
                    let inv = 1.0 / scale;
                    row_scales.push(scale);
                    for &v in row {
                        bytes.push(f32_to_fp8_e4m3(v * inv));
                    }
                }
                QuantStorage::Fp8 { row_scales, bytes }
            }
            QuantScheme::MxFp4 => {
                let blocks_per_row = out_features.div_ceil(MxFp4Block::BLOCK_SIZE);
                let mut blocks = Vec::with_capacity(in_features * blocks_per_row);
                for row in vals.chunks_exact(out_features) {
                    for chunk in row.chunks(MxFp4Block::BLOCK_SIZE) {
                        blocks.push(MxFp4Block::quantize(chunk));
                    }
                }
                QuantStorage::MxFp4 {
                    blocks_per_row,
                    blocks,
                }
            }
            QuantScheme::Nf4 => {
                let blocks_per_row = out_features.div_ceil(Nf4Block::BLOCK_SIZE);
                let mut blocks = Vec::with_capacity(in_features * blocks_per_row);
                for row in vals.chunks_exact(out_features) {
                    for chunk in row.chunks(Nf4Block::BLOCK_SIZE) {
                        blocks.push(Nf4Block::quantize(chunk));
                    }
                }
                QuantStorage::Nf4 {
                    blocks_per_row,
                    blocks,
                }
            }
        };
        Ok(Self {
            in_features,
            out_features,
            scheme,
            storage,
        })
    }

    /// Compressed storage size in bytes.
    pub fn compressed_bytes(&self) -> usize {
        match &self.storage {
            QuantStorage::Fp8 { row_scales, bytes } => bytes.len() + row_scales.len() * 4,
            QuantStorage::MxFp4 { blocks, .. } => blocks.len() * 17,
            QuantStorage::Nf4 { blocks, .. } => blocks.len() * 18,
        }
    }

    /// Compression ratio relative to FP32 storage.
    pub fn compression_ratio(&self) -> f64 {
        let fp32_bytes = (self.in_features as f64) * (self.out_features as f64) * 4.0;
        fp32_bytes / (self.compressed_bytes().max(1) as f64)
    }

    /// Dequantize weights into `[in_features, out_features]` FP32 buffer.
    pub fn dequantize_weight(&self) -> Vec<f32> {
        let total = self.in_features * self.out_features;
        let mut w = Vec::with_capacity(total);
        match &self.storage {
            QuantStorage::Fp8 { row_scales, bytes } => {
                for (row_bytes, &scale) in
                    bytes.chunks_exact(self.out_features).zip(row_scales.iter())
                {
                    for &b in row_bytes {
                        w.push(fp8_e4m3_to_f32(b) * scale);
                    }
                }
            }
            QuantStorage::MxFp4 {
                blocks_per_row,
                blocks,
            } => {
                for row_blocks in blocks.chunks_exact(*blocks_per_row) {
                    let mut col = 0usize;
                    for blk in row_blocks {
                        let dec = blk.dequantize();
                        let take = (self.out_features - col).min(MxFp4Block::BLOCK_SIZE);
                        w.extend_from_slice(&dec[..take]);
                        col += take;
                    }
                }
            }
            QuantStorage::Nf4 {
                blocks_per_row,
                blocks,
            } => {
                for row_blocks in blocks.chunks_exact(*blocks_per_row) {
                    let mut col = 0usize;
                    for blk in row_blocks {
                        let dec = blk.dequantize();
                        let take = (self.out_features - col).min(Nf4Block::BLOCK_SIZE);
                        w.extend_from_slice(&dec[..take]);
                        col += take;
                    }
                }
            }
        }
        w
    }

    /// Forward pass `y[m, out_features] = x[m, in_features] @ dequant(W)`.
    pub fn forward(&self, x: &Tensor<Finite>) -> AxiomResult<Tensor<Finite>> {
        if x.rank() != 2 || x.shape()[1] != self.in_features {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![x.shape().first().copied().unwrap_or(0), self.in_features],
                actual: x.shape().to_vec(),
            });
        }
        let m = x.shape()[0];
        let out_numel = checked_numel(&[m, self.out_features])?;
        let xd = x.to_vec_f32();
        let w = self.dequantize_weight();
        let mut out = vec![0.0f32; out_numel];
        matmul_f32(&xd, &w, &mut out, m, self.in_features, self.out_features);
        Tensor::<Finite>::from_vec(out, vec![m, self.out_features])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metml_core::Philox4x32;

    #[test]
    fn quantized_linear_compresses_and_isolates_non_multiple_of_32_rows() {
        let rng = Philox4x32::new(99, 0);
        let x = Tensor::randn(vec![4, 64], 0.0, 0.5, &rng);
        let w = Tensor::randn(vec![64, 32], 0.0, 0.25, &rng.split(1));
        let ref_y = x.matmul(&w).unwrap().to_vec_f32();

        for (scheme, min_ratio, max_rmse) in [
            (QuantScheme::Fp8E4M3, 3.5, 0.035),
            (QuantScheme::MxFp4, 7.0, 0.22),
            (QuantScheme::Nf4, 6.8, 0.14),
        ] {
            let ql = QuantizedLinear::from_fp32_weight(&w, scheme).unwrap();
            assert!(
                ql.compression_ratio() >= min_ratio,
                "{scheme:?} ratio={}",
                ql.compression_ratio()
            );
            let qy = ql.forward(&x).unwrap().to_vec_f32();
            let rmse = (ref_y
                .iter()
                .zip(qy.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / ref_y.len() as f32)
                .sqrt();
            assert!(rmse < max_rmse, "{scheme:?} rmse={rmse}");
        }

        // Row isolation test when out_features (17) is not divisible by 32:
        // huge outlier in row 0 must NOT destroy quantization accuracy of row 1!
        let mut raw = vec![0.25f32; 2 * 17];
        raw[0] = 1000.0;
        let w_odd = Tensor::<Finite>::from_vec(raw, vec![2, 17]).unwrap();
        for scheme in [QuantScheme::Fp8E4M3, QuantScheme::MxFp4, QuantScheme::Nf4] {
            let ql = QuantizedLinear::from_fp32_weight(&w_odd, scheme).unwrap();
            let deq = ql.dequantize_weight();
            assert_eq!(deq.len(), 34);
            for &v in &deq[17..34] {
                assert!(
                    (v - 0.25).abs() < 0.05,
                    "{scheme:?} leaked row-0 outlier into row 1: got {v}"
                );
            }
        }
    }
}
