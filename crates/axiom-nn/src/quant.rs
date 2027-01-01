//! Quantized linear projection supporting OCP FP8 E4M3, OCP MXFP4, and QLoRA NF4 weights.

use axiom_core::{
    f32_to_fp8_e4m3, fp8_e4m3_to_f32, AxiomError, AxiomResult, MxFp4Block, Nf4Block,
};
use axiom_hal::matmul_f32;
use axiom_tensor::{Finite, Tensor};

/// Weight compression scheme for `QuantizedLinear`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantScheme {
    Fp8E4M3,
    MxFp4,
    Nf4,
}

#[derive(Debug, Clone)]
enum QuantStorage {
    Fp8 { scale: f32, bytes: Vec<u8> },
    MxFp4 { blocks: Vec<MxFp4Block> },
    Nf4 { blocks: Vec<Nf4Block> },
}

/// Weight-compressed linear layer (`y = x @ W^T`) with on-the-fly dequantization.
#[derive(Debug, Clone)]
pub struct QuantizedLinear {
    pub in_features: usize,
    pub out_features: usize,
    pub scheme: QuantScheme,
    storage: QuantStorage,
}

impl QuantizedLinear {
    /// Quantize a `[in_features, out_features]` FP32 weight matrix into `scheme`.
    pub fn from_fp32_weight(weight: &Tensor<Finite>, scheme: QuantScheme) -> AxiomResult<Self> {
        if weight.rank() != 2 {
            return Err(AxiomError::InvalidRank {
                expected: 2,
                actual: weight.rank(),
            });
        }
        let (in_features, out_features) = (weight.shape()[0], weight.shape()[1]);
        let vals = weight.to_vec_f32();
        let storage = match scheme {
            QuantScheme::Fp8E4M3 => {
                let absmax = vals.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-6);
                let scale = absmax / 224.0;
                let inv = 1.0 / scale;
                let bytes = vals.iter().map(|&v| f32_to_fp8_e4m3(v * inv)).collect();
                QuantStorage::Fp8 { scale, bytes }
            }
            QuantScheme::MxFp4 => {
                let blocks = vals
                    .chunks(MxFp4Block::BLOCK_SIZE)
                    .map(MxFp4Block::quantize)
                    .collect();
                QuantStorage::MxFp4 { blocks }
            }
            QuantScheme::Nf4 => {
                let blocks = vals
                    .chunks(Nf4Block::BLOCK_SIZE)
                    .map(Nf4Block::quantize)
                    .collect();
                QuantStorage::Nf4 { blocks }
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
            QuantStorage::Fp8 { bytes, .. } => bytes.len() + 4,
            QuantStorage::MxFp4 { blocks } => blocks.len() * 17,
            QuantStorage::Nf4 { blocks } => blocks.len() * 18,
        }
    }

    /// Compression ratio relative to FP32 storage.
    pub fn compression_ratio(&self) -> f64 {
        let fp32_bytes = (self.in_features * self.out_features * 4) as f64;
        fp32_bytes / (self.compressed_bytes().max(1) as f64)
    }

    /// Dequantize weights into `[in_features, out_features]` FP32 buffer.
    pub fn dequantize_weight(&self) -> Vec<f32> {
        let total = self.in_features * self.out_features;
        let mut w = Vec::with_capacity(total);
        match &self.storage {
            QuantStorage::Fp8 { scale, bytes } => {
                for &b in bytes {
                    w.push(fp8_e4m3_to_f32(b) * *scale);
                }
            }
            QuantStorage::MxFp4 { blocks } => {
                for blk in blocks {
                    let dec = blk.dequantize();
                    let rem = total - w.len();
                    w.extend_from_slice(&dec[..rem.min(MxFp4Block::BLOCK_SIZE)]);
                }
            }
            QuantStorage::Nf4 { blocks } => {
                for blk in blocks {
                    let dec = blk.dequantize();
                    let rem = total - w.len();
                    w.extend_from_slice(&dec[..rem.min(Nf4Block::BLOCK_SIZE)]);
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
        let xd = x.to_vec_f32();
        let w = self.dequantize_weight();
        let mut out = vec![0.0f32; m * self.out_features];
        matmul_f32(&xd, &w, &mut out, m, self.in_features, self.out_features);
        Tensor::<Finite>::from_vec(out, vec![m, self.out_features])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axiom_core::Philox4x32;

    #[test]
    fn quantized_linear_compresses_and_preserves_signal() {
        let rng = Philox4x32::new(99, 0);
        let x = Tensor::randn(vec![4, 64], 0.0, 0.5, &rng);
        let w = Tensor::randn(vec![64, 32], 0.0, 0.25, &rng.split(1));
        let ref_y = x.matmul(&w).unwrap().to_vec_f32();

        for (scheme, min_ratio, max_rmse) in [
            (QuantScheme::Fp8E4M3, 3.8, 0.06),
            (QuantScheme::MxFp4, 7.0, 0.22),
            (QuantScheme::Nf4, 6.8, 0.14),
        ] {
            let ql = QuantizedLinear::from_fp32_weight(&w, scheme).unwrap();
            assert!(ql.compression_ratio() >= min_ratio);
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
    }
}
