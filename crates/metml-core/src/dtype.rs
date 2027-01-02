//! DType definitions and bit-exact pure-Rust codecs for IEEE/OCP floats and sub-byte quantization.

use core::fmt;

/// Supported AxiomDL data types spanning scientific FP64 down to 1.58-bit/1-bit packed formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DType {
    F64 = 0,
    F32 = 1,
    F16 = 2,
    BF16 = 3,
    Fp8E4M3 = 4,
    Fp8E5M2 = 5,
    MxFp4 = 6,
    Nf4 = 7,
    I8 = 8,
    U8 = 9,
    I32 = 10,
    I64 = 11,
    Bool = 12,
    BitPacked1 = 13,
}

impl DType {
    /// Nominal bits per element (sub-byte formats report effective payload bits excluding shared scales).
    #[inline]
    pub const fn bit_width(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 64,
            Self::F32 | Self::I32 => 32,
            Self::F16 | Self::BF16 => 16,
            Self::Fp8E4M3 | Self::Fp8E5M2 | Self::I8 | Self::U8 | Self::Bool => 8,
            Self::MxFp4 | Self::Nf4 => 4,
            Self::BitPacked1 => 2, // 2 bits per ternary {-1, 0, +1} element
        }
    }

    /// Bytes per scalar element for byte-addressable types (`None` for block-packed sub-byte types).
    #[inline]
    pub const fn byte_size(self) -> Option<usize> {
        let bits = self.bit_width();
        if bits >= 8 && bits.is_multiple_of(8) {
            Some(bits / 8)
        } else {
            None
        }
    }

    /// Whether this dtype is a floating-point or quantized real representation.
    #[inline]
    pub const fn is_floating(self) -> bool {
        matches!(
            self,
            Self::F64
                | Self::F32
                | Self::F16
                | Self::BF16
                | Self::Fp8E4M3
                | Self::Fp8E5M2
                | Self::MxFp4
                | Self::Nf4
        )
    }

    /// Safetensors dtype tag string.
    #[inline]
    pub const fn safetensors_tag(self) -> &'static str {
        match self {
            Self::F64 => "F64",
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Fp8E4M3 => "F8_E4M3",
            Self::Fp8E5M2 => "F8_E5M2",
            Self::MxFp4 => "MXFP4",
            Self::Nf4 => "NF4",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::Bool => "BOOL",
            Self::BitPacked1 => "BIT1_TERNARY",
        }
    }

    /// Parse a Safetensors dtype tag.
    pub fn from_safetensors_tag(tag: &str) -> Option<Self> {
        match tag {
            "F64" => Some(Self::F64),
            "F32" => Some(Self::F32),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::BF16),
            "F8_E4M3" => Some(Self::Fp8E4M3),
            "F8_E5M2" => Some(Self::Fp8E5M2),
            "MXFP4" => Some(Self::MxFp4),
            "NF4" => Some(Self::Nf4),
            "I8" => Some(Self::I8),
            "U8" => Some(Self::U8),
            "I32" => Some(Self::I32),
            "I64" => Some(Self::I64),
            "BOOL" => Some(Self::Bool),
            "BIT1_TERNARY" => Some(Self::BitPacked1),
            _ => None,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.safetensors_tag())
    }
}

// ---------------------------------------------------------------------------
// BF16 Codec (Round-to-Nearest-Even)
// ---------------------------------------------------------------------------

/// Convert IEEE-754 `f32` to `BF16` (`u16`) with round-to-nearest-even (RNE).
#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xFF;
    let frac = bits & 0x007F_FFFF;
    if exp == 0xFF && frac != 0 {
        // Canonical quiet NaN
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF_u32 + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Convert `BF16` (`u16`) to `f32` (exact).
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

// ---------------------------------------------------------------------------
// IEEE-754 F16 (binary16) Codec
// ---------------------------------------------------------------------------

/// Convert `f32` to IEEE-754 binary16 (`u16`) with exact RNE and subnormal boundary handling.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        if frac != 0 {
            return sign | 0x7E00 | ((frac >> 13) as u16).max(1);
        }
        return sign | 0x7C00; // Inf
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // Overflow to Inf
    }
    // Smallest F16 subnormal is 2^-24; halfway point is 2^-25 (unbiased == -25, frac == 0 -> tie-to-even 0; frac > 0 -> 0x0001).
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        // Subnormal binary16 (evaluated in u64 so `shift == 24` at unbiased == -25 never overflows 32 bits;
        // carry to 0x0400 seamlessly transitions into minimum normal 2^-14).
        let mant = (frac | 0x0080_0000) as u64;
        let shift = ((-14 - unbiased) + 13) as u32; // in 14..=24
        let half = 1u64 << (shift - 1);
        let lsb = (mant >> shift) & 1;
        let rounded = (mant + half - 1 + lsb) >> shift;
        return sign | (rounded as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let lsb = (frac >> 13) & 1;
    let rounded_frac = frac + 0x0FFF + lsb;
    if (rounded_frac & 0x0080_0000) != 0 {
        // Mantissa carry into exponent
        let next_exp = (unbiased + 16) as u16;
        if next_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | (next_exp << 10);
    }
    sign | h_exp | ((rounded_frac >> 13) as u16)
}

/// Convert IEEE-754 binary16 (`u16`) to `f32` (exact).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: normalize
        let mut m = frac;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_frac = if frac != 0 {
            0x0040_0000 | (frac << 13)
        } else {
            0
        };
        return f32::from_bits(sign | 0x7F80_0000 | f_frac);
    }

    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (frac << 13))
}

// ---------------------------------------------------------------------------
// OCP FP8 Codecs: E4M3FN (max=448.0, no Inf) & E5M2 (max=57344.0, has Inf)
// ---------------------------------------------------------------------------

/// Convert `f32` to OCP FP8 E4M3FN (`u8`): `NaN`/`Inf` -> `sign | 0x7F` (`NaN`),
/// finite overflow saturates to `+/-448.0` (`sign | 0x7E`), exact RNE on subnormals & carry into normal `0x08`.
pub fn f32_to_fp8_e4m3(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    if v.is_nan() || v.is_infinite() {
        return sign | 0x7F; // OCP E4M3FN has no Inf encoding; non-finite values map to NaN (S.1111.111)
    }
    let abs_v = v.abs();
    if abs_v == 0.0 {
        return sign;
    }
    if abs_v >= 448.0 {
        return sign | 0x7E; // Saturate finite overflow to +/-448.0
    }

    let bits = abs_v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = bits & 0x007F_FFFF;

    // Smallest E4M3 subnormal is 2^-9; halfway threshold is 2^-10.
    if exp < -10 {
        return sign;
    }
    if exp < -6 {
        // Subnormal step = 2^-9; `q == 8` (0x08) carries directly into minimum normal `exp=1, mant=0` (2^-6).
        let q = (abs_v * 512.0).round_ties_even() as u8;
        return sign | q;
    }

    let biased = (exp + 7) as u8;
    let lsb = (frac >> 20) & 1;
    let rounded = frac + 0x0007_FFFF + lsb;
    let mant = rounded >> 20;
    if mant >= 8 {
        let next_exp = biased + 1;
        if next_exp > 15 {
            return sign | 0x7E;
        }
        if next_exp == 15 {
            return sign | (15 << 3);
        }
        sign | (next_exp << 3)
    } else {
        if biased == 15 && mant == 7 {
            return sign | 0x7E;
        }
        sign | (biased << 3) | (mant as u8)
    }
}

/// Convert OCP FP8 E4M3FN (`u8`) to `f32`.
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    if exp == 0 {
        return sign * (mant as f32) * (1.0 / 512.0);
    }
    let val = (1.0 + (mant as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7);
    sign * val
}

/// Convert `f32` to OCP FP8 E5M2 (`u8`) with exact subnormal threshold (`2^-17`) and carry into normal (`0x04`).
pub fn f32_to_fp8_e5m2(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    if v.is_nan() {
        return sign | 0x7F;
    }
    let abs_v = v.abs();
    if abs_v == 0.0 {
        return sign;
    }
    if abs_v.is_infinite() {
        return sign | 0x7C;
    }
    if abs_v >= 57344.0 {
        return sign | 0x7B; // Saturate finite values to max finite 57344.0 for training stability
    }

    let bits = abs_v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = bits & 0x007F_FFFF;

    // Smallest E5M2 subnormal is 2^-16; halfway threshold is 2^-17.
    if exp < -17 {
        return sign;
    }
    if exp < -14 {
        // `q == 4` (0x04) carries directly into minimum normal `exp=1, mant=0` (2^-14).
        let q = (abs_v * 65536.0).round_ties_even() as u8;
        return sign | q;
    }
    let biased = (exp + 15) as u8;
    let lsb = (frac >> 21) & 1;
    let rounded = frac + 0x000F_FFFF + lsb;
    let mant = rounded >> 21;
    if mant >= 4 {
        let next_exp = biased + 1;
        if next_exp >= 31 {
            return sign | 0x7B;
        }
        sign | (next_exp << 2)
    } else {
        sign | (biased << 2) | (mant as u8)
    }
}

/// Convert OCP FP8 E5M2 (`u8`) to `f32`.
pub fn fp8_e5m2_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 2) & 0x1F;
    let mant = b & 0x03;
    if exp == 31 {
        return if mant == 0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        };
    }
    if exp == 0 {
        return sign * (mant as f32) * (1.0 / 65536.0);
    }
    let val = (1.0 + (mant as f32) / 4.0) * 2.0f32.powi((exp as i32) - 15);
    sign * val
}

// ---------------------------------------------------------------------------
// OCP MXFP4 (Microscaling FP4 E2M1 + Shared E8M0 Block Exponent, block=32)
// ---------------------------------------------------------------------------

const FP4_E2M1_TABLE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// OCP MXFP4 block: 32 elements packed into 16 bytes + 1-byte E8M0 power-of-2 shared scale.
/// Effective storage: 4.25 bits/param (7.5x compression over FP32).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MxFp4Block {
    /// Shared E8M0 exponent (`scale = 2^(e8m0 - 127)`).
    pub scale_e8m0: u8,
    /// 32 4-bit nibbles (2 per byte: low nibble = even index, high nibble = odd index).
    pub packed: [u8; 16],
}

impl MxFp4Block {
    pub const BLOCK_SIZE: usize = 32;

    /// Quantize up to 32 `f32` values into one OCP MXFP4 block using RNE tie-to-even rounding.
    pub fn quantize(values: &[f32]) -> Self {
        let mut max_abs = 0.0f32;
        let mut has_nan = false;
        for &v in values.iter().take(Self::BLOCK_SIZE) {
            if v.is_nan() {
                has_nan = true;
            } else if v.is_finite() {
                max_abs = max_abs.max(v.abs());
            }
        }
        if has_nan {
            return Self {
                scale_e8m0: 0xFF, // OCP E8M0 NaN sentinel
                packed: [0u8; 16],
            };
        }
        // Choose power-of-2 scale so max_abs / scale <= 6.0
        let scale_exp = if max_abs <= 1e-30 {
            -126i32
        } else {
            ((max_abs / 6.0).log2().ceil() as i32).clamp(-126, 126)
        };
        let scale_e8m0 = (scale_exp + 127) as u8;
        let scale = 2.0f32.powi(scale_exp);

        let mut packed = [0u8; 16];
        for i in 0..Self::BLOCK_SIZE {
            let v = values.get(i).copied().unwrap_or(0.0);
            let scaled = if v.is_infinite() {
                v.signum() * 6.0
            } else {
                v / scale
            };
            let nib = encode_fp4_e2m1_rne(scaled);
            if i.is_multiple_of(2) {
                packed[i / 2] |= nib & 0x0F;
            } else {
                packed[i / 2] |= (nib & 0x0F) << 4;
            }
        }
        Self { scale_e8m0, packed }
    }

    /// Dequantize all 32 elements back to `f32`.
    pub fn dequantize(&self) -> [f32; Self::BLOCK_SIZE] {
        if self.scale_e8m0 == 0xFF {
            return [f32::NAN; Self::BLOCK_SIZE];
        }
        let scale = 2.0f32.powi((self.scale_e8m0 as i32) - 127);
        let mut out = [0.0f32; Self::BLOCK_SIZE];
        for (i, slot) in out.iter_mut().enumerate() {
            let byte = self.packed[i / 2];
            let nib = if i.is_multiple_of(2) {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            *slot = decode_fp4_e2m1(nib) * scale;
        }
        out
    }
}

/// OCP FP4 E2M1 encoder with strict Round-to-Nearest-Even (RNE) midpoint tie-breaking.
#[inline]
fn encode_fp4_e2m1_rne(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x08u8 } else { 0u8 };
    let a = x.abs();
    let mut best_idx = 0u8;
    let mut best_err = f32::INFINITY;
    for (idx, &cand) in FP4_E2M1_TABLE.iter().enumerate() {
        let err = (a - cand).abs();
        let idx_u8 = idx as u8;
        if err + 1e-7 < best_err
            || ((err - best_err).abs() <= 1e-7 && (idx_u8 & 1) == 0 && (best_idx & 1) == 1)
        {
            best_err = err;
            best_idx = idx_u8;
        }
    }
    sign | best_idx
}

#[inline]
fn decode_fp4_e2m1(nib: u8) -> f32 {
    let mag = FP4_E2M1_TABLE[(nib & 0x07) as usize];
    if (nib & 0x08) != 0 {
        -mag
    } else {
        mag
    }
}

// ---------------------------------------------------------------------------
// QLoRA NF4 (4-bit NormalFloat, block=32)
// ---------------------------------------------------------------------------

/// Information-theoretically optimal 16 quantization levels for N(0, 1) weights (Dettmers et al.).
const NF4_LEVELS: [f32; 16] = [
    -1.0,
    -0.6961928,
    -0.52507305,
    -0.394_917_5,
    -0.28444138,
    -0.18477343,
    -0.09105004,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.33791524,
    0.44070983,
    0.562617,
    0.72295684,
    1.0,
];

/// QLoRA NF4 quantized block of 32 weights with BF16 absmax scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nf4Block {
    pub absmax_bf16: u16,
    pub packed: [u8; 16],
}

impl Nf4Block {
    pub const BLOCK_SIZE: usize = 32;

    pub fn quantize(values: &[f32]) -> Self {
        let mut absmax = 0.0f32;
        for &v in values.iter().take(Self::BLOCK_SIZE) {
            if v.is_nan() {
                return Self {
                    absmax_bf16: f32_to_bf16(f32::NAN),
                    packed: [0u8; 16],
                };
            }
            if v.is_finite() {
                absmax = absmax.max(v.abs());
            }
        }
        let absmax_bf16 = f32_to_bf16(absmax);
        let scale = bf16_to_f32(absmax_bf16);
        let inv_scale = if scale > 0.0 && scale.is_finite() {
            1.0 / scale
        } else {
            0.0
        };

        let mut packed = [0u8; 16];
        for i in 0..Self::BLOCK_SIZE {
            let raw = values.get(i).copied().unwrap_or(0.0);
            let norm = if raw.is_infinite() {
                raw.signum()
            } else {
                (raw * inv_scale).clamp(-1.0, 1.0)
            };
            let mut best = 0u8;
            let mut best_err = f32::INFINITY;
            for (idx, &lvl) in NF4_LEVELS.iter().enumerate() {
                let err = (norm - lvl).abs();
                if err < best_err {
                    best_err = err;
                    best = idx as u8;
                }
            }
            if i.is_multiple_of(2) {
                packed[i / 2] |= best & 0x0F;
            } else {
                packed[i / 2] |= (best & 0x0F) << 4;
            }
        }
        Self {
            absmax_bf16,
            packed,
        }
    }

    pub fn dequantize(&self) -> [f32; Self::BLOCK_SIZE] {
        let scale = bf16_to_f32(self.absmax_bf16);
        if scale.is_nan() {
            return [f32::NAN; Self::BLOCK_SIZE];
        }
        let mut out = [0.0f32; Self::BLOCK_SIZE];
        for (i, slot) in out.iter_mut().enumerate() {
            let byte = self.packed[i / 2];
            let idx = if i.is_multiple_of(2) {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            *slot = NF4_LEVELS[idx as usize] * scale;
        }
        out
    }
}

// ---------------------------------------------------------------------------
// BitNet 1.58-bit Ternary Packing ({-1, 0, +1}, 4 trits per byte)
// ---------------------------------------------------------------------------

/// Absmean ternary quantization (`BitNet b1.58`): 4 ternary weights per byte + FP32 scale.
#[derive(Debug, Clone, PartialEq)]
pub struct BitPackedTernary {
    pub len: usize,
    pub scale: f32,
    pub packed: Vec<u8>,
}

impl BitPackedTernary {
    /// Quantize slice via absmean scaling `gamma = mean(|w|)` into `{-1, 0, +1}`.
    pub fn quantize(values: &[f32]) -> Self {
        let len = values.len();
        if len == 0 {
            return Self {
                len: 0,
                scale: 0.0,
                packed: Vec::new(),
            };
        }
        let mut sum_abs = 0.0f64;
        let mut finite_count = 0usize;
        for &v in values {
            if v.is_finite() {
                sum_abs += (v as f64).abs();
                finite_count += 1;
            }
        }
        let gamma = if finite_count > 0 {
            ((sum_abs / finite_count as f64) as f32).max(1e-8)
        } else {
            1.0
        };
        let mut packed = vec![0u8; len.div_ceil(4)];
        for (i, &v) in values.iter().enumerate() {
            let q = if v.is_nan() {
                0i8
            } else if v.is_infinite() {
                if v.is_sign_negative() {
                    -1
                } else {
                    1
                }
            } else {
                (v / gamma).round_ties_even().clamp(-1.0, 1.0) as i8
            };
            let code: u8 = match q {
                -1 => 0b00,
                0 => 0b01,
                _ => 0b10,
            };
            packed[i / 4] |= code << ((i % 4) * 2);
        }
        Self {
            len,
            scale: gamma,
            packed,
        }
    }

    pub fn dequantize(&self) -> Vec<f32> {
        let needed = self.len.div_ceil(4);
        assert!(
            self.packed.len() >= needed,
            "BitPackedTernary::dequantize packed buffer length {} < required {}",
            self.packed.len(),
            needed
        );
        let mut out = Vec::with_capacity(self.len);
        for i in 0..self.len {
            let code = (self.packed[i / 4] >> ((i % 4) * 2)) & 0b11;
            let q = match code {
                0b00 => -1.0f32,
                0b01 => 0.0f32,
                _ => 1.0f32,
            };
            out.push(q * self.scale);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_and_f16_roundtrip_and_subnormal_boundaries() {
        for &x in &[0.0f32, -0.0, 1.0, -3.5, 65504.0, 1e-4, -0.125] {
            let b = f32_to_bf16(x);
            let y = bf16_to_f32(b);
            assert!((x - y).abs() <= x.abs() * 0.01 + 1e-6);

            let h = f32_to_f16(x);
            let z = f16_to_f32(h);
            assert!((x - z).abs() <= x.abs() * 0.002 + 1e-4);
        }
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());

        // Adversarial RNE boundary tests at 2^-25 (halfway to smallest F16 subnormal 2^-24):
        let half_sub = 2.0f32.powi(-25);
        assert_eq!(f32_to_f16(half_sub), 0x0000); // exact tie-to-even -> 0
        let above_half_sub = f32::from_bits(half_sub.to_bits() + 1);
        assert_eq!(f32_to_f16(above_half_sub), 0x0001); // strictly above tie -> 2^-24!
    }

    #[test]
    fn fp8_e4m3_and_e5m2_subnormal_carry_and_inf_semantics() {
        for &x in &[0.0f32, 1.0, -1.5, 12.0, 448.0, -0.25] {
            let q = f32_to_fp8_e4m3(x);
            let r = fp8_e4m3_to_f32(q);
            assert!((x - r).abs() <= x.abs() * 0.125 + 1e-3, "e4m3 {x} -> {r}");
        }
        // Finite overflow saturates to 448.0; IEEE Inf maps to OCP E4M3FN NaN (0x7F / 0xFF)
        assert_eq!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(10000.0)), 448.0);
        assert!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(f32::INFINITY)).is_nan());
        assert!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(f32::NEG_INFINITY)).is_nan());

        // Adversarial carry from top subnormal into minimum normal (0x08 for E4M3, 0x04 for E5M2):
        let near_min_norm_e4m3 = 7.75f32 * 2.0f32.powi(-9);
        assert_eq!(f32_to_fp8_e4m3(near_min_norm_e4m3), 0x08);
        assert_eq!(fp8_e4m3_to_f32(0x08), 2.0f32.powi(-6));

        let near_min_norm_e5m2 = 3.75f32 * 2.0f32.powi(-16);
        assert_eq!(f32_to_fp8_e5m2(near_min_norm_e5m2), 0x04);
        assert_eq!(fp8_e5m2_to_f32(0x04), 2.0f32.powi(-14));

        // E5M2 dynamic range
        let q5 = f32_to_fp8_e5m2(1024.0);
        assert!((fp8_e5m2_to_f32(q5) - 1024.0).abs() < 1e-3);
    }

    #[test]
    fn mxfp4_rne_ties_and_nf4_ternary_blocks() {
        // Check RNE tie-to-even on FP4 E2M1 midpoints: 0.25->0.0(idx 0), 0.75->1.0(idx 2), 2.5->2.0(idx 4)
        assert_eq!(encode_fp4_e2m1_rne(0.25), 0);
        assert_eq!(encode_fp4_e2m1_rne(0.75), 2);
        assert_eq!(encode_fp4_e2m1_rne(1.25), 2);
        assert_eq!(encode_fp4_e2m1_rne(2.5), 4);
        assert_eq!(encode_fp4_e2m1_rne(5.0), 6);

        let mut vals = [0.0f32; 32];
        for (i, v) in vals.iter_mut().enumerate() {
            *v = (i as f32 - 16.0) * 0.15;
        }
        let mx = MxFp4Block::quantize(&vals);
        let mx_rec = mx.dequantize();
        let max_err_mx = vals
            .iter()
            .zip(mx_rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_mx < 0.6, "mxfp4 err={max_err_mx}");

        let nf = Nf4Block::quantize(&vals);
        let nf_rec = nf.dequantize();
        let max_err_nf = vals
            .iter()
            .zip(nf_rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_nf < 0.35, "nf4 err={max_err_nf}");

        let ter = BitPackedTernary::quantize(&vals);
        let ter_rec = ter.dequantize();
        assert_eq!(ter_rec.len(), 32);
    }

    #[test]
    #[should_panic(expected = "BitPackedTernary::dequantize packed buffer length")]
    fn adversarial_bitpacked_ternary_dequantize_rejects_short_buffer() {
        let forged = BitPackedTernary {
            len: usize::MAX,
            scale: 1.0,
            packed: Vec::new(),
        };
        let _ = forged.dequantize();
    }
}
