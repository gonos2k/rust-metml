//! Zero-copy strided `Tensor<S>` with compile-time phantom typestate safety.

use crate::state::{Finite, MaskSafe, Normalized, NumericState, Unchecked};
use metml_core::{repro_sum_f32, AxiomError, AxiomResult, DType, MutabilityState, Philox4x32};
use metml_hal::{matmul_f32, matmul_f32_repro, rmsnorm_f32, silu_f32, softmax_row_f32};
use core::marker::PhantomData;
use std::sync::Arc;

/// Compute checked element count ensuring `numel * size_of::<f32>() <= isize::MAX`.
#[inline]
pub fn checked_numel(shape: &[usize]) -> AxiomResult<usize> {
    let n = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            AxiomError::InvalidArgument(format!("tensor shape {shape:?} overflows usize"))
        })?;
    if n > (isize::MAX as usize) / core::mem::size_of::<f32>() {
        return Err(AxiomError::InvalidArgument(format!(
            "tensor shape {shape:?} ({n} f32 elements) exceeds isize::MAX byte limit"
        )));
    }
    Ok(n)
}

/// Compute row-major contiguous strides for a shape.
pub fn compute_contiguous_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1].saturating_mul(shape[i + 1].max(1));
    }
    strides
}

/// Zero-copy strided multi-dimensional tensor parameterized by phantom `NumericState`.
#[derive(Debug, Clone)]
pub struct Tensor<S: NumericState = Finite> {
    storage: Arc<Vec<f32>>,
    offset: usize,
    shape: Vec<usize>,
    strides: Vec<usize>,
    dtype: DType,
    mutability: MutabilityState,
    _state: PhantomData<S>,
}

impl<S: NumericState> Tensor<S> {
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    #[inline]
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    #[inline]
    pub fn mutability(&self) -> MutabilityState {
        self.mutability
    }

    pub fn with_mutability(mut self, mutability: MutabilityState) -> Self {
        self.mutability = mutability;
        self
    }

    /// True if elements are laid out contiguously in row-major order from `offset`.
    pub fn is_contiguous(&self) -> bool {
        let expected = compute_contiguous_strides(&self.shape);
        self.shape
            .iter()
            .zip(self.strides.iter().zip(expected.iter()))
            .all(|(&dim, (&s, &es))| dim <= 1 || s == es)
    }

    /// Borrow contiguous slice directly without copying when possible.
    pub fn as_contiguous_slice(&self) -> Option<&[f32]> {
        if self.is_contiguous() {
            let n = self.numel();
            Some(&self.storage[self.offset..self.offset + n])
        } else {
            None
        }
    }

    /// Materialize a row-major `Vec<f32>` honoring arbitrary strides & offset.
    pub fn to_vec_f32(&self) -> Vec<f32> {
        if let Some(s) = self.as_contiguous_slice() {
            return s.to_vec();
        }
        let n = self.numel();
        let mut out = Vec::with_capacity(n);
        if n == 0 {
            return out;
        }
        let mut idx = vec![0usize; self.rank()];
        for _ in 0..n {
            let mut flat = self.offset;
            for d in 0..self.rank() {
                flat += idx[d] * self.strides[d];
            }
            out.push(self.storage[flat]);
            for d in (0..self.rank()).rev() {
                idx[d] += 1;
                if idx[d] < self.shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        out
    }

    /// Materialize a contiguous tensor (zero-copy Arc clone if already contiguous).
    pub fn contiguous(&self) -> Tensor<S> {
        if self.is_contiguous() {
            return self.clone();
        }
        let data = self.to_vec_f32();
        let strides = compute_contiguous_strides(&self.shape);
        Tensor {
            storage: Arc::new(data),
            offset: 0,
            shape: self.shape.clone(),
            strides,
            dtype: self.dtype,
            mutability: self.mutability,
            _state: PhantomData,
        }
    }

    /// Zero-copy transpose of two axes (O(1), swaps shape & stride metadata and demotes row-dependent typestates).
    pub fn transpose(&self, dim0: usize, dim1: usize) -> AxiomResult<Tensor<S::ViewState>> {
        if dim0 >= self.rank() || dim1 >= self.rank() {
            return Err(AxiomError::InvalidArgument(format!(
                "transpose dims ({dim0}, {dim1}) out of bounds for rank {}",
                self.rank()
            )));
        }
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        shape.swap(dim0, dim1);
        strides.swap(dim0, dim1);
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            offset: self.offset,
            shape,
            strides,
            dtype: self.dtype,
            mutability: self.mutability,
            _state: PhantomData,
        })
    }

    /// Zero-copy slice along `axis` in range `[start, end)` (demotes row-dependent typestates).
    pub fn slice_axis(
        &self,
        axis: usize,
        start: usize,
        end: usize,
    ) -> AxiomResult<Tensor<S::ViewState>> {
        if axis >= self.rank() || start > end || end > self.shape[axis] {
            return Err(AxiomError::InvalidArgument(format!(
                "invalid slice [{start}..{end}) on axis {axis} for shape {:?}",
                self.shape
            )));
        }
        let mut shape = self.shape.clone();
        shape[axis] = end - start;
        let offset = if end == start {
            self.offset
        } else {
            self.offset + start * self.strides[axis]
        };
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            offset,
            shape,
            strides: self.strides.clone(),
            dtype: self.dtype,
            mutability: self.mutability,
            _state: PhantomData,
        })
    }

    /// Reshape (zero-copy when contiguous; demotes row-dependent typestates).
    pub fn reshape(&self, new_shape: Vec<usize>) -> AxiomResult<Tensor<S::ViewState>> {
        let new_numel = checked_numel(&new_shape)?;
        if new_numel != self.numel() {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![self.numel()],
                actual: vec![new_numel],
            });
        }
        if self.is_contiguous() {
            let strides = compute_contiguous_strides(&new_shape);
            Ok(Tensor {
                storage: Arc::clone(&self.storage),
                offset: self.offset,
                shape: new_shape,
                strides,
                dtype: self.dtype,
                mutability: self.mutability,
                _state: PhantomData,
            })
        } else {
            let data = self.to_vec_f32();
            let strides = compute_contiguous_strides(&new_shape);
            Ok(Tensor {
                storage: Arc::new(data),
                offset: 0,
                shape: new_shape,
                strides,
                dtype: self.dtype,
                mutability: self.mutability,
                _state: PhantomData,
            })
        }
    }

    /// Drop typestate proof back to `Unchecked` (O(1) zero-cost cast).
    pub fn into_unchecked(self) -> Tensor<Unchecked> {
        Tensor {
            storage: self.storage,
            offset: self.offset,
            shape: self.shape,
            strides: self.strides,
            dtype: self.dtype,
            mutability: self.mutability,
            _state: PhantomData,
        }
    }
}

// ---------------------------------------------------------------------------
// Unchecked -> Validated Typestate Transitions
// ---------------------------------------------------------------------------

impl Tensor<Unchecked> {
    /// Wrap raw external `Vec<f32>` as an `Unchecked` tensor requiring validation before safe ops.
    pub fn from_vec_unchecked(data: Vec<f32>, shape: Vec<usize>) -> AxiomResult<Self> {
        let numel = checked_numel(&shape)?;
        if data.len() != numel {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![numel],
                actual: vec![data.len()],
            });
        }
        let strides = compute_contiguous_strides(&shape);
        Ok(Self {
            storage: Arc::new(data),
            offset: 0,
            shape,
            strides,
            dtype: DType::F32,
            mutability: MutabilityState::Mutable,
            _state: PhantomData,
        })
    }

    /// Validate zero NaN and zero +/-Inf (zero-copy scan when contiguous), promoting to `Tensor<Finite>`.
    pub fn ensure_finite(self) -> AxiomResult<Tensor<Finite>> {
        if let Some(slice) = self.as_contiguous_slice() {
            for (idx, &v) in slice.iter().enumerate() {
                if !v.is_finite() {
                    return Err(AxiomError::NonFiniteDetected {
                        index: idx,
                        detail: format!("found {v} during ensure_finite()"),
                    });
                }
            }
        } else {
            let data = self.to_vec_f32();
            for (idx, &v) in data.iter().enumerate() {
                if !v.is_finite() {
                    return Err(AxiomError::NonFiniteDetected {
                        index: idx,
                        detail: format!("found {v} during ensure_finite()"),
                    });
                }
            }
        }
        Ok(Tensor {
            storage: self.storage,
            offset: self.offset,
            shape: self.shape,
            strides: self.strides,
            dtype: self.dtype,
            mutability: self.mutability,
            _state: PhantomData,
        })
    }

    /// Validate attention mask safety: only finite or `-inf`, with >= 1 finite per last-dim row.
    pub fn ensure_mask_safe(self) -> AxiomResult<Tensor<MaskSafe>> {
        if self.rank() == 0 {
            return Err(AxiomError::InvalidRank {
                expected: 1,
                actual: 0,
            });
        }
        let cols = *self.shape.last().unwrap();
        if cols == 0 {
            return Err(AxiomError::InvalidMask {
                row: 0,
                detail: "empty softmax dimension".to_string(),
            });
        }
        let check_rows = |slice: &[f32]| -> AxiomResult<()> {
            for (row_idx, row) in slice.chunks(cols).enumerate() {
                let mut has_finite = false;
                for (c, &v) in row.iter().enumerate() {
                    if v.is_nan() || (v.is_infinite() && v.is_sign_positive()) {
                        return Err(AxiomError::InvalidMask {
                            row: row_idx,
                            detail: format!("forbidden value {v} at col {c}"),
                        });
                    }
                    if v.is_finite() {
                        has_finite = true;
                    }
                }
                if !has_finite {
                    return Err(AxiomError::InvalidMask {
                        row: row_idx,
                        detail: "all-masked (-inf) row would produce NaN softmax".to_string(),
                    });
                }
            }
            Ok(())
        };

        if let Some(slice) = self.as_contiguous_slice() {
            check_rows(slice)?;
        } else {
            let data = self.to_vec_f32();
            check_rows(&data)?;
        }

        Ok(Tensor {
            storage: self.storage,
            offset: self.offset,
            shape: self.shape,
            strides: self.strides,
            dtype: self.dtype,
            mutability: self.mutability,
            _state: PhantomData,
        })
    }
}

// ---------------------------------------------------------------------------
// Finite Tensor Constructors & Guaranteed-Finite Arithmetic
// ---------------------------------------------------------------------------

impl Tensor<Finite> {
    /// Construct a `Tensor<Finite>` after validating every element.
    pub fn from_vec(data: Vec<f32>, shape: Vec<usize>) -> AxiomResult<Self> {
        Tensor::<Unchecked>::from_vec_unchecked(data, shape)?.ensure_finite()
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        let numel = checked_numel(&shape).expect("Tensor::zeros shape overflow");
        let strides = compute_contiguous_strides(&shape);
        Self {
            storage: Arc::new(vec![0.0; numel]),
            offset: 0,
            shape,
            strides,
            dtype: DType::F32,
            mutability: MutabilityState::Mutable,
            _state: PhantomData,
        }
    }

    pub fn ones(shape: Vec<usize>) -> Self {
        let numel = checked_numel(&shape).expect("Tensor::ones shape overflow");
        let strides = compute_contiguous_strides(&shape);
        Self {
            storage: Arc::new(vec![1.0; numel]),
            offset: 0,
            shape,
            strides,
            dtype: DType::F32,
            mutability: MutabilityState::Mutable,
            _state: PhantomData,
        }
    }

    /// Fallible normal tensor constructor returning `Err` if `mean`/`std` or any sample is non-finite.
    pub fn try_randn(
        shape: Vec<usize>,
        mean: f32,
        std: f32,
        rng: &Philox4x32,
    ) -> AxiomResult<Self> {
        if !mean.is_finite() || !std.is_finite() || std < 0.0 {
            return Err(AxiomError::NonFiniteDetected {
                index: 0,
                detail: format!("try_randn invalid parameters mean={mean}, std={std}"),
            });
        }
        let numel = checked_numel(&shape)?;
        let mut data = vec![0.0f32; numel];
        rng.fill_normal_indexed(&mut data, mean, std);
        Tensor::<Unchecked>::from_vec_unchecked(data, shape)?.ensure_finite()
    }

    /// Deterministically generate `N(mean, std^2)` using `Philox4x32-10`, strictly enforcing `Finite` invariant.
    ///
    /// Panics if `mean` or `std` is non-finite or `std < 0.0`; saturates extreme tail overflow (`> f32::MAX`)
    /// to `[-f32::MAX, f32::MAX]` so the returned `Tensor<Finite>` can never contain `NaN` or `+/-Inf`.
    pub fn randn(shape: Vec<usize>, mean: f32, std: f32, rng: &Philox4x32) -> Self {
        assert!(
            mean.is_finite() && std.is_finite() && std >= 0.0,
            "Tensor::<Finite>::randn requires finite mean and finite std >= 0.0 (got mean={mean}, std={std})"
        );
        let numel = checked_numel(&shape).expect("Tensor::randn shape overflow");
        let mut data = vec![0.0f32; numel];
        rng.fill_normal_indexed(&mut data, mean, std);
        for v in &mut data {
            debug_assert!(!v.is_nan());
            if !v.is_finite() {
                *v = if v.is_sign_negative() {
                    -f32::MAX
                } else {
                    f32::MAX
                };
            }
        }
        let strides = compute_contiguous_strides(&shape);
        Self {
            storage: Arc::new(data),
            offset: 0,
            shape,
            strides,
            dtype: DType::F32,
            mutability: MutabilityState::Mutable,
            _state: PhantomData,
        }
    }

    /// Mutate a single flattened element in place, enforcing both `MutabilityState::allows_write()` and finiteness.
    pub fn set_linear(&mut self, index: usize, value: f32) -> AxiomResult<()> {
        if !self.mutability.allows_write() {
            return Err(AxiomError::ImmutableMutation(self.mutability));
        }
        if !value.is_finite() {
            return Err(AxiomError::NonFiniteDetected {
                index,
                detail: format!("attempted to write non-finite value {value} into Tensor<Finite>"),
            });
        }
        let n = self.numel();
        if index >= n {
            return Err(AxiomError::InvalidArgument(format!(
                "linear index {index} out of bounds for numel {n}"
            )));
        }
        if !self.is_contiguous() || self.offset != 0 || self.storage.len() != n {
            let data = self.to_vec_f32();
            self.strides = compute_contiguous_strides(&self.shape);
            self.storage = Arc::new(data);
            self.offset = 0;
        }
        Arc::make_mut(&mut self.storage)[index] = value;
        Ok(())
    }

    /// Construct a guaranteed-valid lower-triangular causal attention mask (`0.0` allowed, `-inf` masked).
    pub fn causal_mask(seq_len: usize) -> AxiomResult<Tensor<MaskSafe>> {
        if seq_len == 0 {
            return Err(AxiomError::InvalidMask {
                row: 0,
                detail: "seq_len must be > 0".to_string(),
            });
        }
        let n = checked_numel(&[seq_len, seq_len])?;
        let mut data = vec![0.0f32; n];
        for i in 0..seq_len {
            for j in (i + 1)..seq_len {
                data[i * seq_len + j] = f32::NEG_INFINITY;
            }
        }
        Ok(Tensor {
            storage: Arc::new(data),
            offset: 0,
            shape: vec![seq_len, seq_len],
            strides: vec![seq_len, 1],
            dtype: DType::F32,
            mutability: MutabilityState::Immutable,
            _state: PhantomData,
        })
    }

    /// Add a `MaskSafe` additive mask to finite attention scores -> guaranteed `MaskSafe`!
    pub fn apply_additive_mask(&self, mask: &Tensor<MaskSafe>) -> AxiomResult<Tensor<MaskSafe>> {
        if self.shape != mask.shape {
            return Err(AxiomError::ShapeMismatch {
                expected: self.shape.clone(),
                actual: mask.shape.clone(),
            });
        }
        let a = self.to_vec_f32();
        let m = mask.to_vec_f32();
        let out: Vec<f32> = a
            .iter()
            .zip(m.iter())
            .map(|(&x, &mv)| {
                if mv == f32::NEG_INFINITY {
                    f32::NEG_INFINITY
                } else {
                    x + mv
                }
            })
            .collect();
        Tensor::<Unchecked>::from_vec_unchecked(out, self.shape.clone())?.ensure_mask_safe()
    }

    /// 2D Matrix multiplication dispatched to `metml-hal` AVX-512F / AVX2+FMA tiled multi-threaded GEMM.
    pub fn matmul(&self, rhs: &Tensor<Finite>) -> AxiomResult<Tensor<Finite>> {
        self.matmul_impl(rhs, false)
    }

    /// 2D Matrix multiplication using deterministic Double-Double dot products.
    pub fn matmul_repro(&self, rhs: &Tensor<Finite>) -> AxiomResult<Tensor<Finite>> {
        self.matmul_impl(rhs, true)
    }

    fn matmul_impl(&self, rhs: &Tensor<Finite>, repro: bool) -> AxiomResult<Tensor<Finite>> {
        if self.rank() != 2 || rhs.rank() != 2 {
            return Err(AxiomError::InvalidRank {
                expected: 2,
                actual: if self.rank() != 2 {
                    self.rank()
                } else {
                    rhs.rank()
                },
            });
        }
        let (m, k1) = (self.shape[0], self.shape[1]);
        let (k2, n) = (rhs.shape[0], rhs.shape[1]);
        if k1 != k2 {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![m, k1],
                actual: vec![k2, n],
            });
        }
        let mn = checked_numel(&[m, n])?;
        let a = self.contiguous();
        let b = rhs.contiguous();
        let mut c = vec![0.0f32; mn];
        if repro {
            matmul_f32_repro(
                a.as_contiguous_slice().unwrap(),
                b.as_contiguous_slice().unwrap(),
                &mut c,
                m,
                k1,
                n,
            );
        } else {
            matmul_f32(
                a.as_contiguous_slice().unwrap(),
                b.as_contiguous_slice().unwrap(),
                &mut c,
                m,
                k1,
                n,
            );
        }
        Tensor::<Unchecked>::from_vec_unchecked(c, vec![m, n])?.ensure_finite()
    }

    pub fn add(&self, rhs: &Tensor<Finite>) -> AxiomResult<Tensor<Finite>> {
        self.binary_op(rhs, |x, y| x + y)
    }

    pub fn sub(&self, rhs: &Tensor<Finite>) -> AxiomResult<Tensor<Finite>> {
        self.binary_op(rhs, |x, y| x - y)
    }

    pub fn mul(&self, rhs: &Tensor<Finite>) -> AxiomResult<Tensor<Finite>> {
        self.binary_op(rhs, |x, y| x * y)
    }

    pub fn scale(&self, s: f32) -> AxiomResult<Tensor<Finite>> {
        if !s.is_finite() {
            return Err(AxiomError::NonFiniteDetected {
                index: 0,
                detail: format!("non-finite scale factor {s}"),
            });
        }
        let data: Vec<f32> = self.to_vec_f32().into_iter().map(|v| v * s).collect();
        Tensor::<Unchecked>::from_vec_unchecked(data, self.shape.clone())?.ensure_finite()
    }

    fn binary_op(
        &self,
        rhs: &Tensor<Finite>,
        f: impl Fn(f32, f32) -> f32,
    ) -> AxiomResult<Tensor<Finite>> {
        if self.shape != rhs.shape {
            // Support simple last-dimension row broadcast `[M, N] + [N]`
            if self.rank() == 2 && rhs.rank() == 1 && self.shape[1] == rhs.shape[0] {
                let cols = self.shape[1];
                if cols == 0 {
                    return Tensor::<Unchecked>::from_vec_unchecked(Vec::new(), self.shape.clone())?
                        .ensure_finite();
                }
                let a = self.to_vec_f32();
                let b = rhs.to_vec_f32();
                let mut out = Vec::with_capacity(a.len());
                for row in a.chunks(cols) {
                    for (x, &y) in row.iter().zip(b.iter()) {
                        out.push(f(*x, y));
                    }
                }
                return Tensor::<Unchecked>::from_vec_unchecked(out, self.shape.clone())?
                    .ensure_finite();
            }
            return Err(AxiomError::ShapeMismatch {
                expected: self.shape.clone(),
                actual: rhs.shape.clone(),
            });
        }
        let a = self.to_vec_f32();
        let b = rhs.to_vec_f32();
        let out: Vec<f32> = a.iter().zip(b.iter()).map(|(&x, &y)| f(x, y)).collect();
        Tensor::<Unchecked>::from_vec_unchecked(out, self.shape.clone())?.ensure_finite()
    }

    /// RMSNorm over the last dimension.
    pub fn rmsnorm(&self, weight: &Tensor<Finite>, eps: f32) -> AxiomResult<Tensor<Finite>> {
        if self.rank() == 0
            || weight.rank() != 1
            || *self.shape.last().unwrap() != weight.shape[0]
            || weight.shape[0] == 0
        {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![*self.shape.last().unwrap_or(&0)],
                actual: weight.shape.clone(),
            });
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(AxiomError::InvalidArgument(format!(
                "rmsnorm eps must be finite and >= 0, got {eps}"
            )));
        }
        let cols = weight.shape[0];
        let x = self.to_vec_f32();
        let w = weight.to_vec_f32();
        let mut out = vec![0.0f32; x.len()];
        for (xr, or) in x.chunks(cols).zip(out.chunks_mut(cols)) {
            rmsnorm_f32(xr, &w, or, eps);
        }
        Tensor::<Unchecked>::from_vec_unchecked(out, self.shape.clone())?.ensure_finite()
    }

    /// SiLU activation.
    pub fn silu(&self) -> AxiomResult<Tensor<Finite>> {
        let x = self.to_vec_f32();
        let mut out = vec![0.0f32; x.len()];
        silu_f32(&x, &mut out);
        Tensor::<Unchecked>::from_vec_unchecked(out, self.shape.clone())?.ensure_finite()
    }

    /// Direct finite softmax over the last dimension -> `Tensor<Normalized>`.
    pub fn softmax_last_dim(&self) -> AxiomResult<Tensor<Normalized>> {
        let cols = *self.shape.last().ok_or(AxiomError::InvalidRank {
            expected: 1,
            actual: 0,
        })?;
        if cols == 0 {
            return Err(AxiomError::InvalidMask {
                row: 0,
                detail: "empty softmax dimension (cols == 0)".to_string(),
            });
        }
        let mask_safe = Tensor {
            storage: Arc::clone(&self.storage),
            offset: self.offset,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            dtype: self.dtype,
            mutability: self.mutability,
            _state: PhantomData::<MaskSafe>,
        };
        mask_safe.softmax_last_dim()
    }

    /// Deterministic Double-Double sum of all elements.
    pub fn sum_all_repro(&self) -> f32 {
        if let Some(slice) = self.as_contiguous_slice() {
            repro_sum_f32(slice)
        } else {
            let data = self.to_vec_f32();
            repro_sum_f32(&data)
        }
    }
}

// ---------------------------------------------------------------------------
// MaskSafe -> Normalized Transition
// ---------------------------------------------------------------------------

impl Tensor<MaskSafe> {
    /// Numerically stable softmax over the last dimension.
    /// Because `MaskSafe` guarantees >= 1 finite element per row, output is provably `Normalized` (zero NaN!).
    pub fn softmax_last_dim(&self) -> AxiomResult<Tensor<Normalized>> {
        let cols = *self.shape.last().ok_or(AxiomError::InvalidRank {
            expected: 1,
            actual: 0,
        })?;
        if cols == 0 {
            return Err(AxiomError::InvalidMask {
                row: 0,
                detail: "empty softmax dimension (cols == 0)".to_string(),
            });
        }
        let data = self.to_vec_f32();
        let mut out = vec![0.0f32; data.len()];
        for (xr, or) in data.chunks(cols).zip(out.chunks_mut(cols)) {
            softmax_row_f32(xr, or);
        }
        Ok(Tensor {
            storage: Arc::new(out),
            offset: 0,
            shape: self.shape.clone(),
            strides: compute_contiguous_strides(&self.shape),
            dtype: self.dtype,
            mutability: MutabilityState::Mutable,
            _state: PhantomData,
        })
    }
}

impl Tensor<Normalized> {
    /// Widening zero-cost cast: every `Normalized` probability tensor is guaranteed `Finite`.
    #[inline]
    pub fn into_finite(self) -> Tensor<Finite> {
        Tensor {
            storage: self.storage,
            offset: self.offset,
            shape: self.shape,
            strides: self.strides,
            dtype: self.dtype,
            mutability: self.mutability,
            _state: PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typestate_prevents_nan_and_proves_causal_softmax() {
        let bad = Tensor::<Unchecked>::from_vec_unchecked(vec![1.0, f32::NAN], vec![2]).unwrap();
        assert!(bad.ensure_finite().is_err());

        let scores = Tensor::<Finite>::from_vec(vec![1.0, 2.0, 0.5, 1.5], vec![2, 2]).unwrap();
        let mask = Tensor::<Finite>::causal_mask(2).unwrap();
        let masked = scores.apply_additive_mask(&mask).unwrap();
        let probs = masked.softmax_last_dim().unwrap();
        let pv = probs.to_vec_f32();
        assert!((pv[0] - 1.0).abs() < 1e-6);
        assert_eq!(pv[1], 0.0);
        assert!((pv[2] + pv[3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn zero_copy_transpose_and_slice_demote_masksafe_and_normalized() {
        let t =
            Tensor::<Finite>::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let tr = t.transpose(0, 1).unwrap();
        assert!(!tr.is_contiguous());
        assert_eq!(tr.shape(), &[3, 2]);
        assert_eq!(tr.to_vec_f32(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

        let sl = t.slice_axis(1, 1, 3).unwrap();
        assert_eq!(sl.shape(), &[2, 2]);
        assert_eq!(sl.to_vec_f32(), vec![2.0, 3.0, 5.0, 6.0]);

        // Adversarial C-TYP-03 regression: slicing or transposing `MaskSafe` demotes to `Tensor<Unchecked>`,
        // and re-validating an all-`-inf` sliced column MUST fail `ensure_mask_safe()`!
        let mask = Tensor::<Finite>::causal_mask(2).unwrap();
        let sliced_col1: Tensor<Unchecked> = mask.slice_axis(1, 1, 2).unwrap();
        assert!(sliced_col1.ensure_mask_safe().is_err());

        let reshaped_mask: Tensor<Unchecked> = mask.reshape(vec![4, 1]).unwrap();
        assert!(reshaped_mask.ensure_mask_safe().is_err());

        let pad_mask =
            Tensor::<Unchecked>::from_vec_unchecked(vec![0.0, f32::NEG_INFINITY, 0.0, f32::NEG_INFINITY], vec![2, 2])
                .unwrap()
                .ensure_mask_safe()
                .unwrap();
        let transposed_pad: Tensor<Unchecked> = pad_mask.transpose(0, 1).unwrap();
        assert!(transposed_pad.ensure_mask_safe().is_err());

        // Empty last-axis softmax must return clean `Err`, never `chunks(0)` panic!
        let empty = Tensor::<Finite>::zeros(vec![2, 0]);
        assert!(empty.softmax_last_dim().is_err());

        // `try_randn` rejects non-finite mean/std, and `randn` saturates extreme tail overflow to finite `f32::MAX`.
        let rng = Philox4x32::new(1, 0);
        assert!(Tensor::<Finite>::try_randn(vec![4], f32::NAN, 1.0, &rng).is_err());
        let extreme = Tensor::<Finite>::randn(vec![16], 0.0, 1.0e38, &rng);
        assert!(extreme.to_vec_f32().iter().all(|v| v.is_finite()));

        // `MutabilityState` blocks writes on frozen/immutable tensors
        let mut frozen =
            Tensor::<Finite>::ones(vec![4]).with_mutability(MutabilityState::FrozenParam);
        assert!(matches!(
            frozen.set_linear(0, 2.0),
            Err(AxiomError::ImmutableMutation(MutabilityState::FrozenParam))
        ));
    }
}
