//! Sparse Tensor formats (`CooMatrix`, `CsrMatrix`) with O(nnz) LSD Radix-Sort COO -> CSR canonicalization.

use metml_core::{AxiomError, AxiomResult};

/// Coordinate-list (COO) sparse matrix representation (invariants enforced at construction).
#[derive(Debug, Clone, PartialEq)]
pub struct CooMatrix {
    nrows: usize,
    ncols: usize,
    rows: Vec<u32>,
    cols: Vec<u32>,
    values: Vec<f32>,
}

/// Compressed Sparse Row (CSR) canonical matrix (sorted by `(row, col)` with coalesced duplicates).
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    nrows: usize,
    ncols: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    values: Vec<f32>,
}

impl CooMatrix {
    pub fn new(
        nrows: usize,
        ncols: usize,
        rows: Vec<u32>,
        cols: Vec<u32>,
        values: Vec<f32>,
    ) -> AxiomResult<Self> {
        let max_supported_dim = (u32::MAX as usize).saturating_add(1);
        if nrows > max_supported_dim || ncols > max_supported_dim {
            return Err(AxiomError::InvalidArgument(format!(
                "COO dimensions ({nrows}, {ncols}) exceed 32-bit coordinate index space"
            )));
        }
        if rows.len() != cols.len() || rows.len() != values.len() {
            return Err(AxiomError::InvalidArgument(
                "COO rows, cols, values lengths must match".to_string(),
            ));
        }
        for (idx, (&r, (&c, &v))) in rows.iter().zip(cols.iter().zip(values.iter())).enumerate() {
            if (r as usize) >= nrows || (c as usize) >= ncols {
                return Err(AxiomError::InvalidArgument(format!(
                    "COO entry {idx} ({r}, {c}) out of bounds ({nrows}, {ncols})"
                )));
            }
            if !v.is_finite() {
                return Err(AxiomError::NonFiniteDetected {
                    index: idx,
                    detail: format!("non-finite sparse value {v}"),
                });
            }
        }
        Ok(Self {
            nrows,
            ncols,
            rows,
            cols,
            values,
        })
    }

    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn rows(&self) -> &[u32] {
        &self.rows
    }

    #[inline]
    pub fn cols(&self) -> &[u32] {
        &self.cols
    }

    #[inline]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Convert unsorted COO to canonical sorted CSR in O(nnz) time using 8-bit LSD Radix Sort
    /// on packed `(row << 32) | col` keys, coalescing duplicate coordinates by summation.
    pub fn to_csr_radix(&self) -> CsrMatrix {
        let nnz = self.values.len();
        let ptr_len = self.nrows.checked_add(1).expect("CSR nrows + 1 overflow");
        if nnz == 0 {
            return CsrMatrix {
                nrows: self.nrows,
                ncols: self.ncols,
                row_ptr: vec![0; ptr_len],
                col_idx: Vec::new(),
                values: Vec::new(),
            };
        }

        let mut max_row = 0u32;
        let mut max_col = 0u32;
        let mut items: Vec<(u64, f32)> = Vec::with_capacity(nnz);
        for (&r, (&c, &v)) in self
            .rows
            .iter()
            .zip(self.cols.iter().zip(self.values.iter()))
        {
            max_row = max_row.max(r);
            max_col = max_col.max(c);
            items.push((((r as u64) << 32) | (c as u64), v));
        }
        let mut scratch = vec![(0u64, 0.0f32); nnz];

        // Compute required radix byte passes directly from the true max `u32` indices (zero 64->32 truncation!).
        let col_bytes = needed_bytes_for_max_idx(max_col);
        let row_bytes = needed_bytes_for_max_idx(max_row);

        for pass in 0..col_bytes {
            radix_pass_byte(&items, &mut scratch, pass * 8);
            core::mem::swap(&mut items, &mut scratch);
        }
        for pass in 0..row_bytes {
            radix_pass_byte(&items, &mut scratch, 32 + pass * 8);
            core::mem::swap(&mut items, &mut scratch);
        }

        // Coalesce duplicate `(row, col)` entries and build `row_ptr`
        let mut row_ptr = vec![0usize; ptr_len];
        let mut col_idx = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);

        let mut i = 0;
        while i < items.len() {
            let key = items[i].0;
            let mut sum = items[i].1 as f64;
            i += 1;
            while i < items.len() && items[i].0 == key {
                sum += items[i].1 as f64;
                i += 1;
            }
            let val = sum as f32;
            if val != 0.0 {
                let r = (key >> 32) as usize;
                let c = (key & 0xFFFF_FFFF) as u32;
                row_ptr[r + 1] += 1;
                col_idx.push(c);
                values.push(val);
            }
        }
        for r in 0..self.nrows {
            row_ptr[r + 1] += row_ptr[r];
        }

        CsrMatrix {
            nrows: self.nrows,
            ncols: self.ncols,
            row_ptr,
            col_idx,
            values,
        }
    }
}

impl CsrMatrix {
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }

    #[inline]
    pub fn col_idx(&self) -> &[u32] {
        &self.col_idx
    }

    #[inline]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Sparse Matrix-Vector product `y = A * x`.
    pub fn spmv(&self, x: &[f32]) -> AxiomResult<Vec<f32>> {
        if x.len() != self.ncols {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![self.ncols],
                actual: vec![x.len()],
            });
        }
        let mut y = vec![0.0f32; self.nrows];
        for (r, y_slot) in y.iter_mut().enumerate() {
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            let mut acc = 0.0f64;
            for k in start..end {
                acc = (self.values[k] as f64).mul_add(x[self.col_idx[k] as usize] as f64, acc);
            }
            *y_slot = acc as f32;
        }
        Ok(y)
    }

    /// Sparse-Dense Matrix Multiplication `C[nrows, out_cols] = A_csr * B[ncols, out_cols]`.
    pub fn spmm(&self, b: &[f32], out_cols: usize) -> AxiomResult<Vec<f32>> {
        let expected_b = self.ncols.checked_mul(out_cols).ok_or_else(|| {
            AxiomError::InvalidArgument("spmm ncols * out_cols overflow".to_string())
        })?;
        if b.len() != expected_b {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![self.ncols, out_cols],
                actual: vec![b.len()],
            });
        }
        let out_len = self.nrows.checked_mul(out_cols).ok_or_else(|| {
            AxiomError::InvalidArgument("spmm nrows * out_cols overflow".to_string())
        })?;
        let mut c = vec![0.0f32; out_len];
        if out_cols == 0 {
            return Ok(c);
        }
        for r in 0..self.nrows {
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            let c_row = &mut c[r * out_cols..(r + 1) * out_cols];
            for k in start..end {
                let v = self.values[k];
                let col = self.col_idx[k] as usize;
                let b_row = &b[col * out_cols..(col + 1) * out_cols];
                for j in 0..out_cols {
                    c_row[j] = v.mul_add(b_row[j], c_row[j]);
                }
            }
        }
        Ok(c)
    }
}

#[inline]
fn needed_bytes_for_max_idx(max_idx: u32) -> usize {
    if max_idx == 0 {
        0
    } else if max_idx <= 0xFF {
        1
    } else if max_idx <= 0xFFFF {
        2
    } else if max_idx <= 0x00FF_FFFF {
        3
    } else {
        4
    }
}

fn radix_pass_byte(src: &[(u64, f32)], dst: &mut [(u64, f32)], shift: usize) {
    let mut counts = [0usize; 256];
    for &(k, _) in src {
        counts[((k >> shift) & 0xFF) as usize] += 1;
    }
    let mut offsets = [0usize; 256];
    let mut total = 0usize;
    for b in 0..256 {
        offsets[b] = total;
        total += counts[b];
    }
    for &item in src {
        let bucket = ((item.0 >> shift) & 0xFF) as usize;
        dst[offsets[bucket]] = item;
        offsets[bucket] += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radix_coo_to_csr_coalesces_and_handles_wide_64bit_ncols() {
        let coo = CooMatrix::new(
            3,
            3,
            vec![2, 0, 1, 0],
            vec![1, 2, 0, 2],
            vec![4.0, 1.5, 3.0, 0.5],
        )
        .unwrap();
        let csr = coo.to_csr_radix();
        assert_eq!(csr.nnz(), 3);
        let y = csr.spmv(&[10.0, 20.0, 30.0]).unwrap();
        assert_eq!(y, vec![60.0, 30.0, 80.0]);

        // Adversarial H-NUM-03 regression: `ncols = 1 << 32` (`u32::MAX as usize + 1`) previously
        // truncated `(1usize << 32) as u32 == 0` -> 1 byte pass, leaving columns >= 256 unsorted!
        #[cfg(target_pointer_width = "64")]
        {
            let wide_ncols = (u32::MAX as usize) + 1;
            let wide =
                CooMatrix::new(2, wide_ncols, vec![0, 0, 0], vec![70_000, 300, 12], vec![1.0, 2.0, 3.0])
                    .unwrap()
                    .to_csr_radix();
            assert_eq!(wide.col_idx(), &[12, 300, 70_000]);
            assert_eq!(wide.values(), &[3.0, 2.0, 1.0]);
        }

        // Adversarial [I-L15]: f64 intermediate coalescing preserves exact cancellation at f32::MAX
        // while genuine f32 overflow produces IEEE Inf rather than silently distorting to f32::MAX.
        let cancel = CooMatrix::new(
            1,
            1,
            vec![0, 0, 0],
            vec![0, 0, 0],
            vec![f32::MAX, f32::MAX, -f32::MAX],
        )
        .unwrap()
        .to_csr_radix();
        assert_eq!(cancel.values(), &[f32::MAX]);

        let genuine_overflow =
            CooMatrix::new(1, 1, vec![0, 0], vec![0, 0], vec![f32::MAX, f32::MAX])
                .unwrap()
                .to_csr_radix();
        assert_eq!(genuine_overflow.values(), &[f32::INFINITY]);
    }
}
