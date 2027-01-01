//! Sparse Tensor formats (`CooMatrix`, `CsrMatrix`) with O(nnz) LSD Radix-Sort COO -> CSR canonicalization.

use axiom_core::{AxiomError, AxiomResult};

/// Coordinate-list (COO) sparse matrix representation.
#[derive(Debug, Clone, PartialEq)]
pub struct CooMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub rows: Vec<u32>,
    pub cols: Vec<u32>,
    pub values: Vec<f32>,
}

/// Compressed Sparse Row (CSR) canonical matrix (sorted by `(row, col)` with coalesced duplicates).
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<u32>,
    pub values: Vec<f32>,
}

impl CooMatrix {
    pub fn new(
        nrows: usize,
        ncols: usize,
        rows: Vec<u32>,
        cols: Vec<u32>,
        values: Vec<f32>,
    ) -> AxiomResult<Self> {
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

    /// Convert unsorted COO to canonical sorted CSR in O(nnz) time using 8-bit LSD Radix Sort
    /// on packed `(row << 32) | col` keys, coalescing duplicate coordinates by summation.
    pub fn to_csr_radix(&self) -> CsrMatrix {
        let nnz = self.values.len();
        if nnz == 0 {
            return CsrMatrix {
                nrows: self.nrows,
                ncols: self.ncols,
                row_ptr: vec![0; self.nrows + 1],
                col_idx: Vec::new(),
                values: Vec::new(),
            };
        }

        // Pack 64-bit sortable key `(row, col)` + payload value
        let mut items: Vec<(u64, f32)> = self
            .rows
            .iter()
            .zip(self.cols.iter().zip(self.values.iter()))
            .map(|(&r, (&c, &v))| (((r as u64) << 32) | (c as u64), v))
            .collect();
        let mut scratch = vec![(0u64, 0.0f32); nnz];

        // Determine active byte passes needed for cols (low 32) and rows (high 32)
        let col_bytes = needed_bytes(self.ncols as u32);
        let row_bytes = needed_bytes(self.nrows as u32);

        for pass in 0..col_bytes {
            radix_pass_byte(&items, &mut scratch, pass * 8);
            core::mem::swap(&mut items, &mut scratch);
        }
        for pass in 0..row_bytes {
            radix_pass_byte(&items, &mut scratch, 32 + pass * 8);
            core::mem::swap(&mut items, &mut scratch);
        }

        // Coalesce duplicate `(row, col)` entries and build `row_ptr`
        let mut row_ptr = vec![0usize; self.nrows + 1];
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
            let v = sum as f32;
            if v != 0.0 {
                let r = (key >> 32) as usize;
                let c = (key & 0xFFFF_FFFF) as u32;
                row_ptr[r + 1] += 1;
                col_idx.push(c);
                values.push(v);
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
    pub fn nnz(&self) -> usize {
        self.values.len()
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
        for r in 0..self.nrows {
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            let mut acc = 0.0f32;
            for k in start..end {
                acc = self.values[k].mul_add(x[self.col_idx[k] as usize], acc);
            }
            y[r] = acc;
        }
        Ok(y)
    }

    /// Sparse-Dense Matrix Multiplication `C[nrows, out_cols] = A_csr * B[ncols, out_cols]`.
    pub fn spmm(&self, b: &[f32], out_cols: usize) -> AxiomResult<Vec<f32>> {
        if b.len() != self.ncols * out_cols {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![self.ncols, out_cols],
                actual: vec![b.len()],
            });
        }
        let mut c = vec![0.0f32; self.nrows * out_cols];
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

fn needed_bytes(max_dim: u32) -> usize {
    if max_dim <= 256 {
        1
    } else if max_dim <= 65_536 {
        2
    } else if max_dim <= 16_777_216 {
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
    fn radix_coo_to_csr_coalesces_and_computes_spmv() {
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
        // Row 0: col 2 -> 2.0; Row 1: col 0 -> 3.0; Row 2: col 1 -> 4.0
        let y = csr.spmv(&[10.0, 20.0, 30.0]).unwrap();
        assert_eq!(y, vec![60.0, 30.0, 80.0]);
    }
}
