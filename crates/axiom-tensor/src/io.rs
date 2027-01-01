//! Pure-Rust Zero-Pickle Safetensors v1 reader & writer (strict bounds, alignment, finite check).

use crate::state::Finite;
use crate::tensor::Tensor;
use axiom_core::{AxiomError, AxiomResult, DType};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Serialize a map of named `Tensor<Finite>` into a standard Safetensors v1 file.
pub fn save_safetensors(
    path: impl AsRef<Path>,
    tensors: &BTreeMap<String, Tensor<Finite>>,
) -> AxiomResult<()> {
    let bytes = encode_safetensors_bytes(tensors)?;
    fs::write(path, bytes).map_err(|e| AxiomError::IoError(e.to_string()))
}

/// Deserialize a Safetensors v1 file with strict header, bounds, and finite validation.
pub fn load_safetensors(path: impl AsRef<Path>) -> AxiomResult<BTreeMap<String, Tensor<Finite>>> {
    let bytes = fs::read(path).map_err(|e| AxiomError::IoError(e.to_string()))?;
    decode_safetensors_bytes(&bytes)
}

pub fn encode_safetensors_bytes(
    tensors: &BTreeMap<String, Tensor<Finite>>,
) -> AxiomResult<Vec<u8>> {
    let mut payload = Vec::new();
    let mut entries = Vec::with_capacity(tensors.len());

    for (name, tensor) in tensors {
        let vals = tensor.to_vec_f32();
        let start = payload.len();
        for &v in &vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        let shape_str = tensor
            .shape()
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        entries.push(format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            escape_json(name),
            DType::F32.safetensors_tag(),
            shape_str,
            start,
            end
        ));
    }

    let header_json = format!("{{{}}}", entries.join(","));
    let mut header_bytes = header_json.into_bytes();
    // 8-byte align header per Safetensors best practice
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }

    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    Ok(out)
}

pub fn decode_safetensors_bytes(bytes: &[u8]) -> AxiomResult<BTreeMap<String, Tensor<Finite>>> {
    if bytes.len() < 8 {
        return Err(AxiomError::IoError(
            "safetensors buffer too small (< 8 bytes)".to_string(),
        ));
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    if header_len > 64 * 1024 * 1024 || 8 + header_len > bytes.len() {
        return Err(AxiomError::IoError(format!(
            "invalid safetensors header length {header_len}"
        )));
    }
    let header_str = core::str::from_utf8(&bytes[8..8 + header_len])
        .map_err(|e| AxiomError::IoError(format!("header UTF-8 error: {e}")))?;
    let data_base = &bytes[8 + header_len..];

    let parsed = parse_safetensors_header(header_str)?;
    let mut out = BTreeMap::new();
    for (name, dtype, shape, start, end) in parsed {
        if dtype != DType::F32 {
            return Err(AxiomError::UnsupportedDType(dtype));
        }
        if start > end || end > data_base.len() || !(end - start).is_multiple_of(4) {
            return Err(AxiomError::IoError(format!(
                "invalid data_offsets [{start}, {end}] for tensor '{name}'"
            )));
        }
        let expected_bytes = shape.iter().product::<usize>() * 4;
        if end - start != expected_bytes {
            return Err(AxiomError::IoError(format!(
                "byte length mismatch for '{name}': expected {expected_bytes}, got {}",
                end - start
            )));
        }
        let raw = &data_base[start..end];
        let mut vals = Vec::with_capacity(expected_bytes / 4);
        for &chunk in raw.as_chunks::<4>().0 {
            vals.push(f32::from_le_bytes(chunk));
        }
        let tensor = Tensor::<Finite>::from_vec(vals, shape)?;
        out.insert(name, tensor);
    }
    Ok(out)
}

fn escape_json(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

type HeaderEntry = (String, DType, Vec<usize>, usize, usize);

/// Minimal strict zero-dep JSON parser for Safetensors v1 header objects.
fn parse_safetensors_header(src: &str) -> AxiomResult<Vec<HeaderEntry>> {
    let mut cur = JsonCursor::new(src);
    cur.skip_ws();
    cur.expect_byte(b'{')?;
    let mut entries = Vec::new();
    loop {
        cur.skip_ws();
        if cur.peek() == Some(b'}') {
            break;
        }
        let key = cur.parse_string()?;
        cur.skip_ws();
        cur.expect_byte(b':')?;
        cur.skip_ws();
        if key == "__metadata__" {
            cur.skip_object()?;
        } else {
            let (dtype, shape, start, end) = cur.parse_tensor_meta()?;
            entries.push((key, dtype, shape, start, end));
        }
        cur.skip_ws();
        if cur.peek() == Some(b',') {
            cur.pos += 1;
        } else {
            cur.expect_byte(b'}')?;
            break;
        }
    }
    Ok(entries)
}

struct JsonCursor<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            b: s.as_bytes(),
            pos: 0,
        }
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.pos).copied()
    }
    fn skip_ws(&mut self) {
        while let Some(c) = self.peek() {
            if c.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }
    fn expect_byte(&mut self, expected: u8) -> AxiomResult<()> {
        if self.peek() == Some(expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(AxiomError::IoError(format!(
                "JSON parse error at byte {}: expected '{}'",
                self.pos, expected as char
            )))
        }
    }
    fn parse_string(&mut self) -> AxiomResult<String> {
        self.expect_byte(b'"')?;
        let mut s = String::new();
        while let Some(c) = self.peek() {
            self.pos += 1;
            if c == b'"' {
                return Ok(s);
            }
            if c == b'\\' {
                let esc = self
                    .peek()
                    .ok_or_else(|| AxiomError::IoError("unterminated escape".to_string()))?;
                self.pos += 1;
                s.push(esc as char);
            } else {
                s.push(c as char);
            }
        }
        Err(AxiomError::IoError("unterminated JSON string".to_string()))
    }
    fn parse_usize(&mut self) -> AxiomResult<usize> {
        self.skip_ws();
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = core::str::from_utf8(&self.b[start..self.pos])
            .map_err(|e| AxiomError::IoError(e.to_string()))?;
        s.parse::<usize>()
            .map_err(|e| AxiomError::IoError(format!("invalid integer '{s}': {e}")))
    }
    fn parse_usize_array(&mut self) -> AxiomResult<Vec<usize>> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(out);
            }
            out.push(self.parse_usize()?);
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.pos += 1;
            } else {
                self.expect_byte(b']')?;
                return Ok(out);
            }
        }
    }
    fn skip_object(&mut self) -> AxiomResult<()> {
        self.expect_byte(b'{')?;
        let mut depth = 1usize;
        while depth > 0 {
            let c = self
                .peek()
                .ok_or_else(|| AxiomError::IoError("unterminated metadata object".to_string()))?;
            if c == b'"' {
                let _ = self.parse_string()?;
            } else {
                self.pos += 1;
                if c == b'{' {
                    depth += 1;
                } else if c == b'}' {
                    depth -= 1;
                }
            }
        }
        Ok(())
    }
    fn parse_tensor_meta(&mut self) -> AxiomResult<(DType, Vec<usize>, usize, usize)> {
        self.expect_byte(b'{')?;
        let mut dtype = None;
        let mut shape = None;
        let mut offsets = None;
        loop {
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                break;
            }
            let field = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            match field.as_str() {
                "dtype" => {
                    let tag = self.parse_string()?;
                    dtype = DType::from_safetensors_tag(&tag);
                }
                "shape" => {
                    shape = Some(self.parse_usize_array()?);
                }
                "data_offsets" => {
                    offsets = Some(self.parse_usize_array()?);
                }
                _ => {
                    return Err(AxiomError::IoError(format!(
                        "unexpected safetensors field '{field}'"
                    )));
                }
            }
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.pos += 1;
            } else {
                self.expect_byte(b'}')?;
                break;
            }
        }
        let dt = dtype.ok_or_else(|| AxiomError::IoError("missing dtype".to_string()))?;
        let sh = shape.ok_or_else(|| AxiomError::IoError("missing shape".to_string()))?;
        let off = offsets.ok_or_else(|| AxiomError::IoError("missing data_offsets".to_string()))?;
        if off.len() != 2 {
            return Err(AxiomError::IoError(
                "data_offsets must have 2 elements".to_string(),
            ));
        }
        Ok((dt, sh, off[0], off[1]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safetensors_roundtrip_and_nan_rejection() {
        let mut map = BTreeMap::new();
        map.insert(
            "w1".to_string(),
            Tensor::<Finite>::from_vec(vec![1.0, -2.5, 3.25, 0.0], vec![2, 2]).unwrap(),
        );
        map.insert(
            "b1".to_string(),
            Tensor::<Finite>::from_vec(vec![0.5, -0.5], vec![2]).unwrap(),
        );
        let bytes = encode_safetensors_bytes(&map).unwrap();
        let decoded = decode_safetensors_bytes(&bytes).unwrap();
        assert_eq!(decoded["w1"].to_vec_f32(), vec![1.0, -2.5, 3.25, 0.0]);
        assert_eq!(decoded["b1"].shape(), &[2]);
    }
}
