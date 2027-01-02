//! Pure-Rust Zero-Pickle Safetensors v1 reader & writer (strict bounds, disjoint offsets, UTF-8, finite check).

use crate::state::Finite;
use crate::tensor::{checked_numel, Tensor};
use metml_core::{AxiomError, AxiomResult, DType};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

/// Maximum total tensor payload bytes decoded in one Safetensors archive (512 MiB safety cap).
pub const MAX_SAFETENSORS_TOTAL_BYTES: usize = 512 * 1024 * 1024;

/// Serialize a map of named `Tensor<Finite>` into a standard Safetensors v1 file.
pub fn save_safetensors(
    path: impl AsRef<Path>,
    tensors: &BTreeMap<String, Tensor<Finite>>,
) -> AxiomResult<()> {
    let bytes = encode_safetensors_bytes(tensors)?;
    fs::write(path, bytes).map_err(|e| AxiomError::IoError(e.to_string()))
}

/// Deserialize a Safetensors v1 file with strict header, disjoint-offset, overflow, and finite validation.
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
        if name == "__metadata__" {
            return Err(AxiomError::InvalidArgument(
                "tensor name '__metadata__' is reserved in Safetensors v1".to_string(),
            ));
        }
        let vals = tensor.to_vec_f32();
        let start = payload.len();
        payload.reserve(vals.len().saturating_mul(4));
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
    let raw_header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    if raw_header_len > (64 * 1024 * 1024) {
        return Err(AxiomError::IoError(format!(
            "safetensors header length {raw_header_len} exceeds 64 MiB limit"
        )));
    }
    let header_len = raw_header_len as usize;
    let data_offset = 8usize
        .checked_add(header_len)
        .filter(|&off| off <= bytes.len())
        .ok_or_else(|| {
            AxiomError::IoError(format!(
                "invalid safetensors header length {header_len} for buffer of {} bytes",
                bytes.len()
            ))
        })?;

    let header_str = core::str::from_utf8(&bytes[8..data_offset])
        .map_err(|e| AxiomError::IoError(format!("header UTF-8 error: {e}")))?;
    let data_base = &bytes[data_offset..];

    let parsed = parse_safetensors_header(header_str)?;

    // Validate checked shapes, byte lengths, total memory budget, and non-overlapping `data_offsets`
    // BEFORE allocating any tensor payload vectors!
    let mut intervals: Vec<(usize, usize)> = Vec::with_capacity(parsed.len());
    let mut total_decoded_bytes = 0usize;

    for (name, dtype, shape, start, end) in &parsed {
        if *dtype != DType::F32 {
            return Err(AxiomError::UnsupportedDType(*dtype));
        }
        if *start > *end || *end > data_base.len() || !(*end - *start).is_multiple_of(4) {
            return Err(AxiomError::IoError(format!(
                "invalid data_offsets [{start}, {end}] for tensor '{name}'"
            )));
        }
        let numel = checked_numel(shape).map_err(|e| {
            AxiomError::IoError(format!("invalid shape {shape:?} for tensor '{name}': {e}"))
        })?;
        let expected_bytes = numel.checked_mul(4).ok_or_else(|| {
            AxiomError::IoError(format!("byte size overflow for tensor '{name}'"))
        })?;
        if *end - *start != expected_bytes {
            return Err(AxiomError::IoError(format!(
                "byte length mismatch for '{name}': expected {expected_bytes}, got {}",
                *end - *start
            )));
        }
        total_decoded_bytes = total_decoded_bytes
            .checked_add(expected_bytes)
            .filter(|&tot| tot <= MAX_SAFETENSORS_TOTAL_BYTES)
            .ok_or_else(|| {
                AxiomError::IoError(format!(
                    "safetensors total decoded bytes exceeds {MAX_SAFETENSORS_TOTAL_BYTES} cap"
                ))
            })?;
        if expected_bytes > 0 {
            intervals.push((*start, *end));
        }
    }

    intervals.sort_unstable_by_key(|&(s, _)| s);
    for w in intervals.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(AxiomError::IoError(format!(
                "overlapping safetensors data_offsets [{}, {}] and [{}, {}] are forbidden",
                w[0].0, w[0].1, w[1].0, w[1].1
            )));
        }
    }

    let mut out = BTreeMap::new();
    for (name, _dtype, shape, start, end) in parsed {
        let raw = &data_base[start..end];
        let mut vals = Vec::with_capacity(raw.len() / 4);
        for &chunk in raw.as_chunks::<4>().0 {
            vals.push(f32::from_le_bytes(chunk));
        }
        let tensor = Tensor::<Finite>::from_vec(vals, shape)?;
        out.insert(name, tensor);
    }
    Ok(out)
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

type HeaderEntry = (String, DType, Vec<usize>, usize, usize);

/// Strict zero-dep UTF-8 JSON parser for Safetensors v1 header objects.
fn parse_safetensors_header(src: &str) -> AxiomResult<Vec<HeaderEntry>> {
    let mut cur = JsonCursor::new(src);
    cur.skip_ws();
    cur.expect_byte(b'{')?;
    let mut entries = Vec::new();
    let mut seen_keys: HashSet<String> = HashSet::new();
    loop {
        cur.skip_ws();
        if cur.peek() == Some(b'}') {
            cur.pos += 1;
            break;
        }
        let key = cur.parse_string()?;
        if !seen_keys.insert(key.clone()) {
            return Err(AxiomError::IoError(format!(
                "duplicate safetensors header key '{key}'"
            )));
        }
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
            cur.skip_ws();
            if cur.peek() == Some(b'}') {
                return Err(AxiomError::IoError(
                    "trailing comma in safetensors header object".to_string(),
                ));
            }
        } else {
            cur.expect_byte(b'}')?;
            break;
        }
    }
    cur.skip_ws();
    if cur.pos != cur.b.len() {
        return Err(AxiomError::IoError(format!(
            "unexpected trailing bytes at offset {} after safetensors JSON header",
            cur.pos
        )));
    }
    Ok(entries)
}

struct JsonCursor<'a> {
    src: &'a str,
    b: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            b: src.as_bytes(),
            pos: 0,
        }
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.pos).copied()
    }
    fn skip_ws(&mut self) {
        while let Some(c) = self.peek() {
            if matches!(c, b' ' | b'\t' | b'\n' | b'\r') {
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
    fn parse_hex4(&mut self) -> AxiomResult<u16> {
        if self.pos + 4 > self.b.len() {
            return Err(AxiomError::IoError(
                "truncated \\uXXXX escape in JSON string".to_string(),
            ));
        }
        let hex_slice = &self.src[self.pos..self.pos + 4];
        self.pos += 4;
        u16::from_str_radix(hex_slice, 16)
            .map_err(|e| AxiomError::IoError(format!("invalid \\u{hex_slice} escape: {e}")))
    }
    fn parse_string(&mut self) -> AxiomResult<String> {
        self.expect_byte(b'"')?;
        let mut s = String::new();
        let mut chunk_start = self.pos;
        while self.pos < self.b.len() {
            let c = self.b[self.pos];
            if c == b'"' {
                s.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                return Ok(s);
            }
            if c < 0x20 {
                return Err(AxiomError::IoError(format!(
                    "unescaped control byte {c:#04x} in JSON string"
                )));
            }
            if c == b'\\' {
                s.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                let esc = self
                    .peek()
                    .ok_or_else(|| AxiomError::IoError("unterminated escape".to_string()))?;
                self.pos += 1;
                match esc {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'b' => s.push('\x08'),
                    b'f' => s.push('\x0C'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let ch = char::from_u32(code as u32).ok_or_else(|| {
                            AxiomError::IoError(format!(
                                "invalid Unicode scalar value \\u{code:04x}"
                            ))
                        })?;
                        s.push(ch);
                    }
                    other => {
                        return Err(AxiomError::IoError(format!(
                            "invalid JSON escape '\\{}'",
                            other as char
                        )));
                    }
                }
                chunk_start = self.pos;
            } else {
                // Advance cleanly across the full UTF-8 character (`self.src` is already valid UTF-8!)
                let ch = self.src[self.pos..].chars().next().unwrap();
                self.pos += ch.len_utf8();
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
        if self.pos == start {
            return Err(AxiomError::IoError(format!(
                "expected unsigned integer at byte {}",
                self.pos
            )));
        }
        let s = &self.src[start..self.pos];
        s.parse::<usize>()
            .map_err(|e| AxiomError::IoError(format!("invalid integer '{s}': {e}")))
    }
    fn parse_usize_array(&mut self) -> AxiomResult<Vec<usize>> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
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
                    if dtype.is_some() {
                        return Err(AxiomError::IoError("duplicate dtype field".to_string()));
                    }
                    let tag = self.parse_string()?;
                    dtype = Some(DType::from_safetensors_tag(&tag).ok_or_else(|| {
                        AxiomError::IoError(format!("unknown safetensors dtype '{tag}'"))
                    })?);
                }
                "shape" => {
                    if shape.is_some() {
                        return Err(AxiomError::IoError("duplicate shape field".to_string()));
                    }
                    shape = Some(self.parse_usize_array()?);
                }
                "data_offsets" => {
                    if offsets.is_some() {
                        return Err(AxiomError::IoError(
                            "duplicate data_offsets field".to_string(),
                        ));
                    }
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
        let off =
            offsets.ok_or_else(|| AxiomError::IoError("missing data_offsets".to_string()))?;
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

    fn pack_raw_safetensors(header_json: &str, payload: &[u8]) -> Vec<u8> {
        let hb = header_json.as_bytes();
        let mut out = Vec::with_capacity(8 + hb.len() + payload.len());
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(hb);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn safetensors_utf8_roundtrip_and_adversarial_overflow_overlap_rejection() {
        let mut map = BTreeMap::new();
        map.insert(
            "기온_850hPa\n\"layer\"".to_string(),
            Tensor::<Finite>::from_vec(vec![1.0, -2.5, 3.25, 0.0], vec![2, 2]).unwrap(),
        );
        map.insert(
            "b1".to_string(),
            Tensor::<Finite>::from_vec(vec![0.5, -0.5], vec![2]).unwrap(),
        );
        let bytes = encode_safetensors_bytes(&map).unwrap();
        let decoded = decode_safetensors_bytes(&bytes).unwrap();
        assert_eq!(
            decoded["기온_850hPa\n\"layer\""].to_vec_f32(),
            vec![1.0, -2.5, 3.25, 0.0]
        );
        assert_eq!(decoded["b1"].shape(), &[2]);

        // Adversarial C-IO-04 (1): Shape product * 4 integer overflow MUST be rejected cleanly!
        let overflow_hdr = format!(
            "{{\"evil\":{{\"dtype\":\"F32\",\"shape\":[{},4],\"data_offsets\":[0,0]}}}}",
            (usize::MAX / 4) + 1
        );
        assert!(decode_safetensors_bytes(&pack_raw_safetensors(&overflow_hdr, &[])).is_err());

        // Adversarial C-IO-04 (2): Overlapping `data_offsets` zip-bomb DoS MUST be rejected!
        let payload = [0u8; 8];
        let overlap_hdr = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        assert!(decode_safetensors_bytes(&pack_raw_safetensors(overlap_hdr, &payload)).is_err());

        // Adversarial C-IO-04 (3): Duplicate tensor key MUST be rejected!
        let dup_hdr = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#;
        assert!(decode_safetensors_bytes(&pack_raw_safetensors(dup_hdr, &payload)).is_err());
    }
}
