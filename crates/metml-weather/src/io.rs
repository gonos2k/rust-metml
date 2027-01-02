//! Pure-Rust, zero-dependency meteorological standard binary codecs (`#![forbid(unsafe_code)]`):
//! - **NetCDF-3 Classic (`CDF\x01`)**: Standard Unidata XDR big-endian `.nc` reader & writer
//!   interoperable with `scipy.io.netcdf_file`, `netCDF4`, `xarray`, and `ncdump` — including
//!   de-interleaving of `NC_UNLIMITED` (`dim_len == 0`, `numrecs` records) time-series variables
//!   and strict signed 32-bit (`<= i32::MAX`) offset & remaining-byte allocation guards.
//! - **WMO FM-92 GRIB Edition 2 (`GRIB`..`7777`)**: Standard WMO-No. 306 octet layouts across
//!   Sections 0 (16B), 1 (21B), 3 (72B Template 3.40/3.0), 4 (34B Template 4.0),
//!   5 (21B Template 5.0 `(R, E, D)` Simple Packing & 12B Template 5.4 IEEE 32/64-bit),
//!   6 (6B+ Bit-Map `255` none / `0` explicit mask), 7 (Binary Data), and 8 (`"7777"`),
//!   interoperable with `eccodes`, `wgrib2`, and `cfgrib`.

use crate::grid::{gauss_legendre_quadrature, LatLonGrid};
use metml_core::{AxiomError, AxiomResult};
use std::fs;
use std::path::Path;

const NC_DIMENSION: u32 = 0x0000_000A;
const NC_VARIABLE: u32 = 0x0000_000B;
const NC_ATTRIBUTE: u32 = 0x0000_000C;
const NC_CHAR: u32 = 2;
const NC_FLOAT: u32 = 5;
const NC_DOUBLE: u32 = 6;

/// Upper bound on grid points decoded from an untrusted binary record (64M points = 512 MiB `f64`)
/// and cap on `bits_per_value == 0` constant-field expansion (4M points) to prevent OOM DoS.
const MAX_CODEC_ELEMENTS: usize = 64 * 1024 * 1024;
const MAX_ZERO_BPV_ELEMENTS: usize = 4 * 1024 * 1024;
const MAX_NC_HEADER_COUNT: usize = 65_536;

/// Named multi-dimensional `f64` variable inside a NetCDF-3 Classic dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct NetCdfVariable {
    pub name: String,
    pub dims: Vec<String>,
    pub units: Option<String>,
    pub data: Vec<f64>,
}

/// Self-describing in-memory representation of a NetCDF-3 Classic (`CDF\x01`) file.
#[derive(Debug, Clone, PartialEq)]
pub struct NetCdfDataset {
    /// Ordered `(dim_name, length)` table.
    pub dimensions: Vec<(String, usize)>,
    /// Global string attributes `(key, value)`.
    pub global_attrs: Vec<(String, String)>,
    /// Variables stored in row-major (`C` / CF-convention) order.
    pub variables: Vec<NetCdfVariable>,
}

impl NetCdfDataset {
    /// Construct a CF-convention meteorological lat-lon (or multi-channel) NetCDF-3 dataset.
    pub fn from_latlon_channels(
        grid: &LatLonGrid,
        var_name: &str,
        units: &str,
        channels: &[(&str, &[f64])],
    ) -> AxiomResult<Self> {
        if var_name.is_empty() || matches!(var_name, "lat" | "lon" | "channel") {
            return Err(AxiomError::InvalidArgument(format!(
                "NetCdfDataset variable name '{var_name}' is empty or collides with reserved coordinate dimension"
            )));
        }
        if channels.is_empty() {
            return Err(AxiomError::InvalidArgument(
                "NetCdfDataset requires at least one channel".to_string(),
            ));
        }
        let n_cells = grid.num_cells();
        for (cname, cdata) in channels {
            if cdata.len() != n_cells {
                return Err(AxiomError::InvalidArgument(format!(
                    "channel '{cname}' length {} != grid cells {n_cells}",
                    cdata.len()
                )));
            }
        }

        let rad_to_deg = 180.0 / core::f64::consts::PI;
        let lat_deg: Vec<f64> = grid.lat_rad.iter().map(|&r| r * rad_to_deg).collect();
        let lon_deg: Vec<f64> = grid.lon_rad.iter().map(|&r| r * rad_to_deg).collect();

        let mut dimensions = vec![
            ("lat".to_string(), grid.n_lat),
            ("lon".to_string(), grid.n_lon),
        ];
        let mut variables = vec![
            NetCdfVariable {
                name: "lat".to_string(),
                dims: vec!["lat".to_string()],
                units: Some("degrees_north".to_string()),
                data: lat_deg,
            },
            NetCdfVariable {
                name: "lon".to_string(),
                dims: vec!["lon".to_string()],
                units: Some("degrees_east".to_string()),
                data: lon_deg,
            },
        ];

        if channels.len() == 1 {
            variables.push(NetCdfVariable {
                name: var_name.to_string(),
                dims: vec!["lat".to_string(), "lon".to_string()],
                units: Some(units.to_string()),
                data: channels[0].1.to_vec(),
            });
        } else {
            let total = channels
                .len()
                .checked_mul(n_cells)
                .ok_or_else(|| AxiomError::InvalidArgument("NetCDF channel size overflow".to_string()))?;
            dimensions.insert(0, ("channel".to_string(), channels.len()));
            let mut stacked = Vec::with_capacity(total);
            for (_, cdata) in channels {
                stacked.extend_from_slice(cdata);
            }
            variables.push(NetCdfVariable {
                name: var_name.to_string(),
                dims: vec![
                    "channel".to_string(),
                    "lat".to_string(),
                    "lon".to_string(),
                ],
                units: Some(units.to_string()),
                data: stacked,
            });
        }

        Ok(Self {
            dimensions,
            global_attrs: vec![
                ("Conventions".to_string(), "CF-1.8".to_string()),
                (
                    "source".to_string(),
                    concat!(
                        "rust-metml (MetML v",
                        env!("CARGO_PKG_VERSION_MAJOR"),
                        ".",
                        env!("CARGO_PKG_VERSION_MINOR"),
                        ")"
                    )
                    .to_string(),
                ),
            ],
            variables,
        })
    }

    /// Look up a variable by name.
    pub fn variable(&self, name: &str) -> Option<&NetCdfVariable> {
        self.variables.iter().find(|v| v.name == name)
    }
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_be_bytes());
}

#[inline]
fn align4(n: usize) -> AxiomResult<usize> {
    let pad = (4 - (n % 4)) % 4;
    n.checked_add(pad)
        .ok_or_else(|| AxiomError::IoError("XDR 4-byte alignment overflow".to_string()))
}

fn to_nc_non_neg_u32(n: usize, ctx: &str) -> AxiomResult<u32> {
    if n > (i32::MAX as usize) {
        return Err(AxiomError::IoError(format!(
            "NetCDF-3 Classic {ctx} ({n}) exceeds signed 32-bit 2 GiB limit"
        )));
    }
    Ok(n as u32)
}

fn push_nc_bytes(buf: &mut Vec<u8>, bytes: &[u8]) -> AxiomResult<()> {
    push_u32(buf, to_nc_non_neg_u32(bytes.len(), "string/byte length")?);
    buf.extend_from_slice(bytes);
    let pad = (4 - (bytes.len() % 4)) % 4;
    for _ in 0..pad {
        buf.push(0);
    }
    Ok(())
}

fn push_attr_list(buf: &mut Vec<u8>, attrs: &[(String, String)]) -> AxiomResult<()> {
    if attrs.is_empty() {
        push_u32(buf, 0);
        push_u32(buf, 0);
        return Ok(());
    }
    push_u32(buf, NC_ATTRIBUTE);
    push_u32(buf, to_nc_non_neg_u32(attrs.len(), "attribute count")?);
    for (k, v) in attrs {
        push_nc_bytes(buf, k.as_bytes())?;
        push_u32(buf, NC_CHAR);
        push_nc_bytes(buf, v.as_bytes())?;
    }
    Ok(())
}

/// Encode a `NetCdfDataset` into standard Unidata NetCDF-3 Classic (`CDF\x01`) bytes.
pub fn encode_netcdf3_classic(ds: &NetCdfDataset) -> AxiomResult<Vec<u8>> {
    for (i, (dname, _)) in ds.dimensions.iter().enumerate() {
        if dname.is_empty() {
            return Err(AxiomError::InvalidArgument(
                "NetCDF dimension name must not be empty".to_string(),
            ));
        }
        if ds.dimensions[..i].iter().any(|(prev, _)| prev == dname) {
            return Err(AxiomError::InvalidArgument(format!(
                "duplicate NetCDF dimension name '{dname}'"
            )));
        }
    }
    for (i, var) in ds.variables.iter().enumerate() {
        if var.name.is_empty() {
            return Err(AxiomError::InvalidArgument(
                "NetCDF variable name must not be empty".to_string(),
            ));
        }
        if ds.variables[..i].iter().any(|prev| prev.name == var.name) {
            return Err(AxiomError::InvalidArgument(format!(
                "duplicate NetCDF variable name '{}'",
                var.name
            )));
        }
    }
    let mut dim_index = Vec::with_capacity(ds.variables.len());
    for var in &ds.variables {
        let mut ids = Vec::with_capacity(var.dims.len());
        let mut expected_len = 1usize;
        for dname in &var.dims {
            let Some((idx, &(_, dlen))) = ds
                .dimensions
                .iter()
                .enumerate()
                .find(|(_, (n, _))| n == dname)
            else {
                return Err(AxiomError::InvalidArgument(format!(
                    "variable '{}' references unknown dimension '{dname}'",
                    var.name
                )));
            };
            if dlen == 0 {
                return Err(AxiomError::InvalidArgument(format!(
                    "dimension '{dname}' must have explicit positive length when encoding NetCdfDataset"
                )));
            }
            ids.push(to_nc_non_neg_u32(idx, "dimension id")?);
            expected_len = expected_len.checked_mul(dlen).ok_or_else(|| {
                AxiomError::InvalidArgument(format!("variable '{}' shape overflow", var.name))
            })?;
        }
        if var.data.len() != expected_len {
            return Err(AxiomError::InvalidArgument(format!(
                "variable '{}' has {} elements, expected {expected_len}",
                var.name,
                var.data.len()
            )));
        }
        dim_index.push(ids);
    }

    let mut header = Vec::new();
    header.extend_from_slice(b"CDF\x01");
    push_u32(&mut header, 0); // numrecs = 0 (fixed-size non-record variables)

    // dim_list
    if ds.dimensions.is_empty() {
        push_u32(&mut header, 0);
        push_u32(&mut header, 0);
    } else {
        push_u32(&mut header, NC_DIMENSION);
        push_u32(
            &mut header,
            to_nc_non_neg_u32(ds.dimensions.len(), "dimension count")?,
        );
        for (name, len) in &ds.dimensions {
            push_nc_bytes(&mut header, name.as_bytes())?;
            push_u32(&mut header, to_nc_non_neg_u32(*len, "dimension length")?);
        }
    }

    // gatt_list
    push_attr_list(&mut header, &ds.global_attrs)?;

    // var_list (two-pass to patch exact `begin` 32-bit signed-non-negative file offsets)
    let mut begin_patch_positions = Vec::with_capacity(ds.variables.len());
    if ds.variables.is_empty() {
        push_u32(&mut header, 0);
        push_u32(&mut header, 0);
    } else {
        push_u32(&mut header, NC_VARIABLE);
        push_u32(
            &mut header,
            to_nc_non_neg_u32(ds.variables.len(), "variable count")?,
        );
        for (var, dim_ids) in ds.variables.iter().zip(dim_index.iter()) {
            push_nc_bytes(&mut header, var.name.as_bytes())?;
            push_u32(&mut header, to_nc_non_neg_u32(dim_ids.len(), "var rank")?);
            for &did in dim_ids {
                push_u32(&mut header, did);
            }
            let vattrs: Vec<(String, String)> = match &var.units {
                Some(u) => vec![("units".to_string(), u.clone())],
                None => Vec::new(),
            };
            push_attr_list(&mut header, &vattrs)?;
            push_u32(&mut header, NC_DOUBLE);
            let byte_size = var
                .data
                .len()
                .checked_mul(8)
                .ok_or_else(|| AxiomError::IoError("NetCDF variable byte size overflow".to_string()))?;
            let vsize = to_nc_non_neg_u32(byte_size, "vsize")?;
            push_u32(&mut header, vsize);
            begin_patch_positions.push(header.len());
            push_u32(&mut header, 0); // placeholder for `begin`
        }
    }

    let mut cur_offset = header.len();
    for (patch_pos, var) in begin_patch_positions.iter().zip(ds.variables.iter()) {
        let off_u32 = to_nc_non_neg_u32(cur_offset, "variable begin offset")?;
        header[*patch_pos..*patch_pos + 4].copy_from_slice(&off_u32.to_be_bytes());
        let var_bytes = var
            .data
            .len()
            .checked_mul(8)
            .ok_or_else(|| AxiomError::IoError("NetCDF variable byte size overflow".to_string()))?;
        cur_offset = cur_offset
            .checked_add(var_bytes)
            .ok_or_else(|| AxiomError::IoError("NetCDF file size overflow".to_string()))?;
        let _ = to_nc_non_neg_u32(cur_offset, "NetCDF total file length")?;
    }

    let mut out = Vec::with_capacity(cur_offset);
    out.extend_from_slice(&header);
    for var in &ds.variables {
        for &val in &var.data {
            out.extend_from_slice(&val.to_be_bytes());
        }
    }
    Ok(out)
}

struct XdrCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> XdrCursor<'a> {
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_exact(&mut self, n: usize) -> AxiomResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| AxiomError::IoError("XDR cursor offset overflow".to_string()))?;
        if end > self.bytes.len() {
            return Err(AxiomError::IoError(
                "unexpected EOF in binary meteorological stream".to_string(),
            ));
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u32(&mut self) -> AxiomResult<u32> {
        let b = self.read_exact(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_non_neg_usize(&mut self, ctx: &str) -> AxiomResult<usize> {
        let raw = self.read_u32()?;
        if raw > (i32::MAX as u32) {
            return Err(AxiomError::IoError(format!(
                "invalid negative XDR NON_NEG integer in {ctx}: 0x{raw:08x}"
            )));
        }
        Ok(raw as usize)
    }

    fn read_nc_bytes(&mut self) -> AxiomResult<&'a [u8]> {
        let len = self.read_non_neg_usize("nc_bytes")?;
        let padded = align4(len)?;
        if padded > self.remaining() {
            return Err(AxiomError::IoError(
                "NetCDF byte string exceeds remaining buffer".to_string(),
            ));
        }
        let block = self.read_exact(padded)?;
        Ok(&block[..len])
    }

    fn read_nc_string(&mut self) -> AxiomResult<String> {
        let b = self.read_nc_bytes()?;
        String::from_utf8(b.to_vec())
            .map_err(|_| AxiomError::IoError("invalid UTF-8 in NetCDF name".to_string()))
    }

    fn read_attr_list(&mut self) -> AxiomResult<Vec<(String, String)>> {
        let tag = self.read_u32()?;
        let count = self.read_non_neg_usize("attr_list count")?;
        if tag == 0 && count == 0 {
            return Ok(Vec::new());
        }
        if tag != NC_ATTRIBUTE || count > MAX_NC_HEADER_COUNT || count * 12 > self.remaining() {
            return Err(AxiomError::IoError(format!(
                "invalid NetCDF attribute list (tag=0x{tag:08x}, count={count})"
            )));
        }
        let mut attrs = Vec::with_capacity(count);
        for _ in 0..count {
            let name = self.read_nc_string()?;
            let nc_type = self.read_u32()?;
            if nc_type == NC_CHAR {
                let val = self.read_nc_string()?;
                attrs.push((name, val));
            } else {
                let nelems = self.read_non_neg_usize("attr nelems")?;
                let elem_bytes: usize = match nc_type {
                    1 | 2 => 1,
                    3 => 2,
                    4 | 5 => 4,
                    6 => 8,
                    _ => {
                        return Err(AxiomError::IoError(format!(
                            "unsupported NetCDF attribute type {nc_type}"
                        )))
                    }
                };
                let byte_len = nelems.checked_mul(elem_bytes).ok_or_else(|| {
                    AxiomError::IoError("NetCDF attribute byte length overflow".to_string())
                })?;
                let padded = align4(byte_len)?;
                let _ = self.read_exact(padded)?;
            }
        }
        Ok(attrs)
    }
}

struct ParsedVarHeader {
    name: String,
    dims: Vec<String>,
    units: Option<String>,
    nc_type: u32,
    is_record: bool,
    fixed_elems: usize,
    vsize_padded: usize,
    begin: usize,
}

/// Decode a standard Unidata NetCDF-3 Classic (`CDF\x01`) byte slice into a `NetCdfDataset`,
/// supporting both fixed variables and interleaved `NC_UNLIMITED` (`dim_len == 0`, `numrecs`) record variables.
pub fn decode_netcdf3_classic(bytes: &[u8]) -> AxiomResult<NetCdfDataset> {
    let mut cur = XdrCursor { bytes, pos: 0 };
    let magic = cur.read_exact(4)?;
    if magic != b"CDF\x01" {
        return Err(AxiomError::IoError(
            "missing NetCDF-3 Classic 'CDF\\x01' magic header".to_string(),
        ));
    }
    let numrecs_raw = cur.read_u32()?;
    if numrecs_raw == 0xFFFF_FFFF {
        return Err(AxiomError::IoError(
            "indeterminate streaming NetCDF numrecs (0xFFFFFFFF) is unsupported".to_string(),
        ));
    }
    if numrecs_raw > (i32::MAX as u32) {
        return Err(AxiomError::IoError(
            "invalid NetCDF numrecs > i32::MAX".to_string(),
        ));
    }
    let numrecs = numrecs_raw as usize;

    let dim_tag = cur.read_u32()?;
    let dim_count = cur.read_non_neg_usize("dim_list count")?;
    let mut dimensions = Vec::new();
    let mut unlim_dim_id: Option<usize> = None;
    if !(dim_tag == 0 && dim_count == 0) {
        if dim_tag != NC_DIMENSION
            || dim_count > MAX_NC_HEADER_COUNT
            || dim_count * 8 > cur.remaining()
        {
            return Err(AxiomError::IoError(
                "invalid NetCDF dimension list header".to_string(),
            ));
        }
        for idx in 0..dim_count {
            let dname = cur.read_nc_string()?;
            let dlen = cur.read_non_neg_usize("dim length")?;
            if dlen == 0 {
                if unlim_dim_id.is_some() {
                    return Err(AxiomError::IoError(
                        "NetCDF-3 Classic allows at most one UNLIMITED dimension".to_string(),
                    ));
                }
                unlim_dim_id = Some(idx);
                dimensions.push((dname, numrecs));
            } else {
                dimensions.push((dname, dlen));
            }
        }
    }

    let global_attrs = cur.read_attr_list()?;

    let var_tag = cur.read_u32()?;
    let var_count = cur.read_non_neg_usize("var_list count")?;
    let mut var_headers = Vec::new();
    if !(var_tag == 0 && var_count == 0) {
        if var_tag != NC_VARIABLE
            || var_count > MAX_NC_HEADER_COUNT
            || var_count * 20 > cur.remaining()
        {
            return Err(AxiomError::IoError(
                "invalid NetCDF variable list header".to_string(),
            ));
        }
        for _ in 0..var_count {
            let vname = cur.read_nc_string()?;
            let ndims = cur.read_non_neg_usize("var ndims")?;
            if ndims > 1024 || ndims * 4 > cur.remaining() {
                return Err(AxiomError::IoError("invalid NetCDF variable rank".to_string()));
            }
            let mut vdims = Vec::with_capacity(ndims);
            let mut is_record = false;
            let mut fixed_elems = 1usize;
            for axis in 0..ndims {
                let did = cur.read_non_neg_usize("var dimid")?;
                let Some((dn, dl)) = dimensions.get(did) else {
                    return Err(AxiomError::IoError(
                        "NetCDF variable dimension ID out of bounds".to_string(),
                    ));
                };
                vdims.push(dn.clone());
                if unlim_dim_id == Some(did) {
                    if axis != 0 {
                        return Err(AxiomError::IoError(
                            "NetCDF-3 UNLIMITED dimension must be the outermost (0th) axis"
                                .to_string(),
                        ));
                    }
                    is_record = true;
                } else {
                    fixed_elems = fixed_elems.checked_mul(*dl).ok_or_else(|| {
                        AxiomError::IoError("NetCDF variable element count overflow".to_string())
                    })?;
                }
            }
            let vattrs = cur.read_attr_list()?;
            let units = vattrs
                .into_iter()
                .find(|(k, _)| k == "units")
                .map(|(_, v)| v);
            let nc_type = cur.read_u32()?;
            let elem_bytes: usize = match nc_type {
                NC_FLOAT => 4,
                NC_DOUBLE => 8,
                _ => {
                    return Err(AxiomError::IoError(format!(
                        "unsupported NetCDF variable data type {nc_type}"
                    )))
                }
            };
            let _vsize_field = cur.read_non_neg_usize("var vsize")?;
            let begin = cur.read_non_neg_usize("var begin")?;
            let raw_rec_bytes = fixed_elems.checked_mul(elem_bytes).ok_or_else(|| {
                AxiomError::IoError("NetCDF record byte length overflow".to_string())
            })?;
            let vsize_padded = align4(raw_rec_bytes)?;

            var_headers.push(ParsedVarHeader {
                name: vname,
                dims: vdims,
                units,
                nc_type,
                is_record,
                fixed_elems,
                vsize_padded,
                begin,
            });
        }
    }

    // Total byte stride of one record slab across all interleaved record variables
    let num_rec_vars = var_headers.iter().filter(|v| v.is_record).count();
    let mut rec_slab_stride = 0usize;
    for vh in &var_headers {
        if vh.is_record {
            let contrib = if num_rec_vars == 1 {
                // Single record variable exception in NetCDF-3 spec (note: for f32/f64, already 4B aligned)
                let elem_b = if vh.nc_type == NC_DOUBLE { 8 } else { 4 };
                vh.fixed_elems * elem_b
            } else {
                vh.vsize_padded
            };
            rec_slab_stride = rec_slab_stride.checked_add(contrib).ok_or_else(|| {
                AxiomError::IoError("NetCDF record slab stride overflow".to_string())
            })?;
        }
    }

    let mut variables = Vec::with_capacity(var_headers.len());
    for vh in var_headers {
        let elem_bytes = if vh.nc_type == NC_DOUBLE { 8usize } else { 4usize };
        let total_elems = if vh.is_record {
            numrecs.checked_mul(vh.fixed_elems).ok_or_else(|| {
                AxiomError::IoError("NetCDF record variable element overflow".to_string())
            })?
        } else {
            vh.fixed_elems
        };
        if total_elems > MAX_CODEC_ELEMENTS {
            return Err(AxiomError::IoError(format!(
                "NetCDF variable '{}' element count {total_elems} exceeds safety cap",
                vh.name
            )));
        }

        if total_elems == 0 {
            variables.push(NetCdfVariable {
                name: vh.name,
                dims: vh.dims,
                units: vh.units,
                data: Vec::new(),
            });
            continue;
        }

        let chunk_bytes = vh.fixed_elems * elem_bytes;
        if vh.is_record {
            // Verify last record slice fits inside `bytes` BEFORE allocating `data`!
            let last_rec_off = (numrecs - 1)
                .checked_mul(rec_slab_stride)
                .and_then(|o| vh.begin.checked_add(o))
                .and_then(|s| s.checked_add(chunk_bytes))
                .ok_or_else(|| AxiomError::IoError("NetCDF record offset overflow".to_string()))?;
            if last_rec_off > bytes.len() {
                return Err(AxiomError::IoError(
                    "NetCDF record variable payload out of bounds".to_string(),
                ));
            }
            let mut data = Vec::with_capacity(total_elems);
            for r in 0..numrecs {
                let start = vh.begin + r * rec_slab_stride;
                let slice = &bytes[start..start + chunk_bytes];
                decode_nc_floats_into(slice, vh.nc_type, &mut data);
            }
            variables.push(NetCdfVariable {
                name: vh.name,
                dims: vh.dims,
                units: vh.units,
                data,
            });
        } else {
            let end = vh
                .begin
                .checked_add(chunk_bytes)
                .ok_or_else(|| AxiomError::IoError("NetCDF variable end overflow".to_string()))?;
            if end > bytes.len() {
                return Err(AxiomError::IoError(
                    "NetCDF fixed variable payload out of bounds".to_string(),
                ));
            }
            let mut data = Vec::with_capacity(total_elems);
            decode_nc_floats_into(&bytes[vh.begin..end], vh.nc_type, &mut data);
            variables.push(NetCdfVariable {
                name: vh.name,
                dims: vh.dims,
                units: vh.units,
                data,
            });
        }
    }

    Ok(NetCdfDataset {
        dimensions,
        global_attrs,
        variables,
    })
}

fn decode_nc_floats_into(slice: &[u8], nc_type: u32, dst: &mut Vec<f64>) {
    if nc_type == NC_DOUBLE {
        for &chunk in slice.as_chunks::<8>().0 {
            dst.push(f64::from_be_bytes(chunk));
        }
    } else {
        for &chunk in slice.as_chunks::<4>().0 {
            dst.push(f32::from_be_bytes(chunk) as f64);
        }
    }
}

/// Write a `NetCdfDataset` to disk as a standard `.nc` file.
pub fn write_netcdf3_file(path: impl AsRef<Path>, ds: &NetCdfDataset) -> AxiomResult<()> {
    let bytes = encode_netcdf3_classic(ds)?;
    fs::write(path, bytes).map_err(|e| AxiomError::IoError(e.to_string()))
}

/// Read a standard NetCDF-3 Classic `.nc` file from disk.
pub fn read_netcdf3_file(path: impl AsRef<Path>) -> AxiomResult<NetCdfDataset> {
    let bytes = fs::read(path).map_err(|e| AxiomError::IoError(e.to_string()))?;
    decode_netcdf3_classic(&bytes)
}

/// WMO FM-92 GRIB2 sign-magnitude 16-bit integer encoding (MSB = sign bit, bits 0..14 = magnitude).
#[inline]
fn encode_grib2_i16(val: i16) -> [u8; 2] {
    if val >= 0 {
        (val as u16).to_be_bytes()
    } else {
        let mag = (-(val as i32)).min(0x7FFF) as u16;
        (0x8000u16 | mag).to_be_bytes()
    }
}

#[inline]
fn decode_grib2_i16(bytes: [u8; 2]) -> i16 {
    let raw = u16::from_be_bytes(bytes);
    let mag = (raw & 0x7FFF) as i16;
    if (raw & 0x8000) != 0 {
        -mag
    } else {
        mag
    }
}

/// WMO FM-92 GRIB2 sign-magnitude 32-bit integer encoding (MSB = sign bit, bits 0..30 = magnitude).
#[inline]
fn encode_grib2_i32(val: i32) -> [u8; 4] {
    if val >= 0 {
        (val as u32).to_be_bytes()
    } else {
        let mag = (-(val as i64)).min(0x7FFF_FFFF) as u32;
        (0x8000_0000u32 | mag).to_be_bytes()
    }
}

/// Packing strategy for WMO FM-92 GRIB2 Section 5/7.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grib2Packing {
    /// Template 5.4: Exact IEEE-754 64-bit big-endian floating-point (0-ULP lossless).
    IeeeFloat64,
    /// Template 5.0: Standard WMO Simple Bit-Packing (`Y * 10^D = R + X * 2^E`, `1..=24` bits per grid point).
    SimplePacking { bits_per_value: u8 },
}

/// Metadata & payload of a WMO FM-92 GRIB Edition 2 meteorological grid message.
#[derive(Debug, Clone, PartialEq)]
pub struct Grib2Message {
    /// Originating centre ID (`40` = KMA / Seoul, `98` = ECMWF, `7` = NCEP).
    pub centre_id: u16,
    /// WMO Discipline (`0` = Meteorological products).
    pub discipline: u8,
    /// Parameter category (`3` = Mass, `0` = Temperature, `2` = Momentum).
    pub parameter_category: u8,
    /// Parameter number (`5` = Geopotential Height, `0` = Temperature).
    pub parameter_number: u8,
    /// Isobaric pressure level in Pascals (e.g. `50_000` for 500 hPa).
    pub pressure_level_pa: u32,
    /// Forecast lead time in hours.
    pub forecast_hour: u32,
    pub n_lat: usize,
    pub n_lon: usize,
    pub packing: Grib2Packing,
    pub values: Vec<f64>,
}

/// Encode a `Grib2Message` into a strict **WMO FM-92 GRIB Edition 2** binary record (`"GRIB"` .. `"7777"`)
/// matching official WMO-No. 306 section lengths and octet positions (`eccodes` / `wgrib2` / `cfgrib` compatible):
/// - Section 0: `16` octets
/// - Section 1: `21` octets (Identification)
/// - Section 3: `72` octets (Template `3.40` Gaussian Latitude/Longitude)
/// - Section 4: `34` octets (Template `4.0` Analysis/Forecast at Horizontal Isobaric Level)
/// - Section 5: `12` octets (Template `5.4` IEEE-754) or `21` octets (Template `5.0` `(R, E, D)` Simple Packing)
/// - Section 6: `6` octets (`255` = no bitmap)
/// - Section 7: `5 + payload` octets
/// - Section 8: `4` octets (`"7777"`)
pub fn encode_grib2_message(msg: &Grib2Message) -> AxiomResult<Vec<u8>> {
    if msg.n_lat == 0 || msg.n_lon == 0 {
        return Err(AxiomError::InvalidArgument(
            "GRIB2 n_lat and n_lon must be > 0".to_string(),
        ));
    }
    let n_pts = msg.n_lat.checked_mul(msg.n_lon).ok_or_else(|| {
        AxiomError::InvalidArgument("GRIB2 grid dimension product overflow".to_string())
    })?;
    if n_pts > (u32::MAX as usize) || msg.values.len() != n_pts {
        return Err(AxiomError::InvalidArgument(format!(
            "GRIB2 grid {}x{} expects {n_pts} values (<= u32::MAX), got {}",
            msg.n_lat,
            msg.n_lon,
            msg.values.len()
        )));
    }

    // Section 1: Identification (21 octets, WMO Octets 1..=21)
    let mut s1 = Vec::with_capacity(21);
    push_u32(&mut s1, 21); // 1-4: length
    s1.push(1); // 5: section 1
    s1.extend_from_slice(&msg.centre_id.to_be_bytes()); // 6-7: centre
    s1.extend_from_slice(&0u16.to_be_bytes()); // 8-9: sub-centre
    s1.extend_from_slice(&[28, 0, 1]); // 10: master table 28, 11: local 0, 12: start of forecast
    s1.extend_from_slice(&2027u16.to_be_bytes()); // 13-14: year
    s1.extend_from_slice(&[1, 1, 0, 0, 0, 0, 1]); // 15-19: M/D/H/m/s, 20: operational(0), 21: forecast(1)
    debug_assert_eq!(s1.len(), 21);

    // Section 3: Grid Definition — WMO Template 3.40 Gaussian Lat/Lon (72 octets, WMO Octets 1..=72)
    let (la1_udeg, la2_udeg) = if msg.n_lat >= 2 {
        let (sin_lat, _) = gauss_legendre_quadrature(msg.n_lat);
        let first_deg = sin_lat[0].asin().to_degrees();
        let last_deg = sin_lat[msg.n_lat - 1].asin().to_degrees();
        (
            (first_deg * 1.0e6).round() as i32,
            (last_deg * 1.0e6).round() as i32,
        )
    } else {
        (0i32, 0i32)
    };
    let di_udeg = ((360.0 / (msg.n_lon as f64)) * 1.0e6).round() as u32;
    let lo2_udeg = ((360.0 * ((msg.n_lon - 1) as f64) / (msg.n_lon as f64)) * 1.0e6).round() as u32;
    let n_parallels = (msg.n_lat / 2).max(1) as u32;

    let mut s3 = Vec::with_capacity(72);
    push_u32(&mut s3, 72); // 1-4: length = 72
    s3.push(3); // 5: section 3
    s3.push(0); // 6: source of grid definition (Code Table 3.1)
    push_u32(&mut s3, n_pts as u32); // 7-10: number of data points
    s3.extend_from_slice(&[0, 0]); // 11-12: optional list octets & interpretation
    s3.extend_from_slice(&40u16.to_be_bytes()); // 13-14: Template 3.40 (Gaussian Lat/Lon)
    s3.push(6); // 15: Earth spherical with radius 6,371,229.0 m
    s3.push(0); // 16: scale factor of radius
    push_u32(&mut s3, 0); // 17-20: scaled radius
    s3.push(0); // 21: scale factor major axis
    push_u32(&mut s3, 0); // 22-25: scaled major axis
    s3.push(0); // 26: scale factor minor axis
    push_u32(&mut s3, 0); // 27-30: scaled minor axis
    push_u32(&mut s3, msg.n_lon as u32); // 31-34: Ni (points along a parallel = n_lon)
    push_u32(&mut s3, msg.n_lat as u32); // 35-38: Nj (points along a meridian = n_lat)
    push_u32(&mut s3, 0); // 39-42: basic angle = 0 (10^-6 deg)
    push_u32(&mut s3, 0xFFFF_FFFF); // 43-46: subdivisions = missing
    s3.extend_from_slice(&encode_grib2_i32(la1_udeg)); // 47-50: La1
    push_u32(&mut s3, 0); // 51-54: Lo1 = 0 deg
    s3.push(0b0011_0000); // 55: resolution & component flags (48)
    s3.extend_from_slice(&encode_grib2_i32(la2_udeg)); // 56-59: La2
    push_u32(&mut s3, lo2_udeg); // 60-63: Lo2
    push_u32(&mut s3, di_udeg); // 64-67: Di
    push_u32(&mut s3, n_parallels); // 68-71: N (parallels between pole and equator)
    s3.push(0b0100_0000); // 72: scanning mode (+i/+lon, +j/+lat South->North)
    debug_assert_eq!(s3.len(), 72);

    // Section 4: Product Definition — WMO Template 4.0 (34 octets, WMO Octets 1..=34)
    let mut s4 = Vec::with_capacity(34);
    push_u32(&mut s4, 34); // 1-4: length = 34
    s4.push(4); // 5: section 4
    s4.extend_from_slice(&0u16.to_be_bytes()); // 6-7: coordinate values after template
    s4.extend_from_slice(&0u16.to_be_bytes()); // 8-9: Template 4.0
    s4.push(msg.parameter_category); // 10: parameter category
    s4.push(msg.parameter_number); // 11: parameter number
    s4.push(2); // 12: type of generating process (2 = Forecast)
    s4.push(0); // 13: background process
    s4.push(0); // 14: generating process id
    s4.extend_from_slice(&0u16.to_be_bytes()); // 15-16: cutoff hours
    s4.push(0); // 17: cutoff minutes
    s4.push(1); // 18: unit of time range (1 = Hour)
    push_u32(&mut s4, msg.forecast_hour); // 19-22: forecast time
    s4.push(100); // 23: first fixed surface type (100 = Isobaric surface in Pa)
    s4.push(0); // 24: scale factor of first fixed surface
    push_u32(&mut s4, msg.pressure_level_pa); // 25-28: scaled value of first fixed surface (Pa)
    s4.push(255); // 29: second fixed surface type (255 = Missing)
    s4.push(0); // 30: scale factor of second fixed surface
    push_u32(&mut s4, 0xFFFF_FFFF); // 31-34: scaled value of second fixed surface (Missing)
    debug_assert_eq!(s4.len(), 34);

    // Section 5 (Data Representation) & Section 7 (Binary Data)
    let mut s5 = Vec::new();
    let mut s7_payload = Vec::new();
    match msg.packing {
        Grib2Packing::IeeeFloat64 => {
            // WMO Template 5.4 (12 octets, WMO Octets 1..=12): precision code 2 = IEEE 64-bit
            push_u32(&mut s5, 12); // 1-4: length = 12
            s5.push(5); // 5: section 5
            push_u32(&mut s5, n_pts as u32); // 6-9: number of packed data points
            s5.extend_from_slice(&4u16.to_be_bytes()); // 10-11: Template 5.4
            s5.push(2); // 12: precision 2 = IEEE 64-bit big-endian
            debug_assert_eq!(s5.len(), 12);

            let bytes_len = n_pts.checked_mul(8).ok_or_else(|| {
                AxiomError::InvalidArgument("GRIB2 IEEE64 payload overflow".to_string())
            })?;
            s7_payload.reserve(bytes_len);
            for &v in &msg.values {
                s7_payload.extend_from_slice(&v.to_be_bytes());
            }
        }
        Grib2Packing::SimplePacking { bits_per_value } => {
            if !(1..=24).contains(&bits_per_value) {
                return Err(AxiomError::InvalidArgument(
                    "GRIB2 SimplePacking bits_per_value must be in 1..=24".to_string(),
                ));
            }
            if msg.values.iter().any(|v| !v.is_finite()) {
                return Err(AxiomError::InvalidArgument(
                    "GRIB2 SimplePacking without bitmap requires all grid values to be finite"
                        .to_string(),
                ));
            }
            let min_v = msg.values.iter().copied().fold(f64::INFINITY, f64::min);
            let max_v = msg.values.iter().copied().fold(f64::NEG_INFINITY, f64::max);

            // Ensure `ref_f32 as f64 <= min_v` so `v - R >= 0` for every grid point
            let mut ref_f32 = min_v as f32;
            if (ref_f32 as f64) > min_v && ref_f32.is_finite() {
                ref_f32 = f32::from_bits(if ref_f32 > 0.0 {
                    ref_f32.to_bits() - 1
                } else if ref_f32 == 0.0 {
                    (-0.0f32).to_bits() + 1
                } else {
                    ref_f32.to_bits() + 1
                });
            }
            let ref_v = ref_f32 as f64;
            let q_cap = (1u32 << bits_per_value) - 1;
            let span = (max_v - ref_v).max(0.0);
            let binary_scale_e: i16 = if span > 0.0 {
                (span / (q_cap as f64)).log2().ceil().clamp(-16_383.0, 16_383.0) as i16
            } else {
                0
            };
            let decimal_scale_d: i16 = 0;
            let step = 2.0_f64.powi(binary_scale_e as i32);

            // WMO Template 5.0 (21 octets, WMO Octets 1..=21): `Y * 10^D = R + X * 2^E`
            push_u32(&mut s5, 21); // 1-4: length = 21
            s5.push(5); // 5: section 5
            push_u32(&mut s5, n_pts as u32); // 6-9: number of packed values
            s5.extend_from_slice(&0u16.to_be_bytes()); // 10-11: Template 5.0
            s5.extend_from_slice(&ref_f32.to_be_bytes()); // 12-15: Reference value R (IEEE f32)
            s5.extend_from_slice(&encode_grib2_i16(binary_scale_e)); // 16-17: Binary scale factor E
            s5.extend_from_slice(&encode_grib2_i16(decimal_scale_d)); // 18-19: Decimal scale factor D
            s5.push(bits_per_value); // 20: number of bits per packed value
            s5.push(0); // 21: type of original field values (0 = Floating point)
            debug_assert_eq!(s5.len(), 21);

            let total_bits = n_pts.checked_mul(bits_per_value as usize).ok_or_else(|| {
                AxiomError::InvalidArgument("GRIB2 packed bit length overflow".to_string())
            })?;
            s7_payload.resize(total_bits.div_ceil(8), 0u8);
            let mut bit_cursor = 0usize;
            for &v in &msg.values {
                let q = if span > 0.0 {
                    (((v - ref_v) / step).round().clamp(0.0, q_cap as f64)) as u32
                } else {
                    0u32
                };
                for b in (0..bits_per_value).rev() {
                    if ((q >> b) & 1) != 0 {
                        s7_payload[bit_cursor / 8] |= 1 << (7 - (bit_cursor % 8));
                    }
                    bit_cursor += 1;
                }
            }
        }
    }

    // Section 6: Bit-Map Section (6 octets, 255 = no bitmap applies)
    let s6: [u8; 6] = [0, 0, 0, 6, 6, 255];

    // Section 7: Data Section
    let s7_len_usize = 5usize
        .checked_add(s7_payload.len())
        .ok_or_else(|| AxiomError::InvalidArgument("GRIB2 Section 7 length overflow".to_string()))?;
    let s7_len = u32::try_from(s7_len_usize).map_err(|_| {
        AxiomError::InvalidArgument("GRIB2 Section 7 exceeds 4 GiB".to_string())
    })?;
    let mut s7 = Vec::with_capacity(s7_len_usize);
    push_u32(&mut s7, s7_len);
    s7.push(7);
    s7.extend_from_slice(&s7_payload);

    // Section 0 (16 octets) + Sections 1..7 + Section 8 ("7777", 4 octets)
    let total_usize = 16 + s1.len() + s3.len() + s4.len() + s5.len() + s6.len() + s7.len() + 4;
    let total_len = total_usize as u64;
    let mut out = Vec::with_capacity(total_usize);
    out.extend_from_slice(b"GRIB");
    out.extend_from_slice(&[0, 0, msg.discipline, 2]);
    out.extend_from_slice(&total_len.to_be_bytes());
    out.extend_from_slice(&s1);
    out.extend_from_slice(&s3);
    out.extend_from_slice(&s4);
    out.extend_from_slice(&s5);
    out.extend_from_slice(&s6);
    out.extend_from_slice(&s7);
    out.extend_from_slice(b"7777");
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
enum DecodedSection5 {
    Ieee64 { n_packed: usize },
    Ieee32 { n_packed: usize },
    Simple {
        n_packed: usize,
        ref_f32: f32,
        binary_e: i16,
        decimal_d: i16,
        bpv: u8,
    },
}

/// Decode a standard **WMO FM-92 GRIB Edition 2** binary record (`"GRIB"` .. `"7777"`),
/// hardened against integer overflows, shift panics (`bpv > 24`), and forged-dimension OOM bombs.
pub fn decode_grib2_message(bytes: &[u8]) -> AxiomResult<Grib2Message> {
    if bytes.len() < 20 || &bytes[0..4] != b"GRIB" || &bytes[bytes.len() - 4..] != b"7777" {
        return Err(AxiomError::IoError(
            "invalid GRIB2 record framing ('GRIB' .. '7777')".to_string(),
        ));
    }
    if bytes[7] != 2 {
        return Err(AxiomError::IoError(format!(
            "unsupported GRIB edition {} (expected 2)",
            bytes[7]
        )));
    }
    let discipline = bytes[6];
    let declared_u64 = u64::from_be_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let Ok(declared_len) = usize::try_from(declared_u64) else {
        return Err(AxiomError::IoError(
            "GRIB2 Section 0 total length exceeds address space".to_string(),
        ));
    };
    if declared_len != bytes.len() {
        return Err(AxiomError::IoError(
            "GRIB2 Section 0 total length mismatch".to_string(),
        ));
    }

    let mut pos = 16usize;
    let mut centre_id = 0u16;
    let mut n_lat = 0usize;
    let mut n_lon = 0usize;
    let mut has_s3 = false;
    let mut parameter_category = 0u8;
    let mut parameter_number = 0u8;
    let mut pressure_level_pa = 0u32;
    let mut forecast_hour = 0u32;
    let mut packing = Grib2Packing::IeeeFloat64;
    let mut s5_state: Option<DecodedSection5> = None;
    let mut bitmap: Option<&[u8]> = None;
    let mut has_s6 = false;
    let mut values: Option<Vec<f64>> = None;

    while pos < bytes.len() {
        if bytes.len() - pos == 4 && &bytes[pos..pos + 4] == b"7777" {
            break;
        }
        if bytes.len() - pos < 5 {
            return Err(AxiomError::IoError(
                "truncated GRIB2 section header".to_string(),
            ));
        }
        let sec_len =
            u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                as usize;
        if sec_len < 5 || sec_len > bytes.len() - pos {
            return Err(AxiomError::IoError(
                "invalid GRIB2 section length".to_string(),
            ));
        }
        let sec_num = bytes[pos + 4];
        let sec = &bytes[pos..pos + sec_len];
        match sec_num {
            1 => {
                if sec.len() < 21 {
                    return Err(AxiomError::IoError(
                        "GRIB2 Section 1 shorter than WMO 21-octet minimum".to_string(),
                    ));
                }
                centre_id = u16::from_be_bytes([sec[5], sec[6]]);
            }
            2 => {
                // Optional WMO Local Use Section — skipped cleanly
            }
            3 => {
                if sec.len() < 72 {
                    return Err(AxiomError::IoError(
                        "GRIB2 Section 3 shorter than WMO 72-octet Template 3.0/3.40".to_string(),
                    ));
                }
                let gdt = u16::from_be_bytes([sec[12], sec[13]]);
                if gdt != 0 && gdt != 40 {
                    return Err(AxiomError::IoError(format!(
                        "unsupported GRIB2 Grid Definition Template 3.{gdt} (expected 3.0 or 3.40)"
                    )));
                }
                let s3_npts = u32::from_be_bytes([sec[6], sec[7], sec[8], sec[9]]) as usize;
                // WMO Octets 31-34 (`[30..34]`): Ni = n_lon; Octets 35-38 (`[34..38]`): Nj = n_lat
                n_lon = u32::from_be_bytes([sec[30], sec[31], sec[32], sec[33]]) as usize;
                n_lat = u32::from_be_bytes([sec[34], sec[35], sec[36], sec[37]]) as usize;
                let n_pts = n_lat.checked_mul(n_lon).ok_or_else(|| {
                    AxiomError::IoError("GRIB2 Section 3 Ni * Nj overflow".to_string())
                })?;
                if n_pts == 0 || n_pts > MAX_CODEC_ELEMENTS || s3_npts != n_pts {
                    return Err(AxiomError::IoError(format!(
                        "invalid GRIB2 Section 3 grid dimensions Ni={n_lon}, Nj={n_lat}, npts={s3_npts}"
                    )));
                }
                has_s3 = true;
            }
            4 => {
                if sec.len() < 34 {
                    return Err(AxiomError::IoError(
                        "GRIB2 Section 4 shorter than WMO 34-octet Template 4.0".to_string(),
                    ));
                }
                let pdt = u16::from_be_bytes([sec[7], sec[8]]);
                if pdt != 0 {
                    return Err(AxiomError::IoError(format!(
                        "unsupported GRIB2 Product Definition Template 4.{pdt}"
                    )));
                }
                parameter_category = sec[9];
                parameter_number = sec[10];
                let raw_ft = u32::from_be_bytes([sec[18], sec[19], sec[20], sec[21]]);
                forecast_hour = raw_ft & 0x7FFF_FFFF;
                pressure_level_pa = u32::from_be_bytes([sec[24], sec[25], sec[26], sec[27]]);
            }
            5 => {
                if sec.len() < 11 {
                    return Err(AxiomError::IoError(
                        "truncated GRIB2 Section 5".to_string(),
                    ));
                }
                let n_packed = u32::from_be_bytes([sec[5], sec[6], sec[7], sec[8]]) as usize;
                let tmpl = u16::from_be_bytes([sec[9], sec[10]]);
                if tmpl == 4 {
                    if sec.len() < 12 {
                        return Err(AxiomError::IoError(
                            "GRIB2 Template 5.4 requires 12 octets".to_string(),
                        ));
                    }
                    match sec[11] {
                        2 => {
                            packing = Grib2Packing::IeeeFloat64;
                            s5_state = Some(DecodedSection5::Ieee64 { n_packed });
                        }
                        1 => {
                            packing = Grib2Packing::IeeeFloat64;
                            s5_state = Some(DecodedSection5::Ieee32 { n_packed });
                        }
                        prec => {
                            return Err(AxiomError::IoError(format!(
                                "unsupported GRIB2 Template 5.4 IEEE precision code {prec}"
                            )));
                        }
                    }
                } else if tmpl == 0 {
                    if sec.len() < 21 {
                        return Err(AxiomError::IoError(
                            "GRIB2 Template 5.0 requires 21 octets".to_string(),
                        ));
                    }
                    let ref_f32 = f32::from_be_bytes([sec[11], sec[12], sec[13], sec[14]]);
                    let binary_e = decode_grib2_i16([sec[15], sec[16]]);
                    let decimal_d = decode_grib2_i16([sec[17], sec[18]]);
                    let bpv = sec[19];
                    if bpv > 32 {
                        return Err(AxiomError::IoError(format!(
                            "invalid GRIB2 SimplePacking bits_per_value {bpv} (> 32)"
                        )));
                    }
                    packing = Grib2Packing::SimplePacking {
                        bits_per_value: bpv,
                    };
                    s5_state = Some(DecodedSection5::Simple {
                        n_packed,
                        ref_f32,
                        binary_e,
                        decimal_d,
                        bpv,
                    });
                } else {
                    return Err(AxiomError::IoError(format!(
                        "unsupported GRIB2 Section 5 template 5.{tmpl}"
                    )));
                }
            }
            6 => {
                if sec.len() < 6 {
                    return Err(AxiomError::IoError(
                        "GRIB2 Section 6 requires at least 6 octets".to_string(),
                    ));
                }
                match sec[5] {
                    255 => {
                        bitmap = None;
                        has_s6 = true;
                    }
                    0 => {
                        if !has_s3 {
                            return Err(AxiomError::IoError(
                                "GRIB2 Section 6 precedes Section 3".to_string(),
                            ));
                        }
                        let n_pts = n_lat * n_lon;
                        let needed = n_pts.div_ceil(8);
                        if sec.len() < 6 + needed {
                            return Err(AxiomError::IoError(
                                "GRIB2 Section 6 bitmap truncated".to_string(),
                            ));
                        }
                        bitmap = Some(&sec[6..6 + needed]);
                        has_s6 = true;
                    }
                    ind => {
                        return Err(AxiomError::IoError(format!(
                            "unsupported GRIB2 Section 6 bitmap indicator {ind}"
                        )));
                    }
                }
            }
            7 => {
                if !has_s3 || !has_s6 {
                    return Err(AxiomError::IoError(
                        "GRIB2 Section 7 missing preceding Section 3 or Section 6".to_string(),
                    ));
                }
                let Some(s5_cfg) = s5_state else {
                    return Err(AxiomError::IoError(
                        "missing GRIB2 Section 5 before Section 7".to_string(),
                    ));
                };
                let payload = &sec[5..];
                let n_pts = n_lat * n_lon;
                let expected_packed = match bitmap {
                    None => n_pts,
                    Some(bm) => (0..n_pts)
                        .filter(|&i| ((bm[i / 8] >> (7 - (i % 8))) & 1) != 0)
                        .count(),
                };

                // Decode `expected_packed` values ONLY AFTER validating `payload.len()` against `expected_packed`!
                let packed_vals: Vec<f64> = match s5_cfg {
                    DecodedSection5::Ieee64 { n_packed } => {
                        let req_bytes = expected_packed.checked_mul(8).ok_or_else(|| {
                            AxiomError::IoError("GRIB2 IEEE64 byte count overflow".to_string())
                        })?;
                        if n_packed != expected_packed || payload.len() != req_bytes {
                            return Err(AxiomError::IoError(
                                "GRIB2 IEEE64 payload size mismatch".to_string(),
                            ));
                        }
                        let mut pv = Vec::with_capacity(expected_packed);
                        for &chunk in payload.as_chunks::<8>().0 {
                            pv.push(f64::from_be_bytes(chunk));
                        }
                        pv
                    }
                    DecodedSection5::Ieee32 { n_packed } => {
                        let req_bytes = expected_packed.checked_mul(4).ok_or_else(|| {
                            AxiomError::IoError("GRIB2 IEEE32 byte count overflow".to_string())
                        })?;
                        if n_packed != expected_packed || payload.len() != req_bytes {
                            return Err(AxiomError::IoError(
                                "GRIB2 IEEE32 payload size mismatch".to_string(),
                            ));
                        }
                        let mut pv = Vec::with_capacity(expected_packed);
                        for &chunk in payload.as_chunks::<4>().0 {
                            pv.push(f32::from_be_bytes(chunk) as f64);
                        }
                        pv
                    }
                    DecodedSection5::Simple {
                        n_packed,
                        ref_f32,
                        binary_e,
                        decimal_d,
                        bpv,
                    } => {
                        if n_packed != expected_packed {
                            return Err(AxiomError::IoError(
                                "GRIB2 Section 5 packed point count mismatch".to_string(),
                            ));
                        }
                        let dec_scale = 10.0_f64.powi(-(decimal_d as i32));
                        if bpv == 0 {
                            if n_pts > MAX_ZERO_BPV_ELEMENTS {
                                return Err(AxiomError::IoError(
                                    "GRIB2 zero-bit constant grid exceeds expansion cap".to_string(),
                                ));
                            }
                            let c_val = (ref_f32 as f64) * dec_scale;
                            vec![c_val; expected_packed]
                        } else {
                            let total_bits = expected_packed
                                .checked_mul(bpv as usize)
                                .ok_or_else(|| {
                                    AxiomError::IoError(
                                        "GRIB2 SimplePacking bit count overflow".to_string(),
                                    )
                                })?;
                            let avail_bits = payload.len().checked_mul(8).ok_or_else(|| {
                                AxiomError::IoError("GRIB2 payload bit length overflow".to_string())
                            })?;
                            if avail_bits < total_bits {
                                return Err(AxiomError::IoError(
                                    "GRIB2 SimplePacking bitstream truncated".to_string(),
                                ));
                            }
                            let bin_scale = 2.0_f64.powi(binary_e as i32);
                            let ref_v = ref_f32 as f64;
                            let mut pv = Vec::with_capacity(expected_packed);
                            let mut bit_cursor = 0usize;
                            for _ in 0..expected_packed {
                                let mut q = 0u64;
                                for _ in 0..bpv {
                                    let bit =
                                        (payload[bit_cursor / 8] >> (7 - (bit_cursor % 8))) & 1;
                                    q = (q << 1) | (bit as u64);
                                    bit_cursor += 1;
                                }
                                pv.push((ref_v + (q as f64) * bin_scale) * dec_scale);
                            }
                            pv
                        }
                    }
                };

                let expanded = match bitmap {
                    None => packed_vals,
                    Some(bm) => {
                        let mut out = Vec::with_capacity(n_pts);
                        let mut p_idx = 0usize;
                        for i in 0..n_pts {
                            if ((bm[i / 8] >> (7 - (i % 8))) & 1) != 0 {
                                out.push(packed_vals[p_idx]);
                                p_idx += 1;
                            } else {
                                out.push(f64::NAN);
                            }
                        }
                        out
                    }
                };
                values = Some(expanded);
            }
            other => {
                return Err(AxiomError::IoError(format!(
                    "unexpected GRIB2 section number {other}"
                )));
            }
        }
        pos += sec_len;
    }

    let Some(values) = values else {
        return Err(AxiomError::IoError(
            "GRIB2 record missing Section 7 data payload".to_string(),
        ));
    };

    Ok(Grib2Message {
        centre_id,
        discipline,
        parameter_category,
        parameter_number,
        pressure_level_pa,
        forecast_hour,
        n_lat,
        n_lon,
        packing,
        values,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::rossby_haurwitz_wave;

    #[test]
    fn netcdf3_classic_roundtrips_fixed_and_deinterleaves_unlimited_records() {
        let grid = LatLonGrid::gaussian(8, 16);
        let z500 = rossby_haurwitz_wave(&grid, 0.0, 4);
        let t850 = rossby_haurwitz_wave(&grid, 0.4, 3);
        let ds = NetCdfDataset::from_latlon_channels(
            &grid,
            "atmos_state",
            "normalized",
            &[("z500", &z500), ("t850", &t850)],
        )
        .unwrap();

        let bytes = encode_netcdf3_classic(&ds).unwrap();
        assert_eq!(&bytes[0..4], b"CDF\x01");
        let decoded = decode_netcdf3_classic(&bytes).unwrap();
        assert_eq!(decoded.dimensions, ds.dimensions);
        assert_eq!(decoded.global_attrs, ds.global_attrs);
        let var = decoded.variable("atmos_state").unwrap();
        assert_eq!(var.dims, vec!["channel", "lat", "lon"]);
        assert_eq!(var.data, ds.variable("atmos_state").unwrap().data);

        // Synthesize an external Unidata NetCDF-3 file with `UNLIMITED` dimension `time = 0` (`numrecs = 3`)
        // and TWO interleaved record variables `t2m(time, x)` and `mslp(time, x)` (`x = 2`)!
        let mut raw_unlim = Vec::new();
        raw_unlim.extend_from_slice(b"CDF\x01");
        push_u32(&mut raw_unlim, 3); // numrecs = 3
        push_u32(&mut raw_unlim, NC_DIMENSION);
        push_u32(&mut raw_unlim, 2);
        push_nc_bytes(&mut raw_unlim, b"time").unwrap();
        push_u32(&mut raw_unlim, 0); // NC_UNLIMITED!
        push_nc_bytes(&mut raw_unlim, b"x").unwrap();
        push_u32(&mut raw_unlim, 2);
        push_attr_list(&mut raw_unlim, &[]).unwrap();

        push_u32(&mut raw_unlim, NC_VARIABLE);
        push_u32(&mut raw_unlim, 2);
        // Var 0: t2m(time, x) -> 2 doubles = 16 bytes/rec
        push_nc_bytes(&mut raw_unlim, b"t2m").unwrap();
        push_u32(&mut raw_unlim, 2);
        push_u32(&mut raw_unlim, 0);
        push_u32(&mut raw_unlim, 1);
        push_attr_list(&mut raw_unlim, &[("units".to_string(), "K".to_string())]).unwrap();
        push_u32(&mut raw_unlim, NC_DOUBLE);
        push_u32(&mut raw_unlim, 16);
        let p0 = raw_unlim.len();
        push_u32(&mut raw_unlim, 0);
        // Var 1: mslp(time, x) -> 2 floats = 8 bytes/rec
        push_nc_bytes(&mut raw_unlim, b"mslp").unwrap();
        push_u32(&mut raw_unlim, 2);
        push_u32(&mut raw_unlim, 0);
        push_u32(&mut raw_unlim, 1);
        push_attr_list(&mut raw_unlim, &[("units".to_string(), "hPa".to_string())]).unwrap();
        push_u32(&mut raw_unlim, NC_FLOAT);
        push_u32(&mut raw_unlim, 8);
        let p1 = raw_unlim.len();
        push_u32(&mut raw_unlim, 0);

        let rec0_t2m = raw_unlim.len() as u32;
        let rec0_mslp = rec0_t2m + 16;
        raw_unlim[p0..p0 + 4].copy_from_slice(&rec0_t2m.to_be_bytes());
        raw_unlim[p1..p1 + 4].copy_from_slice(&rec0_mslp.to_be_bytes());

        // Interleaved 3 records: [t2m_r0 (2xf64), mslp_r0 (2xf32)], [r1], [r2]
        for r in 0..3 {
            let base_t = 280.0 + (r as f64) * 5.0;
            raw_unlim.extend_from_slice(&base_t.to_be_bytes());
            raw_unlim.extend_from_slice(&(base_t + 1.0).to_be_bytes());
            let base_p = 1010.0f32 - (r as f32) * 4.0;
            raw_unlim.extend_from_slice(&base_p.to_be_bytes());
            raw_unlim.extend_from_slice(&(base_p + 0.5).to_be_bytes());
        }

        let dec_unlim = decode_netcdf3_classic(&raw_unlim).unwrap();
        assert_eq!(dec_unlim.dimensions[0], ("time".to_string(), 3));
        assert_eq!(
            dec_unlim.variable("t2m").unwrap().data,
            vec![280.0, 281.0, 285.0, 286.0, 290.0, 291.0]
        );
        assert_eq!(
            dec_unlim.variable("mslp").unwrap().data,
            vec![1010.0, 1010.5, 1006.0, 1006.5, 1002.0, 1002.5]
        );
    }

    #[test]
    fn grib2_enforces_wmo_fm92_octet_layout_bitmaps_and_rejects_oom_headers() {
        let grid = LatLonGrid::gaussian(10, 20);
        let field = rossby_haurwitz_wave(&grid, 0.15, 4);

        let lossless_msg = Grib2Message {
            centre_id: 40, // KMA
            discipline: 0,
            parameter_category: 3,
            parameter_number: 5,
            pressure_level_pa: 50_000,
            forecast_hour: 24,
            n_lat: grid.n_lat,
            n_lon: grid.n_lon,
            packing: Grib2Packing::IeeeFloat64,
            values: field.clone(),
        };
        let raw64 = encode_grib2_message(&lossless_msg).unwrap();
        // Verify exact WMO FM-92 section lengths:
        // Sec0(16) + Sec1(21) + Sec3(72) + Sec4(34) + Sec5(12) + Sec6(6) + Sec7(5 + 200*8) + Sec8(4) = 1770 octets!
        assert_eq!(raw64.len(), 16 + 21 + 72 + 34 + 12 + 6 + (5 + 200 * 8) + 4);
        let dec64 = decode_grib2_message(&raw64).unwrap();
        assert_eq!(dec64, lossless_msg);

        let packed_msg = Grib2Message {
            packing: Grib2Packing::SimplePacking { bits_per_value: 16 },
            ..lossless_msg.clone()
        };
        let raw16 = encode_grib2_message(&packed_msg).unwrap();
        // Sec5 Template 5.0 is 21 octets; Sec7 payload is 200 * 2 = 400 octets -> 579 octets!
        assert_eq!(raw16.len(), 16 + 21 + 72 + 34 + 21 + 6 + (5 + 400) + 4);
        let dec16 = decode_grib2_message(&raw16).unwrap();
        let max_err = dec16
            .values
            .iter()
            .zip(field.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, |acc, x| {
                if acc.is_nan() || x.is_nan() {
                    f64::NAN
                } else {
                    acc.max(x)
                }
            });
        assert!(max_err < 1e-4, "WMO Template 5.0 (R, E, D) max_err={max_err}");

        // Adversarial OOM / shift bomb: forge Ni = Nj = 65535 (4.29B points) and bpv = 33 in a tiny buffer
        let mut forged = raw16.clone();
        forged[16 + 21 + 30..16 + 21 + 34].copy_from_slice(&65_535u32.to_be_bytes());
        forged[16 + 21 + 34..16 + 21 + 38].copy_from_slice(&65_535u32.to_be_bytes());
        assert!(decode_grib2_message(&forged).is_err());

        let mut bad_bpv = raw16;
        // Sec5 starts at 16 + 21 + 72 + 34 = 143; octet 20 of Sec5 is index 143 + 19 = 162
        bad_bpv[162] = 33;
        assert!(decode_grib2_message(&bad_bpv).is_err());
    }

    #[test]
    fn adversarial_netcdf3_rejects_reserved_and_duplicate_names() {
        let grid = LatLonGrid::gaussian(4, 8);
        let field = vec![288.0; grid.num_cells()];
        for reserved in ["", "lat", "lon", "channel"] {
            assert!(
                NetCdfDataset::from_latlon_channels(&grid, reserved, "K", &[("c0", &field)])
                    .is_err(),
                "reserved var_name '{reserved}' should be rejected"
            );
        }

        let dup_dim_ds = NetCdfDataset {
            dimensions: vec![("x".to_string(), 2), ("x".to_string(), 2)],
            global_attrs: Vec::new(),
            variables: Vec::new(),
        };
        assert!(encode_netcdf3_classic(&dup_dim_ds).is_err());

        let dup_var_ds = NetCdfDataset {
            dimensions: vec![("x".to_string(), 2)],
            global_attrs: Vec::new(),
            variables: vec![
                NetCdfVariable {
                    name: "z500".to_string(),
                    dims: vec!["x".to_string()],
                    units: None,
                    data: vec![1.0, 2.0],
                },
                NetCdfVariable {
                    name: "z500".to_string(),
                    dims: vec!["x".to_string()],
                    units: None,
                    data: vec![3.0, 4.0],
                },
            ],
        };
        assert!(encode_netcdf3_classic(&dup_var_ds).is_err());
    }
}
