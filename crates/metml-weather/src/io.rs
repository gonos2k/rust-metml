//! Pure-Rust, zero-dependency meteorological standard binary codecs (`#![forbid(unsafe_code)]`):
//! - **NetCDF-3 Classic (`CDF\x01`)**: Standard Unidata XDR big-endian `.nc` reader & writer
//!   interoperable with `scipy.io.netcdf_file`, `netCDF4`, `xarray`, and `ncdump`.
//! - **WMO FM-92 GRIB Edition 2 Subset (`GRIB`..`7777`)**: KMA/WMO-compliant Sections 0/1/3/4/5/6/7/8
//!   supporting both lossless IEEE-754 64-bit (`Template 5.4`) and 16-bit Simple Bit-Packing (`Template 5.0`).

use crate::grid::LatLonGrid;
use axiom_core::{AxiomError, AxiomResult};
use std::fs;
use std::path::Path;

const NC_DIMENSION: u32 = 0x0000_000A;
const NC_VARIABLE: u32 = 0x0000_000B;
const NC_ATTRIBUTE: u32 = 0x0000_000C;
const NC_CHAR: u32 = 2;
const NC_FLOAT: u32 = 5;
const NC_DOUBLE: u32 = 6;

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
            dimensions.insert(0, ("channel".to_string(), channels.len()));
            let mut stacked = Vec::with_capacity(channels.len() * n_cells);
            for (_, cdata) in channels {
                stacked.extend_from_slice(cdata);
            }
            variables.push(NetCdfVariable {
                name: var_name.to_string(),
                dims: vec!["channel".to_string(), "lat".to_string(), "lon".to_string()],
                units: Some(units.to_string()),
                data: stacked,
            });
        }

        Ok(Self {
            dimensions,
            global_attrs: vec![
                ("Conventions".to_string(), "CF-1.8".to_string()),
                ("source".to_string(), "rust-metml (AxiomDL v0.3)".to_string()),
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

fn push_nc_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    push_u32(buf, bytes.len() as u32);
    buf.extend_from_slice(bytes);
    let pad = (4 - (bytes.len() % 4)) % 4;
    for _ in 0..pad {
        buf.push(0);
    }
}

fn push_attr_list(buf: &mut Vec<u8>, attrs: &[(String, String)]) {
    if attrs.is_empty() {
        push_u32(buf, 0);
        push_u32(buf, 0);
        return;
    }
    push_u32(buf, NC_ATTRIBUTE);
    push_u32(buf, attrs.len() as u32);
    for (k, v) in attrs {
        push_nc_bytes(buf, k.as_bytes());
        push_u32(buf, NC_CHAR);
        push_nc_bytes(buf, v.as_bytes());
    }
}

/// Encode a `NetCdfDataset` into standard Unidata NetCDF-3 Classic (`CDF\x01`) bytes.
pub fn encode_netcdf3_classic(ds: &NetCdfDataset) -> AxiomResult<Vec<u8>> {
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
            ids.push(idx as u32);
            expected_len = expected_len.saturating_mul(dlen);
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
    push_u32(&mut header, 0); // numrecs = 0 (non-record variables)

    // dim_list
    if ds.dimensions.is_empty() {
        push_u32(&mut header, 0);
        push_u32(&mut header, 0);
    } else {
        push_u32(&mut header, NC_DIMENSION);
        push_u32(&mut header, ds.dimensions.len() as u32);
        for (name, len) in &ds.dimensions {
            push_nc_bytes(&mut header, name.as_bytes());
            push_u32(&mut header, *len as u32);
        }
    }

    // gatt_list
    push_attr_list(&mut header, &ds.global_attrs);

    // var_list (two-pass to patch exact `begin` 32-bit file offsets)
    let mut begin_patch_positions = Vec::with_capacity(ds.variables.len());
    if ds.variables.is_empty() {
        push_u32(&mut header, 0);
        push_u32(&mut header, 0);
    } else {
        push_u32(&mut header, NC_VARIABLE);
        push_u32(&mut header, ds.variables.len() as u32);
        for (var, dim_ids) in ds.variables.iter().zip(dim_index.iter()) {
            push_nc_bytes(&mut header, var.name.as_bytes());
            push_u32(&mut header, dim_ids.len() as u32);
            for &did in dim_ids {
                push_u32(&mut header, did);
            }
            let vattrs: Vec<(String, String)> = match &var.units {
                Some(u) => vec![("units".to_string(), u.clone())],
                None => Vec::new(),
            };
            push_attr_list(&mut header, &vattrs);
            push_u32(&mut header, NC_DOUBLE);
            let vsize = (var.data.len() * 8) as u32;
            push_u32(&mut header, vsize);
            begin_patch_positions.push(header.len());
            push_u32(&mut header, 0); // placeholder for `begin`
        }
    }

    let mut cur_offset = header.len();
    for (patch_pos, var) in begin_patch_positions.iter().zip(ds.variables.iter()) {
        let off_u32 = u32::try_from(cur_offset).map_err(|_| {
            AxiomError::IoError("NetCDF-3 Classic offset exceeds 4 GiB".to_string())
        })?;
        header[*patch_pos..*patch_pos + 4].copy_from_slice(&off_u32.to_be_bytes());
        cur_offset += var.data.len() * 8;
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
    fn read_exact(&mut self, n: usize) -> AxiomResult<&'a [u8]> {
        if self.pos + n > self.bytes.len() {
            return Err(AxiomError::IoError(
                "unexpected EOF in binary meteorological stream".to_string(),
            ));
        }
        let s = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u32(&mut self) -> AxiomResult<u32> {
        let b = self.read_exact(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_nc_bytes(&mut self) -> AxiomResult<&'a [u8]> {
        let len = self.read_u32()? as usize;
        let data = self.read_exact(len)?;
        let pad = (4 - (len % 4)) % 4;
        let _ = self.read_exact(pad)?;
        Ok(data)
    }

    fn read_nc_string(&mut self) -> AxiomResult<String> {
        let b = self.read_nc_bytes()?;
        String::from_utf8(b.to_vec())
            .map_err(|_| AxiomError::IoError("invalid UTF-8 in NetCDF name".to_string()))
    }

    fn read_attr_list(&mut self) -> AxiomResult<Vec<(String, String)>> {
        let tag = self.read_u32()?;
        let count = self.read_u32()? as usize;
        if tag == 0 && count == 0 {
            return Ok(Vec::new());
        }
        if tag != NC_ATTRIBUTE {
            return Err(AxiomError::IoError(format!(
                "invalid NetCDF attribute tag 0x{tag:08x}"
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
                let nelems = self.read_u32()? as usize;
                let elem_bytes = match nc_type {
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
                let byte_len = nelems * elem_bytes;
                let pad = (4 - (byte_len % 4)) % 4;
                let _ = self.read_exact(byte_len + pad)?;
            }
        }
        Ok(attrs)
    }
}

/// Decode a standard Unidata NetCDF-3 Classic (`CDF\x01`) byte slice into a `NetCdfDataset`.
pub fn decode_netcdf3_classic(bytes: &[u8]) -> AxiomResult<NetCdfDataset> {
    let mut cur = XdrCursor { bytes, pos: 0 };
    let magic = cur.read_exact(4)?;
    if magic != b"CDF\x01" {
        return Err(AxiomError::IoError(
            "missing NetCDF-3 Classic 'CDF\\x01' magic header".to_string(),
        ));
    }
    let _numrecs = cur.read_u32()?;

    let dim_tag = cur.read_u32()?;
    let dim_count = cur.read_u32()? as usize;
    let mut dimensions = Vec::new();
    if !(dim_tag == 0 && dim_count == 0) {
        if dim_tag != NC_DIMENSION {
            return Err(AxiomError::IoError(
                "invalid NetCDF dimension list tag".to_string(),
            ));
        }
        for _ in 0..dim_count {
            let dname = cur.read_nc_string()?;
            let dlen = cur.read_u32()? as usize;
            dimensions.push((dname, dlen));
        }
    }

    let global_attrs = cur.read_attr_list()?;

    let var_tag = cur.read_u32()?;
    let var_count = cur.read_u32()? as usize;
    let mut variables = Vec::new();
    if !(var_tag == 0 && var_count == 0) {
        if var_tag != NC_VARIABLE {
            return Err(AxiomError::IoError(
                "invalid NetCDF variable list tag".to_string(),
            ));
        }
        for _ in 0..var_count {
            let vname = cur.read_nc_string()?;
            let ndims = cur.read_u32()? as usize;
            let mut vdims = Vec::with_capacity(ndims);
            let mut nelems = 1usize;
            for _ in 0..ndims {
                let did = cur.read_u32()? as usize;
                let Some((dn, dl)) = dimensions.get(did) else {
                    return Err(AxiomError::IoError(
                        "NetCDF variable dimension ID out of bounds".to_string(),
                    ));
                };
                vdims.push(dn.clone());
                nelems = nelems.saturating_mul(*dl);
            }
            let vattrs = cur.read_attr_list()?;
            let units = vattrs
                .into_iter()
                .find(|(k, _)| k == "units")
                .map(|(_, v)| v);
            let nc_type = cur.read_u32()?;
            let _vsize = cur.read_u32()?;
            let begin = cur.read_u32()? as usize;

            let mut data = Vec::with_capacity(nelems);
            match nc_type {
                NC_DOUBLE => {
                    let end = begin + nelems * 8;
                    if end > bytes.len() {
                        return Err(AxiomError::IoError(
                            "NetCDF NC_DOUBLE variable payload out of bounds".to_string(),
                        ));
                    }
                    for &chunk in bytes[begin..end].as_chunks::<8>().0 {
                        data.push(f64::from_be_bytes(chunk));
                    }
                }
                NC_FLOAT => {
                    let end = begin + nelems * 4;
                    if end > bytes.len() {
                        return Err(AxiomError::IoError(
                            "NetCDF NC_FLOAT variable payload out of bounds".to_string(),
                        ));
                    }
                    for &chunk in bytes[begin..end].as_chunks::<4>().0 {
                        data.push(f32::from_be_bytes(chunk) as f64);
                    }
                }
                _ => {
                    return Err(AxiomError::IoError(format!(
                        "unsupported NetCDF variable data type {nc_type}"
                    )))
                }
            }
            variables.push(NetCdfVariable {
                name: vname,
                dims: vdims,
                units,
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

/// Packing strategy for WMO FM-92 GRIB2 Section 5/7.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grib2Packing {
    /// Template 5.4: Exact IEEE-754 64-bit big-endian floating-point (0-ULP lossless).
    IeeeFloat64,
    /// Template 5.0: WMO Simple Bit-Packing (`1..=24` bits per grid point + `f32` reference value).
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

/// Encode a `Grib2Message` into a WMO FM-92 GRIB Edition 2 binary record (`"GRIB"` .. `"7777"`).
pub fn encode_grib2_message(msg: &Grib2Message) -> AxiomResult<Vec<u8>> {
    let n_pts = msg.n_lat.saturating_mul(msg.n_lon);
    if n_pts == 0 || msg.values.len() != n_pts {
        return Err(AxiomError::InvalidArgument(format!(
            "GRIB2 grid {}x{} expects {n_pts} values, got {}",
            msg.n_lat,
            msg.n_lon,
            msg.values.len()
        )));
    }

    // Section 1: Identification (21 octets)
    let mut s1 = Vec::with_capacity(21);
    push_u32(&mut s1, 21);
    s1.push(1);
    s1.extend_from_slice(&msg.centre_id.to_be_bytes());
    s1.extend_from_slice(&0u16.to_be_bytes());
    s1.extend_from_slice(&[28, 0, 1]); // Master table v28, local 0, start of forecast
    s1.extend_from_slice(&2027u16.to_be_bytes());
    s1.extend_from_slice(&[1, 1, 0, 0, 0, 0, 1]); // 2027-01-01T00:00:00Z, operational forecast

    // Section 3: Grid Definition (Gaussian Lat/Lon Template 3.40 subset, 22 octets)
    let mut s3 = Vec::with_capacity(22);
    push_u32(&mut s3, 22);
    s3.push(3);
    s3.push(0);
    push_u32(&mut s3, n_pts as u32);
    s3.extend_from_slice(&[0, 0]);
    s3.extend_from_slice(&40u16.to_be_bytes()); // Template 3.40 Gaussian Lat/Lon
    push_u32(&mut s3, msg.n_lat as u32);
    push_u32(&mut s3, msg.n_lon as u32);

    // Section 4: Product Definition (Template 4.0 Isobaric Forecast subset, 20 octets)
    let mut s4 = Vec::with_capacity(20);
    push_u32(&mut s4, 20);
    s4.push(4);
    s4.extend_from_slice(&0u16.to_be_bytes());
    s4.extend_from_slice(&0u16.to_be_bytes()); // Template 4.0
    s4.push(msg.parameter_category);
    s4.push(msg.parameter_number);
    s4.push(100); // Fixed surface type 100 = Isobaric surface (Pa)
    push_u32(&mut s4, msg.pressure_level_pa);
    push_u32(&mut s4, msg.forecast_hour);

    // Section 5 (Data Representation) & Section 7 (Binary Data)
    let mut s5 = Vec::new();
    let mut s7_payload = Vec::new();
    match msg.packing {
        Grib2Packing::IeeeFloat64 => {
            // Template 5.4 (12 octets): precision code 2 = IEEE 64-bit
            push_u32(&mut s5, 12);
            s5.push(5);
            push_u32(&mut s5, n_pts as u32);
            s5.extend_from_slice(&4u16.to_be_bytes());
            s5.push(2);
            s7_payload.reserve(n_pts * 8);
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
            let min_v = msg.values.iter().copied().fold(f64::INFINITY, f64::min);
            let max_v = msg.values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let ref_f32 = min_v as f32;
            let ref_v = ref_f32 as f64;
            let max_q = ((1u32 << bits_per_value) - 1) as f64;
            let span = (max_v - ref_v).max(0.0);
            let scale = if span > 0.0 { span / max_q } else { 0.0 };
            let scale_f32 = scale as f32;

            // Template 5.0 subset (20 octets): ref_f32 + step_scale_f32 + bits_per_value
            push_u32(&mut s5, 20);
            s5.push(5);
            push_u32(&mut s5, n_pts as u32);
            s5.extend_from_slice(&0u16.to_be_bytes());
            s5.extend_from_slice(&ref_f32.to_be_bytes());
            s5.extend_from_slice(&scale_f32.to_be_bytes());
            s5.push(bits_per_value);

            let total_bits = n_pts * (bits_per_value as usize);
            s7_payload.resize(total_bits.div_ceil(8), 0u8);
            let step = scale_f32 as f64;
            let q_cap = (1u32 << bits_per_value) - 1;
            let mut bit_cursor = 0usize;
            for &v in &msg.values {
                let q = if step > 0.0 {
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

    // Section 6: Bit-Map Section (6 octets, 255 = no bitmap)
    let s6: [u8; 6] = [0, 0, 0, 6, 6, 255];

    // Section 7: Data Section
    let s7_len = (5 + s7_payload.len()) as u32;
    let mut s7 = Vec::with_capacity(s7_len as usize);
    push_u32(&mut s7, s7_len);
    s7.push(7);
    s7.extend_from_slice(&s7_payload);

    // Section 0 (16 octets) + Sections 1..7 + Section 8 ("7777", 4 octets)
    let total_len = (16 + s1.len() + s3.len() + s4.len() + s5.len() + s6.len() + s7.len() + 4) as u64;
    let mut out = Vec::with_capacity(total_len as usize);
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

/// Decode a WMO FM-92 GRIB Edition 2 binary record produced by `encode_grib2_message`.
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
    let declared_len = u64::from_be_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]) as usize;
    if declared_len != bytes.len() {
        return Err(AxiomError::IoError(
            "GRIB2 Section 0 total length mismatch".to_string(),
        ));
    }

    let mut pos = 16usize;
    let mut centre_id = 0u16;
    let mut n_lat = 0usize;
    let mut n_lon = 0usize;
    let mut parameter_category = 0u8;
    let mut parameter_number = 0u8;
    let mut pressure_level_pa = 0u32;
    let mut forecast_hour = 0u32;
    let mut packing = Grib2Packing::IeeeFloat64;
    let mut simple_params: Option<(f32, f32, u8)> = None;
    let mut values = Vec::new();

    while pos + 4 < bytes.len() {
        if &bytes[pos..pos + 4] == b"7777" {
            break;
        }
        if pos + 5 > bytes.len() {
            return Err(AxiomError::IoError(
                "truncated GRIB2 section header".to_string(),
            ));
        }
        let sec_len =
            u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                as usize;
        if sec_len < 5 || pos + sec_len > bytes.len() {
            return Err(AxiomError::IoError(
                "invalid GRIB2 section length".to_string(),
            ));
        }
        let sec_num = bytes[pos + 4];
        let sec = &bytes[pos..pos + sec_len];
        match sec_num {
            1 if sec.len() >= 7 => {
                centre_id = u16::from_be_bytes([sec[5], sec[6]]);
            }
            3 if sec.len() >= 22 => {
                n_lat = u32::from_be_bytes([sec[14], sec[15], sec[16], sec[17]]) as usize;
                n_lon = u32::from_be_bytes([sec[18], sec[19], sec[20], sec[21]]) as usize;
            }
            4 if sec.len() >= 20 => {
                parameter_category = sec[9];
                parameter_number = sec[10];
                pressure_level_pa = u32::from_be_bytes([sec[12], sec[13], sec[14], sec[15]]);
                forecast_hour = u32::from_be_bytes([sec[16], sec[17], sec[18], sec[19]]);
            }
            5 if sec.len() >= 11 => {
                let tmpl = u16::from_be_bytes([sec[9], sec[10]]);
                if tmpl == 4 {
                    packing = Grib2Packing::IeeeFloat64;
                } else if tmpl == 0 && sec.len() >= 20 {
                    let ref_f32 = f32::from_be_bytes([sec[11], sec[12], sec[13], sec[14]]);
                    let scale_f32 = f32::from_be_bytes([sec[15], sec[16], sec[17], sec[18]]);
                    let bpv = sec[19];
                    packing = Grib2Packing::SimplePacking {
                        bits_per_value: bpv,
                    };
                    simple_params = Some((ref_f32, scale_f32, bpv));
                } else {
                    return Err(AxiomError::IoError(format!(
                        "unsupported GRIB2 Section 5 template {tmpl}"
                    )));
                }
            }
            7 => {
                let payload = &sec[5..];
                let n_pts = n_lat * n_lon;
                values.reserve(n_pts);
                match (packing, simple_params) {
                    (Grib2Packing::IeeeFloat64, _) => {
                        if payload.len() != n_pts * 8 {
                            return Err(AxiomError::IoError(
                                "GRIB2 IEEE64 payload size mismatch".to_string(),
                            ));
                        }
                        for &chunk in payload.as_chunks::<8>().0 {
                            values.push(f64::from_be_bytes(chunk));
                        }
                    }
                    (Grib2Packing::SimplePacking { .. }, Some((ref_f32, scale_f32, bpv))) => {
                        let total_bits = n_pts * (bpv as usize);
                        if payload.len() * 8 < total_bits {
                            return Err(AxiomError::IoError(
                                "GRIB2 SimplePacking bitstream truncated".to_string(),
                            ));
                        }
                        let mut bit_cursor = 0usize;
                        for _ in 0..n_pts {
                            let mut q = 0u32;
                            for _ in 0..bpv {
                                let bit = (payload[bit_cursor / 8] >> (7 - (bit_cursor % 8))) & 1;
                                q = (q << 1) | (bit as u32);
                                bit_cursor += 1;
                            }
                            values.push((ref_f32 as f64) + (q as f64) * (scale_f32 as f64));
                        }
                    }
                    _ => {
                        return Err(AxiomError::IoError(
                            "missing GRIB2 Section 5 before Section 7".to_string(),
                        ))
                    }
                }
            }
            _ => {}
        }
        pos += sec_len;
    }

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
    fn netcdf3_classic_roundtrips_multichannel_weather_fields_losslessly() {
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
    }

    #[test]
    fn grib2_roundtrips_ieee64_lossless_and_16bit_simple_packing() {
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
        assert_eq!(&raw64[0..4], b"GRIB");
        assert_eq!(&raw64[raw64.len() - 4..], b"7777");
        let dec64 = decode_grib2_message(&raw64).unwrap();
        assert_eq!(dec64, lossless_msg);

        let packed_msg = Grib2Message {
            packing: Grib2Packing::SimplePacking { bits_per_value: 16 },
            ..lossless_msg.clone()
        };
        let raw16 = encode_grib2_message(&packed_msg).unwrap();
        assert!(raw16.len() * 3 < raw64.len(), "16-bit GRIB2 should compress >3x");
        let dec16 = decode_grib2_message(&raw16).unwrap();
        let max_err = dec16
            .values
            .iter()
            .zip(field.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-4, "16-bit GRIB2 quantization max_err={max_err}");
    }
}
