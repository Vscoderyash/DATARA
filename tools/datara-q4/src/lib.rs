use serde_json::{json, Value};
use std::io::{self, Read, Write};

const MAGIC: &[u8; 8] = b"DTARQ4\0\x01";
const MAX_HEADER_BYTES: usize = 1_000_000;
const MAX_BLOCK_SIZE: usize = 1_048_576;
const IO_BLOCKS: usize = 4096;
const FLOAT16_MAX: f32 = 65_504.0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    pub shape: Vec<usize>,
    pub parameter_count: usize,
    pub block_size: usize,
    pub scale_dtype: String,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn validate_shape(shape: &[usize], count: usize) -> io::Result<()> {
    if shape.iter().any(|dimension| *dimension == 0) {
        return Err(invalid("shape dimensions must be positive"));
    }
    let product = shape.iter().try_fold(1usize, |product, dimension| {
        product.checked_mul(*dimension)
    }).ok_or_else(|| invalid("shape parameter count overflow"))?;
    if product != count || count == 0 {
        return Err(invalid("shape does not match a non-empty parameter count"));
    }
    Ok(())
}

fn validate_block_size(block_size: usize) -> io::Result<()> {
    if block_size == 0 || block_size % 2 != 0 || block_size > MAX_BLOCK_SIZE {
        return Err(invalid("block_size must be positive, even, and at most 1,048,576"));
    }
    Ok(())
}

fn parse_header<R: Read>(reader: &mut R) -> io::Result<Header> {
    let mut prefix = [0u8; 12];
    reader.read_exact(&mut prefix)?;
    if &prefix[..8] != MAGIC {
        return Err(invalid("unsupported Q4 magic"));
    }
    let header_size = u32::from_le_bytes(prefix[8..12].try_into().unwrap()) as usize;
    if header_size == 0 || header_size > MAX_HEADER_BYTES {
        return Err(invalid("invalid Q4 header size"));
    }
    let mut bytes = vec![0u8; header_size];
    reader.read_exact(&mut bytes)?;
    let value: Value = serde_json::from_slice(&bytes)
        .map_err(|error| invalid(format!("invalid Q4 JSON header: {error}")))?;
    if value.get("format").and_then(Value::as_str) != Some("datara-q4-block-v1") {
        return Err(invalid("unsupported Q4 shard version"));
    }
    let shape = value.get("shape").and_then(Value::as_array)
        .ok_or_else(|| invalid("Q4 header is missing shape"))?
        .iter()
        .map(|dimension| dimension.as_u64().and_then(|number| usize::try_from(number).ok())
            .ok_or_else(|| invalid("Q4 shape contains an invalid dimension")))
        .collect::<io::Result<Vec<_>>>()?;
    let parameter_count = value.get("parameter_count").and_then(Value::as_u64)
        .and_then(|number| usize::try_from(number).ok())
        .ok_or_else(|| invalid("Q4 header has an invalid parameter_count"))?;
    let block_size = value.get("block_size").and_then(Value::as_u64)
        .and_then(|number| usize::try_from(number).ok())
        .ok_or_else(|| invalid("Q4 header has an invalid block_size"))?;
    let scale_dtype = value.get("scale_dtype").and_then(Value::as_str).unwrap_or("float16");
    if scale_dtype != "float32" {
        return Err(invalid("Rust Q4 codec currently supports float32 scales"));
    }
    validate_shape(&shape, parameter_count)?;
    validate_block_size(block_size)?;
    Ok(Header { shape, parameter_count, block_size, scale_dtype: scale_dtype.to_owned() })
}

fn write_header<W: Write>(writer: &mut W, header: &Header) -> io::Result<()> {
    let bytes = serde_json::to_vec(&json!({
        "format": "datara-q4-block-v1",
        "shape": header.shape,
        "parameter_count": header.parameter_count,
        "block_size": header.block_size,
        "scale_dtype": "float32",
        "scale": "float32-per-block",
        "signed_values": "symmetric-minus7-to-plus7"
    })).map_err(|error| invalid(format!("could not encode Q4 header: {error}")))?;
    if bytes.is_empty() || bytes.len() > MAX_HEADER_BYTES || bytes.len() > u32::MAX as usize {
        return Err(invalid("Q4 header is too large"));
    }
    writer.write_all(MAGIC)?;
    writer.write_all(&(bytes.len() as u32).to_le_bytes())?;
    writer.write_all(&bytes)
}

fn round_ties_even(value: f32) -> i8 {
    let lower = value.floor();
    let fraction = value - lower;
    let rounded = if fraction < 0.5 {
        lower
    } else if fraction > 0.5 || (lower as i32) % 2 != 0 {
        lower + 1.0
    } else {
        lower
    };
    rounded.clamp(-7.0, 7.0) as i8
}

pub fn pack_f32le<R: Read, W: Write>(
    input: &mut R,
    output: &mut W,
    shape: &[usize],
    block_size: usize,
) -> io::Result<Header> {
    validate_block_size(block_size)?;
    let parameter_count = shape.iter().try_fold(1usize, |product, dimension| {
        product.checked_mul(*dimension)
    }).ok_or_else(|| invalid("shape parameter count overflow"))?;
    validate_shape(shape, parameter_count)?;
    let header = Header {
        shape: shape.to_vec(),
        parameter_count,
        block_size,
        scale_dtype: "float32".to_owned(),
    };
    write_header(output, &header)?;

    let total_blocks = parameter_count.div_ceil(block_size);
    let packed_bytes = block_size / 2;
    let record_bytes = packed_bytes + 4;
    let mut first_block = 0usize;
    while first_block < total_blocks {
        let blocks = IO_BLOCKS.min(total_blocks - first_block);
        let first_parameter = first_block * block_size;
        let count = (parameter_count - first_parameter).min(blocks * block_size);
        let mut raw = vec![0u8; count * 4];
        input.read_exact(&mut raw)?;
        let values = raw.chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        let mut records = vec![0u8; blocks * record_bytes];

        for block_index in 0..blocks {
            let value_start = block_index * block_size;
            let value_end = (value_start + block_size).min(count);
            let block = &values[value_start..value_end];
            if block.iter().any(|value| !value.is_finite()) {
                return Err(invalid("weights must contain only finite values"));
            }
            let maximum = block.iter().fold(0.0f32, |current, value| current.max(value.abs()));
            let computed_scale = maximum / 7.0;
            let scale = if maximum == 0.0 { 1.0 } else if computed_scale == 0.0 {
                f32::MIN_POSITIVE
            } else {
                computed_scale
            };
            let record_start = block_index * record_bytes;
            let packed = &mut records[record_start..record_start + packed_bytes];
            for index in 0..block_size {
                let value = block.get(index).copied().unwrap_or(0.0);
                let quantized = round_ties_even(value / scale) as u8 & 0x0f;
                if index % 2 == 0 {
                    packed[index / 2] = quantized;
                } else {
                    packed[index / 2] |= quantized << 4;
                }
            }
            let scale_start = record_start + packed_bytes;
            records[scale_start..scale_start + 4].copy_from_slice(&scale.to_le_bytes());
        }
        output.write_all(&records)?;
        first_block += blocks;
    }
    let mut extra = [0u8; 1];
    if input.read(&mut extra)? != 0 {
        return Err(invalid("raw float32 input has more values than shape"));
    }
    Ok(header)
}

pub fn unpack_f32le<R: Read, W: Write>(input: &mut R, output: &mut W) -> io::Result<Header> {
    let header = parse_header(input)?;
    let block_size = header.block_size;
    let packed_bytes = block_size / 2;
    let record_bytes = packed_bytes + 4;
    let total_blocks = header.parameter_count.div_ceil(block_size);
    let mut first_block = 0usize;

    while first_block < total_blocks {
        let blocks = IO_BLOCKS.min(total_blocks - first_block);
        let mut records = vec![0u8; blocks * record_bytes];
        input.read_exact(&mut records)?;
        let mut decoded = Vec::with_capacity(blocks * block_size * 4);
        for block_index in 0..blocks {
            let record_start = block_index * record_bytes;
            let scale_start = record_start + packed_bytes;
            let scale = f32::from_le_bytes(records[scale_start..scale_start + 4].try_into().unwrap());
            if !scale.is_finite() || scale <= 0.0 {
                return Err(invalid("Q4 block has an invalid scale"));
            }
            let global_block = first_block + block_index;
            let value_start = global_block * block_size;
            let valid = (header.parameter_count - value_start).min(block_size);
            for index in 0..valid {
                let packed = records[record_start + index / 2];
                let nibble = if index % 2 == 0 { packed & 0x0f } else { packed >> 4 };
                let signed = if nibble >= 8 { nibble as i8 - 16 } else { nibble as i8 };
                let value = signed as f32 * scale;
                if !value.is_finite() || value.abs() > FLOAT16_MAX {
                    return Err(invalid("decoded Q4 weight is outside float16 range"));
                }
                decoded.extend_from_slice(&value.to_le_bytes());
            }
        }
        output.write_all(&decoded)?;
        first_block += blocks;
    }
    let mut extra = [0u8; 1];
    if input.read(&mut extra)? != 0 {
        return Err(invalid("Q4 file has trailing bytes"));
    }
    Ok(header)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn q4_round_trip_matches_expected_error_bound() {
        let values = (-257..260).map(|value| value as f32 / 65.0).collect::<Vec<_>>();
        let mut raw = Vec::with_capacity(values.len() * 4);
        for value in &values { raw.extend_from_slice(&value.to_le_bytes()); }
        let mut packed = Vec::new();
        pack_f32le(&mut Cursor::new(raw), &mut packed, &[values.len()], 64).unwrap();
        let mut decoded = Vec::new();
        unpack_f32le(&mut Cursor::new(packed), &mut decoded).unwrap();
        let max_error = values.iter().zip(decoded.chunks_exact(4)).map(|(expected, bytes)| {
            (expected - f32::from_le_bytes(bytes.try_into().unwrap())).abs()
        }).fold(0.0f32, f32::max);
        assert!(max_error <= 0.5 * (4.0 / 7.0) + 0.002);
    }

    #[test]
    fn packer_rejects_nonfinite_and_wrong_length_inputs() {
        let mut packed = Vec::new();
        let nonfinite = f32::NAN.to_le_bytes();
        assert!(pack_f32le(&mut Cursor::new(nonfinite), &mut packed, &[1], 2).is_err());
        let too_short = 1.0f32.to_le_bytes();
        assert!(pack_f32le(&mut Cursor::new(too_short), &mut packed, &[2], 2).is_err());
    }

    #[test]
    fn empty_shape_dimensions_and_odd_blocks_are_rejected() {
        assert!(pack_f32le(&mut Cursor::new([]), &mut Vec::new(), &[0, 1], 2).is_err());
        assert!(pack_f32le(&mut Cursor::new([0u8; 4]), &mut Vec::new(), &[1], 3).is_err());
    }
}
