use std::{
    collections::HashMap, fs::OpenOptions, os::unix::fs::OpenOptionsExt, path::Path, time::Instant,
};

use memmap2::{Mmap, MmapOptions};
use sha2::{Digest, Sha256};

use crate::{Error, MIB, Result, error::size_overflow, platform};

const MAX_HEADER: usize = 32 * MIB;
const MAX_ARRAY: usize = 248_320;

pub struct Artifact {
    map: Mmap,
    pub cache_state: &'static str,
}

impl Artifact {
    /// # Safety
    /// The caller guarantees that the file contents are immutable for the mapping's lifetime.
    pub unsafe fn open(path: &Path) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path)
            .map_err(|e| Error::io("model_io", "cannot open model", e))?;
        let info = file
            .metadata()
            .map_err(|e| Error::io("model_io", "cannot stat model", e))?;
        if !info.is_file() || !(1..=(1024 * MIB) as u64).contains(&info.len()) {
            return Err(Error::new(
                "model_io",
                "model must be a nonempty regular file of at most 1 GiB",
            ));
        }
        // SAFETY: The caller guarantees immutability. The mapping owns the mapped range.
        let map = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| Error::io("model_io", "cannot map model", e))?;
        let cache_state = platform::page_cache_state(&map);
        Ok(Self { map, cache_state })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.map
    }

    pub fn fingerprint(&self) -> (String, f64) {
        let start = Instant::now();
        let hash = format!("{:x}", Sha256::digest(&self.map));
        (hash, platform::ms(start.elapsed()))
    }

    pub fn verify(&self, size: usize, sha256: &str) -> Result<f64> {
        let start = Instant::now();
        if self.map.len() != size || format!("{:x}", Sha256::digest(&self.map)) != sha256 {
            return Err(Error::new(
                "unsupported_artifact",
                "GGUF bytes differ from the pinned official artifact; check the model URL and SHA-256 in the CPUInfer README",
            ));
        }
        Ok(platform::ms(start.elapsed()))
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new("invalid_gguf", message)
}

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    fn read(&mut self, size: usize) -> Result<&'a [u8]> {
        let end = self.position.checked_add(size).ok_or_else(size_overflow)?;
        let value = self.bytes.get(self.position..end).ok_or_else(|| {
            invalid("truncated GGUF header or oversized metadata/tensor directory")
        })?;
        self.position = end;
        Ok(value)
    }

    fn integer<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.read(N)?.try_into().expect("fixed read size"))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.integer()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.integer()?))
    }

    fn string(&mut self) -> Result<&'a str> {
        let size = self.u64()? as usize;
        if size > MIB {
            return Err(invalid("GGUF string exceeds the 1 MiB metadata limit"));
        }
        std::str::from_utf8(self.read(size)?).map_err(|_| invalid("invalid UTF-8 in GGUF metadata"))
    }

    fn value(&mut self, kind: u32, depth: bool) -> Result<Value<'a>> {
        Ok(match kind {
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(self.integer()?)),
            6 => Value::F32(f32::from_le_bytes(self.integer()?)),
            7 => Value::Bool(match self.read(1)?[0] {
                0 => false,
                1 => true,
                _ => return Err(invalid("invalid GGUF boolean")),
            }),
            8 => Value::Text(self.string()?),
            9 if !depth => {
                let element = self.u32()?;
                let count = self.u64()? as usize;
                if element == 9 || element > 12 || count > MAX_ARRAY {
                    return Err(invalid("unsupported GGUF array type or length"));
                }
                if element == 8 {
                    Value::Strings((0..count).map(|_| self.string()).collect::<Result<_>>()?)
                } else if element == 5 {
                    Value::Integers(
                        (0..count)
                            .map(|_| {
                                let Value::I32(n) = self.value(5, true)? else {
                                    unreachable!()
                                };
                                Ok(n)
                            })
                            .collect::<Result<_>>()?,
                    )
                } else {
                    for _ in 0..count {
                        self.value(element, true)?;
                    }
                    Value::Other
                }
            }
            0 | 1 | 2 | 3 | 10 | 11 | 12 => {
                let size = match kind {
                    0 | 1 => 1,
                    2 | 3 => 2,
                    _ => 8,
                };
                self.read(size)?;
                Value::Other
            }
            _ => return Err(invalid("unknown or nested GGUF metadata value type")),
        })
    }
}

#[derive(Debug, PartialEq)]
pub enum Value<'a> {
    U32(u32),
    I32(i32),
    F32(f32),
    Text(&'a str),
    Bool(bool),
    Strings(Vec<&'a str>),
    Integers(Vec<i32>),
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DType {
    F32,
    F16,
    BF16,
    Q8,
    Q6K,
}

impl DType {
    fn row_bytes(self, columns: usize) -> Option<usize> {
        match self {
            Self::F32 => columns.checked_mul(4),
            Self::F16 | Self::BF16 => columns.checked_mul(2),
            Self::Q8 if columns.is_multiple_of(32) => (columns / 32).checked_mul(34),
            Self::Q6K if columns.is_multiple_of(256) => (columns / 256).checked_mul(210),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Tensor {
    pub columns: usize,
    pub rows: usize,
    dimensions: u32,
    pub dtype: DType,
    offset: usize,
    len: usize,
}

impl Tensor {
    pub fn bytes(self, artifact: &Artifact) -> &[u8] {
        &artifact.bytes()[self.offset..self.offset + self.len]
    }

    pub fn row(self, artifact: &Artifact, row: usize) -> &[u8] {
        let stride = self.len / self.rows;
        &self.bytes(artifact)[row * stride..(row + 1) * stride]
    }
}

pub struct Gguf<'a> {
    pub metadata: HashMap<&'a str, Value<'a>>,
    tensors: HashMap<&'a str, Tensor>,
}

impl<'a> Gguf<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let mut reader = Reader {
            bytes: &bytes[..bytes.len().min(MAX_HEADER)],
            position: 0,
        };
        if reader.read(4)? != b"GGUF" || reader.u32()? != 3 {
            return Err(invalid("expected a little-endian GGUF v3 file"));
        }
        let tensor_count = reader.u64()? as usize;
        let metadata_count = reader.u64()? as usize;
        if tensor_count > 4096 || metadata_count > 256 {
            return Err(invalid(
                "too many GGUF tensors or metadata keys for the MVP",
            ));
        }
        let mut metadata = HashMap::with_capacity(metadata_count);
        for _ in 0..metadata_count {
            let key = reader.string()?;
            let kind = reader.u32()?;
            if key.is_empty() || metadata.insert(key, reader.value(kind, false)?).is_some() {
                return Err(invalid(format!(
                    "empty or duplicate GGUF metadata key: {key}"
                )));
            }
        }
        if metadata
            .get("general.alignment")
            .is_some_and(|v| *v != Value::U32(32))
        {
            return Err(Error::new(
                "unsupported_model",
                "expected 32-byte GGUF tensor alignment",
            ));
        }

        let mut entries = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = reader.string()?;
            let dimensions = reader.u32()?;
            if name.is_empty() || !(1..=2).contains(&dimensions) {
                return Err(invalid("invalid GGUF tensor name or rank"));
            }
            let columns = reader.u64()? as usize;
            let rows = if dimensions == 2 {
                reader.u64()? as usize
            } else {
                1
            };
            let dtype = match reader.u32()? {
                0 => DType::F32,
                1 => DType::F16,
                8 => DType::Q8,
                14 => DType::Q6K,
                30 => DType::BF16,
                _ => {
                    return Err(Error::new(
                        "unsupported_quantization",
                        format!("unsupported GGUF tensor type: {name}"),
                    ));
                }
            };
            let offset = reader.u64()? as usize;
            if columns == 0 || rows == 0 {
                return Err(invalid(format!("zero tensor dimension: {name}")));
            }
            if (dtype == DType::Q8 && !columns.is_multiple_of(32))
                || (dtype == DType::Q6K && !columns.is_multiple_of(256))
            {
                return Err(invalid(format!("incomplete quantization block: {name}")));
            }
            let stride = dtype.row_bytes(columns);
            let len = stride
                .and_then(|n| n.checked_mul(rows))
                .ok_or_else(size_overflow)?;
            entries.push((
                name,
                Tensor {
                    columns,
                    rows,
                    dimensions,
                    dtype,
                    offset,
                    len,
                },
            ));
        }

        let data_offset = (reader.position + 31) & !31;
        let data_len = bytes
            .len()
            .checked_sub(data_offset)
            .ok_or_else(|| invalid("GGUF tensor data is missing"))?;
        entries.sort_unstable_by_key(|(_, tensor)| tensor.offset);
        let mut tensors = HashMap::with_capacity(tensor_count);
        let mut previous_end = 0;
        for (name, mut tensor) in entries {
            if !tensor.offset.is_multiple_of(32)
                || tensor.offset < previous_end
                || tensor.offset > data_len
                || tensor.len > data_len - tensor.offset
            {
                return Err(invalid(format!(
                    "unaligned, overlapping or out-of-range tensor: {name}"
                )));
            }
            previous_end = tensor.offset + tensor.len;
            tensor.offset += data_offset;
            if tensors.insert(name, tensor).is_some() {
                return Err(invalid(format!("duplicate tensor: {name}")));
            }
        }
        Ok(Self { metadata, tensors })
    }

    pub fn require(&self, key: &str, value: Value<'_>) -> Result<()> {
        if self.metadata.get(key) != Some(&value) {
            return Err(Error::new(
                "unsupported_model",
                format!("missing or unexpected GGUF metadata: {key}"),
            ));
        }
        Ok(())
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn checked_tensor(
        &self,
        name: &str,
        columns: usize,
        rows: usize,
        rank: u32,
        types: &[DType],
    ) -> Result<Tensor> {
        let tensor = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::new("unsupported_model", format!("missing tensor: {name}")))?;
        if tensor.dimensions != rank
            || tensor.columns != columns
            || tensor.rows != rows
            || !types.contains(&tensor.dtype)
        {
            return Err(Error::new(
                "unsupported_model",
                format!("unexpected tensor shape or type: {name}"),
            ));
        }
        Ok(*tensor)
    }

    pub fn tensor(&self, name: &str, columns: usize, rows: usize, dtype: DType) -> Result<Tensor> {
        let tensor = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::new("unsupported_model", format!("missing tensor: {name}")))?;
        let rank = if dtype == DType::F32 { 1 } else { 2 };
        if tensor.dimensions != rank
            || tensor.columns != columns
            || tensor.rows != rows
            || tensor.dtype != dtype
        {
            return Err(Error::new(
                "unsupported_model",
                format!("unexpected tensor shape or type: {name}"),
            ));
        }
        Ok(*tensor)
    }
}
