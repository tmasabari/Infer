use std::{fmt, io};

#[derive(Debug)]
pub struct Error {
    pub code: &'static str,
    message: String,
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    pub fn io(code: &'static str, action: &str, source: io::Error) -> Self {
        Self::new(code, format!("{action}: {source}"))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

impl std::error::Error for Error {}

pub(crate) fn size_overflow() -> Error {
    Error::new("size_overflow", "byte size overflows the address space")
}

pub(crate) fn zeroed(count: usize) -> Result<Vec<f32>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|e| Error::new("out_of_memory", e.to_string()))?;
    values.resize(count, 0.0);
    Ok(values)
}
