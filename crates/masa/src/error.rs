use crate::Stage;
use std::fmt;

/// A failure from the inference API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// That stage has a type in this crate and no working forward pass.
    NotImplemented { stage: Stage },
    /// Parallel tracker inputs disagreed on length.
    Shape { what: &'static str, expected: usize, got: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotImplemented { stage } => {
                write!(f, "{} is not implemented", stage.name())
            }
            Error::Shape { what, expected, got } => {
                write!(f, "{what} has length {got}, expected {expected}")
            }
        }
    }
}

impl std::error::Error for Error {}
