use std::error::Error;
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Lab2Error {
    InvalidSize,
    InvalidPairIndex,
    NonFiniteElements,
    EmptyEnsemble,
    PlotFailed(String),
}

impl fmt::Display for Lab2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSize => write!(f, "размер матрицы должен быть >= 1"),
            Self::InvalidPairIndex => write!(
                f,
                "индекс пары k некорректен: нужно как минимум k+2 собственных значения"
            ),
            Self::NonFiniteElements => write!(f, "матрица содержит NaN или Inf"),
            Self::EmptyEnsemble => write!(f, "ансамбль пуст"),
            Self::PlotFailed(msg) => write!(f, "не удалось построить график: {msg}"),
        }
    }
}

impl Error for Lab2Error {}
