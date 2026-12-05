use nalgebra::DMatrix;

use crate::error::Lab2Error;

/// Собственные значения действительной симметричной матрицы, отсортированные
/// по возрастанию. Использует встроенный спектр симметричной матрицы nalgebra.
pub fn sorted_eigenvalues(a: &DMatrix<f64>) -> Result<Vec<f64>, Lab2Error> {
    if a.nrows() == 0 || a.nrows() != a.ncols() {
        return Err(Lab2Error::InvalidSize);
    }
    if !a.iter().all(|x| x.is_finite()) {
        return Err(Lab2Error::NonFiniteElements);
    }

    let mut eig: Vec<f64> = a.symmetric_eigenvalues().iter().copied().collect();
    eig.sort_by(|x: &f64, y: &f64| {
        x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(eig)
}

