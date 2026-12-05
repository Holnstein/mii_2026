use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal};

use crate::error::Lab2Error;
use crate::EnsembleConfig;

/// GOE: симметричная матрица B = A + A^T, где A ~ N(0, 1) (см. lab2, разд. 1.3).
/// Для более «чистого» GOE с единичным СКО на диагонали/√2 off-diag можно
/// масштабировать — уточнить по методичке при реализации.
pub fn generate_goe_matrix(
    n: usize,
    rng: &mut StdRng,
) -> Result<DMatrix<f64>, Lab2Error> {
    if n == 0 {
        return Err(Lab2Error::InvalidSize);
    }

    let normal = Normal::new(0.0, 1.0).map_err(|e| Lab2Error::PlotFailed(e.to_string()))?;
    let mut a = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            a[(i, j)] = normal.sample(rng);
        }
    }

    let b = &a + a.transpose();
    if b.iter().all(|x| x.is_finite()) {
        Ok(b)
    } else {
        Err(Lab2Error::NonFiniteElements)
    }
}

/// Генерирует симметричную матрицу с независимыми элементами,
/// принимающими значения -1 и +1 с вероятностями 1/2.
///
/// Каждый элемент диагонали и верхнего треугольника генерируется
/// независимо. Нижний треугольник заполняется симметрично.
pub fn generate_sign_matrix(
    n: usize,
    rng: &mut StdRng,
) -> Result<DMatrix<f64>, Lab2Error> {
    if n == 0 {
        return Err(Lab2Error::InvalidSize);
    }

    let mut a = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let value = if rng.random_bool(0.5) {
                1.0
            } else {
                -1.0
            };

            a[(i, j)] = value;
            a[(j, i)] = value;
        }
    }

    if a.iter().all(|x| x.is_finite()) {
        Ok(a)
    } else {
        Err(Lab2Error::NonFiniteElements)
    }
}

pub fn generate_goe(config: &EnsembleConfig) -> Result<Vec<DMatrix<f64>>, Lab2Error> {
    build_ensemble(config, generate_goe_matrix)
}

pub fn generate_sign_ensemble(config: &EnsembleConfig) -> Result<Vec<DMatrix<f64>>, Lab2Error> {
    build_ensemble(config, generate_sign_matrix)
}

fn build_ensemble(
    config: &EnsembleConfig,
    generator: fn(usize, &mut StdRng) -> Result<DMatrix<f64>, Lab2Error>,
) -> Result<Vec<DMatrix<f64>>, Lab2Error> {
    if config.size == 0 {
        return Err(Lab2Error::InvalidSize);
    }
    if config.count == 0 {
        return Err(Lab2Error::EmptyEnsemble);
    }

    let mut rng = StdRng::seed_from_u64(42);
    let mut out = Vec::with_capacity(config.count);
    for _ in 0..config.count {
        out.push(generator(config.size, &mut rng)?);
    }
    Ok(out)
}

