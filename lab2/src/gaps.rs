use crate::error::Lab2Error;

/// Разность фиксированной пары соседних собственных значений: λ_{k+1} − λ_k.
/// `eigs` должны быть отсортированы по возрастанию; k одинаков для всех
/// матриц ансамбля (см. сноску 3 методички).
pub fn neighbor_gaps(eigs: &[f64], k: usize) -> Result<Vec<f64>, Lab2Error> {
    if eigs.len() < 2 {
        return Err(Lab2Error::InvalidPairIndex);
    }
    if k >= eigs.len() - 1 {
        return Err(Lab2Error::InvalidPairIndex);
    }
    if !eigs.iter().all(|x| x.is_finite()) {
        return Err(Lab2Error::NonFiniteElements);
    }

    let gap = eigs[k + 1] - eigs[k];
    Ok(vec![gap])
}

/// Собирает разности λ_{k+1} − λ_k для всех матриц ансамбля.
pub fn gaps_for_ensemble(
    spectra: &[Vec<f64>],
    k: usize,
) -> Result<Vec<f64>, Lab2Error> {
    if spectra.is_empty() {
        return Err(Lab2Error::EmptyEnsemble);
    }
    let mut gaps = Vec::with_capacity(spectra.len());
    for eigs in spectra {
        let g = neighbor_gaps(eigs, k)?;
        gaps.extend(g);
    }
    Ok(gaps)
}

/// Нормировка: каждый gap делится на среднее, чтобы ⟨s⟩ = 1 (п.4 задания).
pub fn normalize_mean_unit(gaps: &[f64]) -> Result<Vec<f64>, Lab2Error> {
    if gaps.is_empty() {
        return Err(Lab2Error::EmptyEnsemble);
    }
    if !gaps.iter().all(|x| x.is_finite()) {
        return Err(Lab2Error::NonFiniteElements);
    }

    let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
    if mean == 0.0 || !mean.is_finite() {
        return Err(Lab2Error::NonFiniteElements);
    }

    let scale = 1.0 / mean;
    Ok(gaps.iter().map(|g| g * scale).collect())
}
