pub mod ensemble;
pub mod error;
pub mod gaps;
pub mod plot;
pub mod spectrum;
pub mod wigner;

pub use ensemble::{generate_goe, generate_sign_ensemble};
pub use error::Lab2Error;
pub use gaps::{gaps_for_ensemble, neighbor_gaps, normalize_mean_unit};
pub use plot::plot_histogram_with_wigner;
pub use spectrum::sorted_eigenvalues;
pub use wigner::wigner_surmise;

/// Параметры одного ансамбля (п.1–3 задания).
#[derive(Debug, Clone, Copy)]
pub struct EnsembleConfig {
    /// n для матриц n×n (2, 4 или 16).
    pub size: usize,
    /// Число матриц в ансамбле (>= 1000 по заданию).
    pub count: usize,
    /// Индекс пары k: берём разность λ_{k+1} − λ_k (одинаковый k для ансамбля).
    pub gap_index: usize,
}

impl EnsembleConfig {
    #[must_use]
    pub fn new(size: usize, count: usize, gap_index: usize) -> Self {
        Self {
            size,
            count,
            gap_index,
        }
    }
}

