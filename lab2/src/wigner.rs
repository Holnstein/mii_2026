/// Догадка Вигнера, формула (15) методички:
/// ρ(s) = (πs/2) · exp(−πs²/4),  s ≥ 0.
#[must_use]
pub fn wigner_surmise(s: f64) -> f64 {
    if s < 0.0 {
        return 0.0;
    }
    let pi = std::f64::consts::PI;
    (pi * s / 2.0) * (-(pi * s * s) / 4.0).exp()
}

