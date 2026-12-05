use plotters::prelude::*;

use crate::error::Lab2Error;
use crate::wigner::wigner_surmise;

const N_BINS: usize = 40;
const S_MAX: f64 = 4.0;

/// Гистограмма нормированных разностей + поверх кривая Вигнера (15)
/// на одном холсте (п.5 и п.7 задания).
pub fn plot_histogram_with_wigner(
    samples: &[f64],
    out_path: &str,
) -> Result<(), Lab2Error> {
    if samples.is_empty() {
        return Err(Lab2Error::EmptyEnsemble);
    }
    if !samples.iter().all(|x| x.is_finite() && *x >= 0.0) {
        return Err(Lab2Error::NonFiniteElements);
    }

    let max_sample = samples.iter().copied().fold(0.0_f64, f64::max);
    let x_max = S_MAX.max(max_sample * 1.05);

    let bin_width = x_max / N_BINS as f64;
    let n = samples.len() as f64;
    let contribution = 1.0 / (n * bin_width);

    let mut densities = vec![0.0_f64; N_BINS];
    for &s in samples {
        let idx = ((s / bin_width) as usize).min(N_BINS - 1);
        densities[idx] += contribution;
    }

    let wigner_peak = (0..=200)
        .map(|i| wigner_surmise(x_max * f64::from(i as u32) / 200.0))
        .fold(0.0_f64, f64::max);
    let hist_peak = densities.iter().copied().fold(0.0_f64, f64::max);
    let y_max = (hist_peak.max(wigner_peak) * 1.15_f64).max(0.1);

    let root = BitMapBackend::new(out_path, (1024, 768)).into_drawing_area();
    root.fill(&WHITE)
        .map_err(|e| Lab2Error::PlotFailed(e.to_string()))?;

    let mut chart = ChartBuilder::on(&root)
        .caption("Wigner surmise vs histogram", ("sans-serif", 28))
        .margin(12)
        .x_label_area_size(40)
        .y_label_area_size(50)
        .build_cartesian_2d(0.0_f64..x_max, 0.0_f64..y_max)
        .map_err(|e| Lab2Error::PlotFailed(e.to_string()))?;

    chart
        .configure_mesh()
        .x_desc("s")
        .y_desc("density")
        .draw()
        .map_err(|e| Lab2Error::PlotFailed(e.to_string()))?;

    let bars: Vec<(f64, f64)> = densities
        .iter()
        .enumerate()
        .map(|(i, &d)| ((i as f64 + 0.5) * bin_width, d))
        .collect();

    chart
        .draw_series(bars.iter().map(|&(x, d)| {
            Rectangle::new(
                [
                    (x - bin_width * 0.45, 0.0),
                    (x + bin_width * 0.45, d),
                ],
                BLUE.mix(0.45).filled(),
            )
        }))
        .map_err(|e| Lab2Error::PlotFailed(e.to_string()))?
        .label("histogram")
        .legend(|(x, y)| {
            Rectangle::new([(x, y - 5), (x + 12, y + 5)], BLUE.mix(0.45).filled())
        });

    let curve: Vec<(f64, f64)> = (0..=400)
        .map(|i| {
            let s = x_max * f64::from(i as u32) / 400.0;
            (s, wigner_surmise(s))
        })
        .collect();

    chart
        .draw_series(LineSeries::new(curve, RED.stroke_width(2)))
        .map_err(|e| Lab2Error::PlotFailed(e.to_string()))?
        .label("Wigner (15)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 16, y)], RED.stroke_width(2)));

    chart
        .configure_series_labels()
        .background_style(WHITE.mix(0.8))
        .border_style(BLACK)
        .draw()
        .map_err(|e| Lab2Error::PlotFailed(e.to_string()))?;

    root.present()
        .map_err(|e| Lab2Error::PlotFailed(e.to_string()))?;
    Ok(())
}
