use std::io;

use lab2::{
    generate_goe, generate_sign_ensemble, gaps_for_ensemble, normalize_mean_unit,
    plot_histogram_with_wigner, sorted_eigenvalues, wigner_surmise, EnsembleConfig,
    Lab2Error,
};

fn read_line(prompt: &str) -> Result<String, io::Error> {
    println!("{prompt}");
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    Ok(line)
}

/// Читает usize, повторяя запрос, пока значение не пройдёт `validate`.
/// При ошибке печатает `hint` с допустимым диапазоном/примерами.
fn read_usize_until(prompt: &str, hint: &str, validate: &dyn Fn(usize) -> bool) -> usize {
    loop {
        let line = match read_line(prompt) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("ошибка чтения: {e}. Попробуйте ещё раз.");
                continue;
            }
        };

        match line.trim().parse::<usize>() {
            Ok(value) if validate(value) => return value,
            Ok(value) => {
                eprintln!("Недопустимое значение: {value}. {hint}");
            }
            Err(_) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    eprintln!("Пустой ввод. {hint}");
                } else {
                    eprintln!("«{trimmed}» — не целое число ≥ 0. {hint}");
                }
            }
        }
    }
}

fn read_menu_choice() -> usize {
    read_usize_until(
        "Выберите пункт (1/2/3): ",
        "Допустимо: 1 — GOE, 2 — ±1, 3 — выход.",
        &|v| (1..=3).contains(&v),
    )
}

fn read_size() -> usize {
    read_usize_until(
        "Размерность n (2, 4 или 16): ",
        "Допустимые размерности: 2, 4 или 16.",
        &|v| matches!(v, 2 | 4 | 16),
    )
}

fn read_count() -> usize {
    read_usize_until(
        "Число матриц в ансамбле: ",
        "По заданию нужно не меньше 1000 (например, 1000, 2000, 5000).",
        &|v| v >= 1000,
    )
}

/// k: берём λ_{k+1} − λ_k; при размере n значений n штук → k ∈ [0, n−2].
fn read_gap_index(size: usize) -> usize {
    let max_k = size - 2;
    let hint = format!(
        "Для матрицы {size}×{size} собственных значений: {size}. \
         Допустимый k: от 0 до {max_k} включительно \
         (берётся пара λ[k+1]−λ[k], нужны оба индекса < {size}). \
         Например, k=0 — разность двух наименьших."
    );
    read_usize_until(
        &format!("Индекс пары k (0..={max_k}): "),
        &hint,
        &|v| v <= max_k,
    )
}

fn run_pipeline(label: &str, matrices: Vec<nalgebra::DMatrix<f64>>, k: usize, out: &str) {
    println!("\n=== {label} ===");

    let mut spectra = Vec::with_capacity(matrices.len());
    for (i, m) in matrices.iter().enumerate() {
        match sorted_eigenvalues(m) {
            Ok(eigs) => spectra.push(eigs),
            Err(e) => {
                eprintln!("матрица #{i}: ошибка спектра: {e}");
                return;
            }
        }
    }

    let gaps = match gaps_for_ensemble(&spectra, k) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("ошибка разностей: {e}");
            return;
        }
    };

    let normalized = match normalize_mean_unit(&gaps) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("ошибка нормировки: {e}");
            return;
        }
    };

    let mean: f64 = normalized.iter().sum::<f64>() / normalized.len() as f64;
    println!(
        "матриц: {}, пар: k={k}, среднее после нормировки = {mean:.6}",
        normalized.len()
    );
    println!(
        "ρ_Wigner(1) = {:.4} (справочно, формула 15)",
        wigner_surmise(1.0)
    );

    if let Err(e) = plot_histogram_with_wigner(&normalized, out) {
        eprintln!("график: {e}");
    } else {
        println!("сохранено: {out}");
    }
}

fn main() {
    println!("Лаб. работа 2: свойства случайных матриц");
    println!("1 — гауссов ансамбль (GOE), 2 — ансамбль ±1, 3 — выход");

    let choice = read_menu_choice();
    if choice == 3 {
        println!("Выход.");
        return;
    }

    let size = read_size();
    let count = read_count();
    let gap_index = read_gap_index(size);

    let config = EnsembleConfig::new(size, count, gap_index);

    let result: Result<(), Lab2Error> = match choice {
        1 => generate_goe(&config).map(|matrices| {
            run_pipeline(
                "GOE (гаусс)",
                matrices,
                gap_index,
                &format!("goe_{size}x{size}.png"),
            );
        }),
        2 => generate_sign_ensemble(&config).map(|matrices| {
            run_pipeline(
                "±1",
                matrices,
                gap_index,
                &format!("sign_{size}x{size}.png"),
            );
        }),
        other => {
            eprintln!("пункт меню должен быть 1, 2 или 3, получено {other}");
            Ok(())
        }
    };

    if let Err(e) = result {
        eprintln!("ошибка: {e}");
    }
}
