"""Лабораторная работа 3: множественная линейная регрессия logP ~ дескрипторы.

Запуск: python main.py
Результаты сохраняются в папку lab3_results/.
"""

from pathlib import Path

import pandas as pd

from data import load_dataset, substance_names
from diagnostics import (
    homoscedasticity_verdict,
    normality_verdict,
    run_diagnostics,
)
from plots import build_all_plots
from regression import (
    coefficients_table,
    confidence_intervals_table,
    fit_ols,
    model_quality,
    residuals_table,
    standardized_coefficients,
)

INPUT_FILE = "lipo.csv"
OUTPUT_DIR = Path("lab3_results")
ALPHA = 0.05


def write_text_report(
    path: Path,
    quality: dict,
    coef: pd.DataFrame,
    ci: pd.DataFrame,
    diag,
    vif: pd.DataFrame,
    std_coef: pd.DataFrame,
    model_summary: str,
) -> None:
    """Сохраняет сводный текстовый отчёт по расчётам."""
    with path.open("w", encoding="utf-8") as f:
        f.write("ЛАБОРАТОРНАЯ РАБОТА №3\n")
        f.write("Множественная линейная регрессия\n\n")

        f.write("ИСХОДНЫЕ ДАННЫЕ\n")
        f.write(f"Количество наблюдений: {quality['n']}\n")
        f.write(f"Количество регрессоров: {quality['p']}\n")
        f.write(f"Остаточные степени свободы: {quality['df_resid']:.0f}\n\n")

        f.write("КОЭФФИЦИЕНТЫ РЕГРЕССИИ\n")
        f.write(coef.to_string())
        f.write("\n\n")

        f.write("ДОВЕРИТЕЛЬНЫЕ ИНТЕРВАЛЫ (95%)\n")
        f.write(ci.to_string())
        f.write("\n\n")

        f.write("ОЦЕНКА МОДЕЛИ\n")
        f.write(f"R2 = {quality['r2']:.6f}\n")
        f.write(f"Adjusted R2 = {quality['r2_adj']:.6f}\n")
        f.write(f"s2 = {quality['s2']:.6f}\n")
        f.write(f"s = {quality['s']:.6f}\n")
        f.write(f"F = {quality['f']:.6f}\n")
        f.write(f"p(F) = {quality['f_pvalue']:.8e}\n\n")

        f.write("ТЕСТЫ\n")
        f.write(f"Shapiro-Wilk: W = {diag.shapiro_w:.6f}, p = {diag.shapiro_p:.6f}\n")
        f.write(f"Breusch-Pagan: LM = {diag.bp_lm:.6f}, p = {diag.bp_lm_p:.6f}\n")
        f.write(f"RESET: F = {diag.reset_f:.6f}, p = {diag.reset_p:.6f}\n")
        f.write(f"Durbin-Watson = {diag.durbin_watson:.6f}\n")
        f.write(
            f"Наибольший |остаток| = {diag.max_abs_residual:.6f} "
            f"({diag.max_residual_name})\n\n"
        )

        f.write("МУЛЬТИКОЛЛИНЕАРНОСТЬ (VIF)\n")
        f.write(vif.to_string())
        f.write("\n\n")

        f.write("СТАНДАРТИЗОВАННЫЕ КОЭФФИЦИЕНТЫ\n")
        f.write(std_coef.to_string())
        f.write("\n\n")

        f.write("ПОЛНАЯ СВОДКА МОДЕЛИ\n")
        f.write(model_summary)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    raw = pd.read_csv(INPUT_FILE)
    x, y, features = load_dataset(INPUT_FILE)
    names = substance_names(raw, len(y))

    print("Исходные данные:")
    print(raw.head())
    print(f"\nРазмер таблицы: {raw.shape}")
    print(f"Наблюдений: {len(y)}, регрессоров: {len(features)}")

    result = fit_ols(x, y, features)
    quality = model_quality(result)
    coef = coefficients_table(result, alpha=ALPHA)
    ci = confidence_intervals_table(result, alpha=ALPHA)
    res_tab = residuals_table(result, names, y)
    std_coef = standardized_coefficients(x, y, features)
    diag = run_diagnostics(result, names)

    coef.to_csv(OUTPUT_DIR / "coefficients.csv", encoding="utf-8-sig")
    ci.to_csv(OUTPUT_DIR / "confidence_intervals.csv", encoding="utf-8-sig")
    res_tab.to_csv(OUTPUT_DIR / "residuals.csv", index=False, encoding="utf-8-sig")
    std_coef.to_csv(
        OUTPUT_DIR / "standardized_coefficients.csv",
        index=False,
        encoding="utf-8-sig",
    )
    diag.vif_table.to_csv(
        OUTPUT_DIR / "vif.csv", index=False, encoding="utf-8-sig"
    )

    print("\n========== РЕГРЕССИЯ ==========")
    print(result.model.summary())

    print("\n========== КАЧЕСТВО МОДЕЛИ ==========")
    print(f"R²: {quality['r2']:.6f}")
    print(f"Скорректированный R²: {quality['r2_adj']:.6f}")
    print(f"Дисперсия ошибки s²: {quality['s2']:.6f}")
    print(f"Стандартная ошибка s: {quality['s']:.6f}")
    print(f"F: {quality['f']:.6f}, p(F): {quality['f_pvalue']:.8e}")

    print("\n========== ЗНАЧИМЫЕ КОЭФФИЦИЕНТЫ ==========")
    print(coef[coef["Значимость"] == "Значим"])

    print("\n========== ВКЛАД РЕГРЕССОРОВ ==========")
    print(std_coef)

    print("\n========== ДИАГНОСТИКА ==========")
    print(f"Shapiro-Wilk p = {diag.shapiro_p:.6f} — {normality_verdict(diag.shapiro_p)}")
    print(
        f"Breusch-Pagan p = {diag.bp_lm_p:.6f} — "
        f"{homoscedasticity_verdict(diag.bp_lm_p)}"
    )
    print(f"RESET p = {diag.reset_p:.6f}")
    print(f"Durbin-Watson = {diag.durbin_watson:.6f}")
    print(
        f"Наибольший |остаток|: {diag.max_abs_residual:.4f} "
        f"({diag.max_residual_name})"
    )

    print("\n========== VIF ==========")
    print(diag.vif_table)

    plot_paths = build_all_plots(
        result,
        diag.vif_table,
        actual=y.to_numpy(),
        predicted=result.predicted.to_numpy(),
        out_dir=OUTPUT_DIR,
    )

    write_text_report(
        OUTPUT_DIR / "report.txt",
        quality,
        coef,
        ci,
        diag,
        diag.vif_table,
        std_coef,
        result.model.summary().as_text(),
    )

    print("\nРАСЧЁТЫ ЗАВЕРШЕНЫ")
    print(f"Результаты: {OUTPUT_DIR.resolve()}")
    for p in plot_paths:
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
