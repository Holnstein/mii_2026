"""Лабораторная работа 4: двухслойный перцептрон для logP.

Запуск: python main.py
Результаты: lab4_results/
"""

from pathlib import Path

import numpy as np
import pandas as pd

from comparison import fit_ols_reference, fit_sklearn_mlp, metrics_rows
from data import load_dataset, standardize, substance_names
from metrics import residual_s_linear, regression_metrics
from perceptron import feature_importance, train_perceptron
from plots import build_all_plots

INPUT_FILE = "lipo.csv"
OUTPUT_DIR = Path("lab4_results")
HIDDEN_SIZES = [2, 4, 8, 16, 32]
LEARNING_RATE = 0.05
DELTA = 1e-8
MAX_ITER = 50_000
SEED = 42
DECAY = 0.995


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    raw = pd.read_csv(INPUT_FILE)
    x_df, y, features = load_dataset(INPUT_FILE)
    names = substance_names(raw, len(y))

    x_std, mean, std = standardize(x_df)
    y_arr = y.to_numpy(dtype=float)

    print("Исходные данные:")
    print(f"  наблюдений: {len(y_arr)}, регрессоров: {len(features)}")
    print(f"  ε = {LEARNING_RATE}, δ = {DELTA}, max_iter = {MAX_ITER}")

    # --- Линейная референсная модель (как в ЛР 3) ---
    ols = fit_ols_reference(x_std, y_arr)
    # На стандартизованных X R² и s те же, что на исходных (аффинное преобразование)
    ols_raw = fit_ols_reference(x_df.to_numpy(dtype=float), y_arr)

    # --- Ручной GD: h = 2,4,8,16,32 ---
    manual: dict[int, object] = {}
    histories: dict[int, list[float]] = {}
    for h in HIDDEN_SIZES:
        res = train_perceptron(
            x_std,
            y_arr,
            hidden=h,
            learning_rate=LEARNING_RATE,
            delta=DELTA,
            max_iter=MAX_ITER,
            seed=SEED,
            schedule="constant",
        )
        manual[h] = res
        histories[h] = res.history.losses
        status = "сошёлся" if res.history.converged else "не сошёлся (max_iter)"
        print(
            f"  h={h:2d}: итераций={res.history.iterations:5d} ({status}), "
            f"MSE={res.history.final_loss:.6f}, R²={res.r2:.4f}, s={res.s_linear:.4f}"
        )

    # --- Убывающая скорость обучения ---
    lr_decay_histories: dict[int, list[float]] = {}
    lr_constant_histories: dict[int, list[float]] = {}
    decay_results: dict[int, object] = {}
    for h in HIDDEN_SIZES:
        res_d = train_perceptron(
            x_std,
            y_arr,
            hidden=h,
            learning_rate=LEARNING_RATE,
            delta=DELTA,
            max_iter=MAX_ITER,
            seed=SEED,
            schedule="decay",
            decay=DECAY,
        )
        decay_results[h] = res_d
        lr_decay_histories[h] = res_d.history.losses
        lr_constant_histories[h] = histories[h]
        print(
            f"  decay h={h:2d}: итераций={res_d.history.iterations:5d}, "
            f"MSE={res_d.history.final_loss:.6f}, R²={res_d.r2:.4f}"
        )

    # --- sklearn MLPRegressor ---
    sklearn_fits: dict[int, object] = {}
    for h in HIDDEN_SIZES:
        fit = fit_sklearn_mlp(
            x_std,
            y_arr,
            hidden=h,
            seed=SEED,
            max_iter=MAX_ITER,
            learning_rate_init=LEARNING_RATE,
            tol=DELTA,
        )
        sklearn_fits[h] = fit
        print(f"  sklearn h={h:2d}: n_iter={fit.n_iter}, R²={fit.r2:.4f}, s={fit.s_linear:.4f}")

    # --- Метрики ---
    best_h = max(HIDDEN_SIZES, key=lambda h: manual[h].r2)
    best = manual[best_h]
    print(f"\nЛучший ручной GD: h={best_h}, R²={best.r2:.4f}")

    metrics = metrics_rows(y_arr, manual, sklearn_fits, ols_raw)
    print("\n", metrics.to_string(index=False))

    # --- Вклад признаков (лучшая модель) ---
    imp_vals = feature_importance(x_std, best.w1, best.b1, best.w2)
    importance = (
        pd.DataFrame({"Дескриптор": features, "Важность": imp_vals})
        .sort_values("Важность", ascending=False)
        .reset_index(drop=True)
    )
    print("\nВклад дескрипторов (|∂ŷ/∂x|):")
    print(importance.to_string(index=False))

    # --- Сравнение с ЛР 3 (из lab3_results, если есть) ---
    lab3_r2 = 0.837989
    lab3_s = 0.768742
    lab3_s2 = 0.590964
    lab3_f = 12.284531
    lab3_std = None
    std_path = Path("..") / "lab3" / "lab3_results" / "standardized_coefficients.csv"
    if std_path.exists():
        lab3_std = pd.read_csv(std_path)

    lab3_metrics = {
        "r2": lab3_r2,
        "rmse": ols_raw["rmse"],
        "s": lab3_s,
        "mae": float(np.mean(np.abs(y_arr - ols_raw["y_pred"]))),
    }
    lab4_best_metrics = {
        "r2": best.r2,
        "rmse": best.rmse,
        "s_linear": best.s_linear,
        "mae": best.mae,
    }

    # --- Сводная таблица итераций ---
    iter_rows = []
    for h in HIDDEN_SIZES:
        r = manual[h]
        rd = decay_results[h]
        sk = sklearn_fits[h]
        iter_rows.append(
            {
                "Модель": "Перцептрон (ручной GD)",
                "Скрытый слой": h,
                "Итерации": r.history.iterations,
                "Сошёлся": "да" if r.history.converged else "нет",
                "Итоговый MSE": r.history.final_loss,
                "R²": r.r2,
                "ε": LEARNING_RATE,
                "Расписание": "constant",
            }
        )
        iter_rows.append(
            {
                "Модель": "Перцептрон (ручной GD)",
                "Скрытый слой": h,
                "Итерации": rd.history.iterations,
                "Сошёлся": "да" if rd.history.converged else "нет",
                "Итоговый MSE": rd.history.final_loss,
                "R²": rd.r2,
                "ε": LEARNING_RATE,
                "Расписание": f"decay×{DECAY}",
            }
        )
        iter_rows.append(
            {
                "Модель": "MLPRegressor (sklearn)",
                "Скрытый слой": h,
                "Итерации": sk.n_iter,
                "Сошёлся": "да",
                "Итоговый MSE": float(np.mean((y_arr - sk.y_pred) ** 2)),
                "R²": sk.r2,
                "ε": LEARNING_RATE,
                "Расписание": "adaptive",
            }
        )
    summary = pd.DataFrame(iter_rows)

    # --- Сохранение ---
    metrics.to_csv(OUTPUT_DIR / "metrics_comparison.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUTPUT_DIR / "training_summary.csv", index=False, encoding="utf-8-sig")
    importance.to_csv(
        OUTPUT_DIR / "feature_importance.csv", index=False, encoding="utf-8-sig"
    )

    pred_df = pd.DataFrame(
        {
            "Вещество": names.to_numpy(),
            "Фактический logP": y_arr,
            "Предсказанный logP": best.y_pred,
            "Остаток": y_arr - best.y_pred,
        }
    )
    pred_df.to_csv(
        OUTPUT_DIR / "predictions_best.csv", index=False, encoding="utf-8-sig"
    )

    coef_rows = []
    for h in HIDDEN_SIZES:
        r = manual[h]
        for i in range(r.hidden):
            for j, feat in enumerate(features):
                coef_rows.append(
                    {
                        "Скрытый слой": h,
                        "Нейрон": i + 1,
                        "Признак": feat,
                        "w1": r.w1[i, j],
                    }
                )
        for i in range(r.hidden):
            coef_rows.append(
                {"Скрытый слой": h, "Нейрон": i + 1, "Признак": "(bias b1)", "w1": r.b1[i]}
            )
            coef_rows.append(
                {"Скрытый слой": h, "Нейрон": i + 1, "Признак": "w2", "w1": r.w2[i]}
            )
        coef_rows.append(
            {"Скрытый слой": h, "Нейрон": "—", "Признак": "(bias b2)", "w1": r.b2}
        )
    pd.DataFrame(coef_rows).to_csv(
        OUTPUT_DIR / "weights.csv", index=False, encoding="utf-8-sig"
    )

    # --- Текстовый отчёт ---
    write_report(
        OUTPUT_DIR / "report.txt",
        ols_raw,
        manual,
        decay_results,
        sklearn_fits,
        metrics,
        summary,
        importance,
        best_h,
        features,
        lab3_r2,
        lab3_s,
        lab3_s2,
        lab3_f,
        lab3_std,
    )

    # --- Графики ---
    paths = build_all_plots(
        out_dir=OUTPUT_DIR,
        actual=y_arr,
        pred_best=best.y_pred,
        histories=histories,
        summary=summary,
        metrics=metrics,
        importance=importance,
        lr_constant=lr_constant_histories,
        lr_decay=lr_decay_histories,
        lab3_metrics=lab3_metrics,
        lab4_best=lab4_best_metrics,
    )

    print("\n========== СРАВНЕНИЕ С ЛР 3 ==========")
    print(f"ЛР 3:  R²={lab3_r2:.4f}, s={lab3_s:.4f}, s²={lab3_s2:.4f}, F={lab3_f:.4f}")
    print(
        f"ЛР 4:  R²={best.r2:.4f}, s={best.s_linear:.4f}, "
        f"RMSE={best.rmse:.4f}, h={best_h}"
    )
    if lab3_std is not None:
        print("\nТоп-5 стандартизованных коэффициентов ЛР 3:")
        print(lab3_std.head(5).to_string(index=False))
    print("\nТоп-5 важных признаков перцептрона:")
    print(importance.head(5).to_string(index=False))

    print("\nРАСЧЁТЫ ЗАВЕРШЕНЫ")
    print(f"Результаты: {OUTPUT_DIR.resolve()}")
    for p in paths:
        print(f"  - {p.name}")


def write_report(
    path: Path,
    ols: dict,
    manual: dict,
    decay: dict,
    sklearn_fits: dict,
    metrics: pd.DataFrame,
    summary: pd.DataFrame,
    importance: pd.DataFrame,
    best_h: int,
    features: list[str],
    lab3_r2: float,
    lab3_s: float,
    lab3_s2: float,
    lab3_f: float,
    lab3_std: pd.DataFrame | None,
) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("ЛАБОРАТОРНАЯ РАБОТА №4\n")
        f.write("Двухслойный перцептрон: logP ~ 24 дескриптора\n\n")

        f.write("ПАРАМЕТРЫ ОБУЧЕНИЯ\n")
        f.write(f"Скрытые слои: {HIDDEN_SIZES}\n")
        f.write(f"Скорость обучения ε0 = {LEARNING_RATE}\n")
        f.write(f"Точность δ = {DELTA}\n")
        f.write(f"Макс. итераций = {MAX_ITER}\n")
        f.write(f"Сид инициализации = {SEED}\n")
        f.write(f"Убывание ε: ×{DECAY} на итерацию\n\n")

        f.write("ОБУЧЕНИЕ (постоянная ε)\n")
        for h in HIDDEN_SIZES:
            r = manual[h]
            f.write(
                f"  h={h}: итераций={r.history.iterations}, "
                f"согласие={'да' if r.history.converged else 'нет'}, "
                f"MSE={r.history.final_loss:.8f}, R²={r.r2:.6f}, "
                f"RMSE={r.rmse:.6f}, s={r.s_linear:.6f}, MAE={r.mae:.6f}\n"
            )

        f.write("\nОБУЧЕНИЕ (убывающая ε)\n")
        for h in HIDDEN_SIZES:
            r = decay[h]
            f.write(
                f"  h={h}: итераций={r.history.iterations}, "
                f"MSE={r.history.final_loss:.8f}, R²={r.r2:.6f}\n"
            )

        f.write("\nSKLEARN MLPRegressor\n")
        for h in HIDDEN_SIZES:
            r = sklearn_fits[h]
            f.write(
                f"  h={h}: n_iter={r.n_iter}, R²={r.r2:.6f}, "
                f"RMSE={r.rmse:.6f}, s={r.s_linear:.6f}\n"
            )

        f.write("\nЛИНЕЙНАЯ РЕГРЕССИЯ (РЕФЕРЕНС, КАК В ЛР 3)\n")
        f.write(f"  R² = {ols['r2']:.6f}\n")
        f.write(f"  R²_adj = {ols['r2_adj']:.6f}\n")
        f.write(f"  s² = {ols['s2']:.6f}\n")
        f.write(f"  s = {ols['s']:.6f}\n")
        f.write(f"  RMSE = {ols['rmse']:.6f}\n")
        f.write(f"  MAE = {ols['mae']:.6f}\n")

        f.write("\nСРАВНИТЕЛЬНАЯ ТАБЛИЦА МЕТРИК\n")
        f.write(metrics.to_string(index=False))
        f.write("\n\n")

        f.write("СВОДКА ОБУЧЕНИЯ (итерации)\n")
        f.write(summary.to_string(index=False))
        f.write("\n\n")

        f.write("ВКЛАД ДЕСКРИПТОРОВ (перцептрон, лучший h)\n")
        f.write(importance.to_string(index=False))
        f.write("\n\n")

        f.write("СРАВНЕНИЕ С ЛР 3\n")
        f.write(f"  ЛР 3: R²={lab3_r2:.6f}, s={lab3_s:.6f}, s²={lab3_s2:.6f}, F={lab3_f:.6f}\n")
        f.write(
            f"  ЛР 4 (h={best_h}): R²={manual[best_h].r2:.6f}, "
            f"s={manual[best_h].s_linear:.6f}, "
            f"RMSE={manual[best_h].rmse:.6f}\n"
        )
        if lab3_std is not None:
            f.write("\n  Топ-5 стандартизованных b (ЛР 3):\n")
            f.write(lab3_std.head(5).to_string(index=False))
            f.write("\n")
        f.write("\n  Топ-5 |∂ŷ/∂x| (перцептрон):\n")
        f.write(importance.head(5).to_string(index=False))
        f.write("\n")


if __name__ == "__main__":
    main()
