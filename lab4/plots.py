"""Графики лабораторной работы 4 (двухслойный перцептрон)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_actual_vs_predicted(
    actual: np.ndarray, predicted: np.ndarray, out_dir: Path, title_suffix: str = ""
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(actual, predicted, alpha=0.75)
    lo = min(actual.min(), predicted.min())
    hi = max(actual.max(), predicted.max())
    ax.plot([lo, hi], [lo, hi], "r--", label="Идеальное предсказание")
    ax.set_xlabel("Фактический logP")
    ax.set_ylabel("Предсказанный logP")
    ax.set_title(f"Фактические и предсказанные значения logP{title_suffix}")
    ax.legend()
    return _save(fig, out_dir / "01_actual_vs_predicted.png")


def plot_loss_curves(
    histories: dict[int, list[float]], out_dir: Path, log_scale: bool = True
) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    for h in sorted(histories):
        losses = histories[h]
        ax.plot(range(1, len(losses) + 1), losses, label=f"Скрытых нейронов: {h}")
    if log_scale:
        ax.set_yscale("log")
    ax.set_xlabel("Итерация")
    ax.set_ylabel("MSE")
    ax.set_title("Сходимость градиентного спуска (ручной GD)")
    ax.legend()
    return _save(fig, out_dir / "02_loss_curves.png")


def plot_iterations_bars(
    summary: pd.DataFrame, out_dir: Path, column: str = "Итерации", title: str = ""
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    manual = summary[summary["Модель"].str.contains("ручной", na=False)]
    ax.bar(
        manual["Скрытый слой"].astype(str),
        manual[column],
        color="steelblue",
    )
    ax.set_xlabel("Число нейронов в скрытом слое")
    ax.set_ylabel(column)
    ax.set_title(title or f"{column} в зависимости от размера скрытого слоя")
    return _save(fig, out_dir / "03_iterations.png")


def plot_r2_comparison(metrics: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 6))
    models = metrics["Модель"].unique()
    colors = {
        models[0]: "tab:red" if len(models) else "tab:red",
    }
    palette = ["tab:red", "tab:blue", "tab:green"]
    for i, model in enumerate(models):
        sub = metrics[metrics["Модель"] == model]
        if "Скрытый слой" in sub and sub["Скрытый слой"].iloc[0] != "—":
            ax.plot(
                sub["Скрытый слой"].astype(str),
                sub["R²"],
                marker="o",
                label=model,
                color=palette[i % len(palette)],
            )
        else:
            ax.axhline(
                sub["R²"].iloc[0],
                color=palette[i % len(palette)],
                linestyle="--",
                label=f"{model} (R²={sub['R²'].iloc[0]:.3f})",
            )
    ax.set_xlabel("Число нейронов в скрытом слое")
    ax.set_ylabel("R²")
    ax.set_title("Сравнение R²: линейная регрессия и перцептроны")
    ax.legend()
    return _save(fig, out_dir / "04_r2_comparison.png")


def plot_residuals(
    actual: np.ndarray, predicted: np.ndarray, out_dir: Path
) -> Path:
    residual = actual - predicted
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(residual, bins=15, edgecolor="black", alpha=0.8)
    axes[0].axvline(0, color="red", linestyle="--")
    axes[0].set_xlabel("Остаток (fact − pred)")
    axes[0].set_ylabel("Частота")
    axes[0].set_title("Распределение остатков")

    axes[1].scatter(predicted, residual, alpha=0.75)
    axes[1].axhline(0, color="red", linestyle="--")
    axes[1].set_xlabel("Предсказанный logP")
    axes[1].set_ylabel("Остаток")
    axes[1].set_title("Остатки vs предсказание")

    fig.tight_layout()
    return _save(fig, out_dir / "05_residuals.png")


def plot_feature_importance(
    importance: pd.DataFrame, out_dir: Path, top_n: int = 24
) -> Path:
    fig, ax = plt.subplots(figsize=(10, 8))
    data = importance.head(top_n)
    sns.barplot(data=data, x="Важность", y="Дескриптор", ax=ax, color="steelblue")
    ax.set_title("Вклад дескрипторов (средний |∂ŷ/∂x|)")
    ax.set_xlabel("Средний |∂ŷ/∂x|")
    ax.set_ylabel("Дескриптор")
    return _save(fig, out_dir / "06_feature_importance.png")


def plot_lr_comparison(
    constant: dict[int, list[float]],
    decay: dict[int, list[float]],
    out_dir: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    for h in sorted(constant):
        ax.plot(
            range(1, len(constant[h]) + 1),
            constant[h],
            label=f"ε = const, h={h}",
            linestyle="-",
        )
    for h in sorted(decay):
        ax.plot(
            range(1, len(decay[h]) + 1),
            decay[h],
            label=f"ε убывает, h={h}",
            linestyle="--",
        )
    ax.set_yscale("log")
    ax.set_xlabel("Итерация")
    ax.set_ylabel("MSE")
    ax.set_title("Сравнение схем: постоянная и убывающая скорость обучения")
    ax.legend(ncol=2, fontsize=8)
    return _save(fig, out_dir / "07_lr_schedules.png")


def plot_lab3_vs_lab4(
    lab3_metrics: dict, lab4_best: dict, out_dir: Path
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["R²", "RMSE", "s (n−p−1)", "MAE"]
    lab3_vals = [
        lab3_metrics["r2"],
        lab3_metrics["rmse"],
        lab3_metrics["s"],
        lab3_metrics["mae"],
    ]
    lab4_vals = [
        lab4_best["r2"],
        lab4_best["rmse"],
        lab4_best["s_linear"],
        lab4_best["mae"],
    ]
    x = np.arange(len(labels))
    width = 0.35
    ax.bar(x - width / 2, lab3_vals, width, label="ЛР 3: линейная регрессия")
    ax.bar(x + width / 2, lab4_vals, width, label="ЛР 4: перцептрон (лучший)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Значение")
    ax.set_title("Сравнение метрик: ЛР 3 vs ЛР 4")
    ax.legend()
    return _save(fig, out_dir / "08_lab3_vs_lab4.png")


def build_all_plots(
    out_dir: Path,
    actual: np.ndarray,
    pred_best: np.ndarray,
    histories: dict[int, list[float]],
    summary: pd.DataFrame,
    metrics: pd.DataFrame,
    importance: pd.DataFrame,
    lr_constant: dict[int, list[float]],
    lr_decay: dict[int, list[float]],
    lab3_metrics: dict,
    lab4_best: dict,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_actual_vs_predicted(actual, pred_best, out_dir, " (лучший перцептрон)"),
        plot_loss_curves(histories, out_dir),
        plot_iterations_bars(summary, out_dir),
        plot_r2_comparison(metrics, out_dir),
        plot_residuals(actual, pred_best, out_dir),
        plot_feature_importance(importance, out_dir),
        plot_lr_comparison(lr_constant, lr_decay, out_dir),
        plot_lab3_vs_lab4(lab3_metrics, lab4_best, out_dir),
    ]
    return paths
