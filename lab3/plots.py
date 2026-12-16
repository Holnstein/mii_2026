"""Построение и сохранение графиков лабораторной работы."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

from regression import RegressionResult

sns.set_theme(style="whitegrid")


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_actual_vs_predicted(
    result: RegressionResult, out_dir: Path, actual, predicted
) -> Path:
    """Диаграмма рассеяния: фактический против предсказанного logP."""
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(actual, predicted, alpha=0.75)

    lo = min(min(actual), min(predicted))
    hi = max(max(actual), max(predicted))
    ax.plot([lo, hi], [lo, hi], "r--", label="Идеальное предсказание")

    ax.set_xlabel("Фактический logP")
    ax.set_ylabel("Предсказанный logP")
    ax.set_title("Фактические и предсказанные значения logP")
    ax.legend()

    path = out_dir / "01_actual_vs_predicted.png"
    _save(fig, path)
    return path


def plot_residuals_histogram(result: RegressionResult, out_dir: Path) -> Path:
    """Гистограмма распределения МНК-остатков."""
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.histplot(result.residuals, bins=15, kde=True, ax=ax)
    ax.axvline(0, color="red", linestyle="--")
    ax.set_xlabel("МНК-остаток")
    ax.set_ylabel("Частота")
    ax.set_title("Распределение МНК-остатков")

    path = out_dir / "02_residuals_histogram.png"
    _save(fig, path)
    return path


def plot_residuals_vs_fitted(result: RegressionResult, out_dir: Path) -> Path:
    """Остатки против предсказанных значений (проверка формы и дисперсии)."""
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(result.predicted, result.residuals, alpha=0.75)
    ax.axhline(0, color="red", linestyle="--")
    ax.set_xlabel("Предсказанный logP")
    ax.set_ylabel("МНК-остатки")
    ax.set_title("Остатки относительно предсказанных значений")

    path = out_dir / "03_residuals_vs_fitted.png"
    _save(fig, path)
    return path


def plot_qq(result: RegressionResult, out_dir: Path) -> Path:
    """Q-Q график остатков для визуальной проверки нормальности."""
    fig = sm.qqplot(result.residuals.to_numpy(dtype=float), line="45", fit=True)
    fig.suptitle("Q-Q график МНК-остатков", y=1.02)
    path = out_dir / "04_qq_plot.png"
    _save(fig, path)
    return path


def plot_vif(vif_table, out_dir: Path) -> Path:
    """Гистограмма VIF с пороговыми линиями 5 и 10."""
    fig, ax = plt.subplots(figsize=(11, 8))
    sns.barplot(data=vif_table, x="VIF", y="Дескриптор", ax=ax)
    ax.axvline(5, color="orange", linestyle="--", label="VIF = 5")
    ax.axvline(10, color="red", linestyle="--", label="VIF = 10")
    ax.set_title("Фактор инфляции дисперсии (VIF)")
    ax.set_xlabel("VIF")
    ax.set_ylabel("Дескриптор")
    ax.legend()

    path = out_dir / "05_vif.png"
    _save(fig, path)
    return path


def build_all_plots(
    result: RegressionResult,
    vif_table,
    actual,
    predicted,
    out_dir: Path,
) -> list[Path]:
    """Сохраняет все рисунки отчёта в out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_actual_vs_predicted(result, out_dir, actual, predicted),
        plot_residuals_histogram(result, out_dir),
        plot_residuals_vs_fitted(result, out_dir),
        plot_qq(result, out_dir),
        plot_vif(vif_table, out_dir),
    ]
    return paths
