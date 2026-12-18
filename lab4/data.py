"""Загрузка и проверка исходных данных lipo.csv для лабораторной работы 4."""

from pathlib import Path

import numpy as np
import pandas as pd

TARGET_COLUMN = "logP"
SUBSTANCE_COLUMN = "Вещество"
EXPECTED_FEATURES = 24


def load_dataset(csv_path: str | Path = "lipo.csv") -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Читает CSV, проверяет состав и возвращает X, y и список регрессоров."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл {path} не найден")

    data = pd.read_csv(path)

    if TARGET_COLUMN not in data.columns:
        raise ValueError(
            f"Не найдена колонка {TARGET_COLUMN}; "
            f"доступные колонки: {list(data.columns)}"
        )

    features = [
        col
        for col in data.columns
        if col != TARGET_COLUMN
        and col != SUBSTANCE_COLUMN
        and pd.api.types.is_numeric_dtype(data[col])
    ]

    if len(features) != EXPECTED_FEATURES:
        raise ValueError(
            f"Ожидалось {EXPECTED_FEATURES} регрессоров, найдено {len(features)}"
        )

    x = data[features].astype(float)
    y = pd.to_numeric(data[TARGET_COLUMN], errors="raise").astype(float)

    if x.isna().any().any() or y.isna().any():
        raise ValueError("В данных есть пропущенные значения")
    if not np.isfinite(x.to_numpy()).all() or not np.isfinite(y.to_numpy()).all():
        raise ValueError("В данных есть NaN или Inf")

    n = len(y)
    if n <= len(features) + 1:
        raise ValueError("Недостаточно наблюдений для оценки модели")

    return x, y, features


def substance_names(data: pd.DataFrame, n: int) -> pd.Series:
    """Возвращает названия веществ или порядковые номера, если колонки нет."""
    if SUBSTANCE_COLUMN in data.columns:
        return data[SUBSTANCE_COLUMN]
    return pd.Series(range(1, n + 1), name="№")


def standardize(x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Центрирует и масштабирует признаки (mean, std по столбцам)."""
    arr = x.to_numpy(dtype=float)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0, ddof=0)
    std = np.where(std < 1e-12, 1.0, std)
    return (arr - mean) / std, mean, std
