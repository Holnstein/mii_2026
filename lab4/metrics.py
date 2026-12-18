"""Метрики качества регрессии для сопоставления с линейной регрессией (ЛР 3)."""

from dataclasses import dataclass

import numpy as np


@dataclass
class RegressionMetrics:
    """Сводные метрики на выборке (та же шкала, что и в ЛР 3)."""

    r2: float
    rmse: float
    s2: float
    s: float
    mae: float
    n: int


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> RegressionMetrics:
    """R², RMSE = √(SSE/n), s = √(SSE/(n−1)) для совместимости с ЛР 3 (без регрессоров)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    if n == 0:
        raise ValueError("Пустая выборка")

    residual = y_true - y_pred
    sse = float(np.sum(residual**2))
    sst = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - sse / sst if sst > 0 else float("nan")
    rmse = float(np.sqrt(sse / n))
    # Для линейной регрессии s = √(SSE/(n−p−1)); для MLP число параметров другое.
    # Ниже также считаем s по «линейному» правилу n−p−1 с p=24 для честного сравнения.
    s2 = sse / (n - 1)
    s = float(np.sqrt(s2))
    mae = float(np.mean(np.abs(residual)))
    return RegressionMetrics(r2=r2, rmse=rmse, s2=s2, s=s, mae=mae, n=n)


def residual_s_linear(y_true: np.ndarray, y_pred: np.ndarray, p: int = 24) -> float:
    """s = √(SSE/(n−p−1)) — как residual standard error в ЛР 3."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    sse = float(np.sum((y_true - y_pred) ** 2))
    df = n - p - 1
    if df <= 0:
        raise ValueError("Недостаточно степеней свободы")
    return float(np.sqrt(sse / df))
