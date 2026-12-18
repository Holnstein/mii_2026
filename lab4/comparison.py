"""Сравнение с sklearn MLPRegressor и с линейной регрессией (ЛР 3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

from metrics import residual_s_linear, regression_metrics


@dataclass
class SklearnFit:
    """Результат обучения sklearn MLPRegressor."""

    model: MLPRegressor
    y_pred: np.ndarray
    r2: float
    rmse: float
    s_linear: float
    mae: float
    n_iter: int


def fit_sklearn_mlp(
    x: np.ndarray,
    y: np.ndarray,
    hidden: int,
    seed: int = 42,
    max_iter: int = 50_000,
    learning_rate_init: float = 0.05,
    tol: float = 1e-8,
    alpha: float = 0.0,
) -> SklearnFit:
    """MLPRegressor с одним скрытым слоем, активация relu, solver=sgd."""
    model = MLPRegressor(
        hidden_layer_sizes=(hidden,),
        activation="relu",
        solver="sgd",
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        tol=tol,
        alpha=alpha,
        random_state=seed,
        shuffle=True,
        n_iter_no_change=20,
    )
    model.fit(x, y)
    y_pred = model.predict(x)
    m = regression_metrics(y, y_pred)
    return SklearnFit(
        model=model,
        y_pred=y_pred,
        r2=m.r2,
        rmse=m.rmse,
        s_linear=residual_s_linear(y, y_pred, p=x.shape[1]),
        mae=m.mae,
        n_iter=int(model.n_iter_),
    )


def fit_ols_reference(x: np.ndarray, y: np.ndarray) -> dict:
    """Оценка МНК (numpy) — метрики линейной регрессии для сравнения с ЛР 3."""
    n, p = x.shape
    x_const = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(x_const, y, rcond=None)
    y_pred = x_const @ coef
    residual = y - y_pred
    sse = float(np.sum(residual**2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - sse / sst
    df = n - p - 1
    s2 = sse / df
    s = float(np.sqrt(s2))
    return {
        "coef": coef,
        "y_pred": y_pred,
        "r2": float(r2),
        "r2_adj": float(1.0 - (1.0 - r2) * (n - 1) / df),
        "s2": float(s2),
        "s": s,
        "rmse": float(np.sqrt(sse / n)),
        "mae": float(np.mean(np.abs(residual))),
        "sse": sse,
        "df_resid": df,
        "n": n,
        "p": p,
    }


def metrics_rows(
    y: np.ndarray,
    manual_by_hidden: dict[int, object],
    sklearn_by_hidden: dict[int, SklearnFit],
    ols: dict,
) -> pd.DataFrame:
    """Сводная таблица метрик: ЛР3 vs ручной GD vs sklearn."""
    rows = [
        {
            "Модель": "ЛР 3: линейная регрессия (МНК)",
            "Скрытый слой": "—",
            "R²": ols["r2"],
            "RMSE": ols["rmse"],
            "s (n−p−1)": ols["s"],
            "MAE": ols["mae"],
        }
    ]
    for h in sorted(manual_by_hidden):
        r = manual_by_hidden[h]
        rows.append(
            {
                "Модель": "Перцептрон (ручной GD)",
                "Скрытый слой": h,
                "R²": r.r2,
                "RMSE": r.rmse,
                "s (n−p−1)": r.s_linear,
                "MAE": r.mae,
            }
        )
    for h in sorted(sklearn_by_hidden):
        r = sklearn_by_hidden[h]
        rows.append(
            {
                "Модель": "MLPRegressor (sklearn)",
                "Скрытый слой": h,
                "R²": r.r2,
                "RMSE": r.rmse,
                "s (n−p−1)": r.s_linear,
                "MAE": r.mae,
            }
        )
    return pd.DataFrame(rows)
