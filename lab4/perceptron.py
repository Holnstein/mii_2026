"""Двухслойный перцептрон: log P = b2 + (w2)^T relu(w1 x + b1).

Обучение — полный градиентный спуск по MSE без стохастики.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from metrics import regression_metrics, residual_s_linear


@dataclass
class TrainHistory:
    """История обучения градиентным спуском."""

    losses: list[float] = field(default_factory=list)
    iterations: int = 0
    converged: bool = False
    final_loss: float = float("nan")
    lr_final: float = float("nan")


@dataclass
class PerceptronResult:
    """Результат обучения двухслойного перцептрона."""

    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: float
    hidden: int
    history: TrainHistory
    y_pred: np.ndarray
    r2: float
    rmse: float
    s_linear: float
    mae: float
    learning_rate0: float
    delta: float
    schedule: str


def _init_weights(n_features: int, hidden: int, rng: np.random.Generator) -> tuple:
    """Инициализация He для ReLU: w1 ~ N(0, 2/n_features), w2 ~ N(0, 2/hidden)."""
    w1 = rng.normal(0.0, np.sqrt(2.0 / n_features), size=(hidden, n_features))
    b1 = np.zeros(hidden)
    w2 = rng.normal(0.0, np.sqrt(2.0 / hidden), size=hidden)
    b2 = 0.0
    return w1, b1, w2, b2


def _forward(x: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: float):
    z = x @ w1.T + b1
    h = np.maximum(z, 0.0)
    y_hat = h @ w2 + b2
    return z, h, y_hat


def _mse(y: np.ndarray, y_hat: np.ndarray) -> float:
    return float(np.mean((y - y_hat) ** 2))


def _backward(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    h: np.ndarray,
    y_hat: np.ndarray,
    w2: np.ndarray,
):
    n = len(y)
    d_out = (2.0 / n) * (y_hat - y)
    db2 = float(np.sum(d_out))
    dw2 = h.T @ d_out
    d_h = np.outer(d_out, w2)
    d_z = d_h * (z > 0.0)
    dw1 = d_z.T @ x
    db1 = np.sum(d_z, axis=0)
    return dw1, db1, dw2, db2


def train_perceptron(
    x: np.ndarray,
    y: np.ndarray,
    hidden: int,
    learning_rate: float = 0.05,
    delta: float = 1e-8,
    max_iter: int = 50_000,
    seed: int = 42,
    schedule: str = "constant",
    decay: float = 0.999,
    tol_loss: float | None = None,
) -> PerceptronResult:
    """Обучает двухслойный перцептрон методом градиентного спуска.

    schedule:
      - constant: ε_k = learning_rate
      - decay: ε_k = learning_rate * decay^k (убывание на каждой итерации)
    """
    if schedule not in {"constant", "decay"}:
        raise ValueError(f"Неизвестный schedule: {schedule}")
    if hidden < 1:
        raise ValueError("hidden должен быть >= 1")

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n_features = x.shape[1]
    rng = np.random.default_rng(seed)
    w1, b1, w2, b2 = _init_weights(n_features, hidden, rng)

    history = TrainHistory()
    prev_loss = np.inf
    eps0 = float(learning_rate)
    lr = eps0
    stop_delta = float(delta) if tol_loss is None else float(tol_loss)

    for k in range(max_iter):
        z, h, y_hat = _forward(x, w1, b1, w2, b2)
        loss = _mse(y, y_hat)
        history.losses.append(loss)

        if schedule == "constant":
            lr = eps0
        else:
            lr = eps0 * (decay**k)

        if abs(prev_loss - loss) < stop_delta:
            history.converged = True
            history.iterations = k + 1
            history.final_loss = loss
            history.lr_final = lr
            break

        dw1, db1, dw2, db2 = _backward(x, y, z, h, y_hat, w2)
        w1 -= lr * dw1
        b1 -= lr * db1
        w2 -= lr * dw2
        b2 -= lr * db2
        prev_loss = loss
    else:
        history.iterations = max_iter
        history.final_loss = _mse(y, _forward(x, w1, b1, w2, b2)[2])
        history.lr_final = lr

    _, _, y_pred = _forward(x, w1, b1, w2, b2)
    m = regression_metrics(y, y_pred)
    s_lin = residual_s_linear(y, y_pred, p=n_features)

    return PerceptronResult(
        w1=w1,
        b1=b1,
        w2=w2,
        b2=float(b2),
        hidden=hidden,
        history=history,
        y_pred=y_pred,
        r2=m.r2,
        rmse=m.rmse,
        s_linear=s_lin,
        mae=m.mae,
        learning_rate0=eps0,
        delta=stop_delta,
        schedule=schedule,
    )


def predict(
    x: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: float
) -> np.ndarray:
    """Прямой проход обученной модели."""
    return _forward(np.asarray(x, dtype=float), w1, b1, w2, b2)[2]


def feature_importance(
    x: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray
) -> np.ndarray:
    """Средний |∂ŷ/∂x_j| по выборке — чувствительность выхода к признакам.

    ∂ŷ/∂x = w1^T * relu'(z) * w2  (для каждого наблюдения).
    """
    x = np.asarray(x, dtype=float)
    z = x @ w1.T + b1
    mask = (z > 0.0).astype(float)
    # grad_i = sum_h w1[h, j] * mask[i, h] * w2[h]
    contrib = mask * w2  # (n, hidden)
    grads = contrib @ w1  # (n, features)
    return np.mean(np.abs(grads), axis=0)


def total_weight_norm(w1: np.ndarray, w2: np.ndarray) -> float:
    """Суммарный норм весов (для грубого сравнения моделей)."""
    return float(np.linalg.norm(w1) + np.linalg.norm(w2))
