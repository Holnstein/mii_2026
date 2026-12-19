"""
Лабораторная работа: стохастический градиентный спуск и его модификации.

Запуск:
    pip install numpy matplotlib
    python lab6b.py

Все графики сохраняются в папку results/.
Производные вычисляются центральными разностями с h=1e-6.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import matplotlib.pyplot as plt


# Настройки эксперимента и исходные данные

X = np.array(
    [0.03, 0.19, 0.34, 0.46, 0.78, 0.81,
     1.08, 1.18, 1.39, 1.60, 1.65, 1.90],
    dtype=float,
)
Y = np.array(
    [0.67, 0.85, 1.05, 1.00, 1.40, 1.50,
     1.30, 1.54, 1.55, 1.68, 1.73, 1.60],
    dtype=float,
)

N = len(X)
PASSES = 5000
SEED = 3
LAMBDA = 0.01
BATCHES = (1, 2, 3, 6, 12)
MODELS = ("M1", "M2", "M3")
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)


# Задача 1. Метод золотого сечения

def objective_z(z: float) -> float:
    return (
        1.0
        - 0.5 * np.exp(-10.0 * (z - 0.65) ** 2)
        - 0.45 * np.exp(-50.0 * (z - 0.35) ** 2)
    )


def golden_section(a: float, b: float, tol: float = 1e-10):
    """Поиск минимума унимодальной функции на [a, b]."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    x1 = b - (b - a) / phi
    x2 = a + (b - a) / phi
    f1, f2 = objective_z(x1), objective_z(x2)

    while b - a > tol:
        if f1 <= f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - (b - a) / phi
            f1 = objective_z(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + (b - a) / phi
            f2 = objective_z(x2)

    z_min = 0.5 * (a + b)
    return z_min, objective_z(z_min)


def task1():
    z_min, f_min = golden_section(0.0, 1.0)
    grid = np.linspace(0.0, 1.0, 10001)
    z_grid = grid[np.argmin(objective_z(grid))]

    print("\nЗАДАЧА 1")
    print(f"Проверка по сетке: z = {z_grid:.8f}, f = {objective_z(z_grid):.8f}")
    print(f"Золотое сечение:   z = {z_min:.10f}, f = {f_min:.10f}")

    zz = np.linspace(0.0, 1.0, 1000)
    plt.figure(figsize=(10, 6))
    plt.plot(zz, objective_z(zz), label="f(z)")
    plt.scatter([z_min], [f_min], color="red", zorder=3,
                label=f"Минимум: z={z_min:.6f}, f={f_min:.6f}")
    plt.xlabel("z")
    plt.ylabel("f(z)")
    plt.title("Задача 1. Поиск минимума методом золотого сечения")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "01_task1_function.png", dpi=160)
    plt.close()


# Модели

def relu(x):
    return np.maximum(x, 0.0)


def predict(model: str, p: np.ndarray, x):
    x = np.asarray(x, dtype=float)

    if model == "M1":
        return p[0] * x + p[1]

    if model == "M2":
        return p[0] * x**2 + p[1] * x + p[2]

    if model == "M3":
        h1 = relu(p[0] * x + p[1])
        h2 = relu(p[2] * x + p[3])
        return relu(p[4] * h1 + p[5] * h2 + p[6])

    raise ValueError(f"Неизвестная модель: {model}")


def weight_indices(model: str):
    """Индексы параметров-весов; смещения не регуляризуются."""
    if model == "M1":
        return (0,)
    if model == "M2":
        return (0, 1)
    if model == "M3":
        return (0, 2, 4, 5)
    raise ValueError(model)


def initialize(model: str, seed: int = SEED):
    rng = np.random.default_rng(seed)

    if model == "M1":
        return np.array([0.0, 0.0])

    if model == "M2":
        return np.array([0.0, 0.0, 0.0])

    if model == "M3":
        # Точки излома c1 и c2 лежат внутри диапазона [0.2; 1.7]
        w11 = rng.uniform(-1.5, 1.5)
        w12 = rng.uniform(-1.5, 1.5)
        c1 = rng.uniform(0.2, 1.7)
        c2 = rng.uniform(0.2, 1.7)

        p = np.array([
            w11, -w11 * c1,
            w12, -w12 * c2,
            rng.uniform(0.1, 1.0),
            rng.uniform(0.1, 1.0),
            0.1,
        ])

        # Не допускаем полностью неактивных скрытых ReLU
        for offset in (0, 2):
            pre = p[offset] * X + p[offset + 1]
            if np.max(pre) <= 0.0:
                p[offset + 1] += -np.max(pre) + 0.1

        # Выходной ReLU также должен быть активен хотя бы на одной точке
        h1 = relu(p[0] * X + p[1])
        h2 = relu(p[2] * X + p[3])
        out_pre = p[4] * h1 + p[5] * h2 + p[6]
        if np.max(out_pre) <= 0.0:
            p[6] += -np.max(out_pre) + 0.1
        return p

    raise ValueError(model)


def sse(model: str, p: np.ndarray, indices=None) -> float:
    if indices is None:
        indices = np.arange(N)
    residual = Y[indices] - predict(model, p, X[indices])
    return float(np.sum(residual**2))


def l2_penalty(model: str, p: np.ndarray, lam: float) -> float:
    return float(lam * sum(p[i] ** 2 for i in weight_indices(model)))


def loss(model: str, p: np.ndarray, indices=None, lam: float = 0.0) -> float:
    if indices is None:
        indices = np.arange(N)
    return sse(model, p, indices) + l2_penalty(model, p, lam)


# Численный градиент: центральные разности

def numerical_gradient(
    model: str,
    p: np.ndarray,
    indices,
    lam: float = 0.0,
    penalty_fraction: float = 1.0,
    h: float = 1e-6,
):
    """
    Градиент функции на подвыборке.
    penalty_fraction позволяет распределить полный L2-штраф между
    минибатчами: для батча размера B используется B/N.
    """
    grad = np.zeros_like(p, dtype=float)

    def local_loss(q):
        return (
            sse(model, q, indices)
            + penalty_fraction * l2_penalty(model, q, lam)
        )

    for j in range(len(p)):
        plus = p.copy()
        minus = p.copy()
        plus[j] += h
        minus[j] -= h
        grad[j] = (local_loss(plus) - local_loss(minus)) / (2.0 * h)

    return grad


@dataclass
class TrainingResult:
    params: np.ndarray
    history: list[tuple[int, float]]


def save_history(model, params, epoch, history):
    history.append((epoch, max(sse(model, params), 1e-15)))


# Оптимизаторы

def train_gd(model, initial, lr, passes=PASSES, lam=0.0):
    """Полный градиентный спуск с постоянным learning rate."""
    p = initial.copy()
    history = []
    all_indices = np.arange(N)

    for epoch in range(1, passes + 1):
        grad = numerical_gradient(model, p, all_indices, lam)
        p -= lr * grad

        if epoch % 10 == 0 or epoch == passes:
            save_history(model, p, epoch, history)

    return TrainingResult(p, history)


def train_sgd(
    model, initial, lr, epochs=PASSES, batch_size=6,
    seed=SEED, lam=0.0
):
    """SGD с перемешиванием данных и линейно затухающим learning rate."""
    p = initial.copy()
    rng = np.random.default_rng(seed)
    history = []

    for epoch in range(epochs):
        lr_t = lr * (1.0 - 0.7 * epoch / epochs)
        order = rng.permutation(N)

        for start in range(0, N, batch_size):
            batch = order[start:start + batch_size]
            # Штраф распределяется между батчами пропорционально их размеру.
            fraction = len(batch) / N
            grad = numerical_gradient(
                model, p, batch, lam, penalty_fraction=fraction
            )
            p -= lr_t * grad

        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            save_history(model, p, epoch + 1, history)

    return TrainingResult(p, history)


def train_nesterov(
    model, initial, lr, mu=0.9, epochs=PASSES,
    batch_size=6, seed=SEED, lam=0.0
):
    """Импульс Нестерова: градиент вычисляется в прогнозируемой точке."""
    p = initial.copy()
    velocity = np.zeros_like(p)
    rng = np.random.default_rng(seed)
    history = []

    for epoch in range(epochs):
        lr_t = lr * (1.0 - 0.7 * epoch / epochs)
        order = rng.permutation(N)

        for start in range(0, N, batch_size):
            batch = order[start:start + batch_size]
            fraction = len(batch) / N
            lookahead = p + mu * velocity
            grad = numerical_gradient(
                model, lookahead, batch, lam, penalty_fraction=fraction
            )
            velocity = mu * velocity - lr_t * grad
            p += velocity

        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            save_history(model, p, epoch + 1, history)

    return TrainingResult(p, history)


def train_adam(
    model, initial, lr=0.03, epochs=PASSES,
    batch_size=6, seed=SEED, lam=0.0,
    beta1=0.9, beta2=0.999, eps=1e-8
):
    """Adam с коррекцией смещения первых и вторых моментов."""
    p = initial.copy()
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    rng = np.random.default_rng(seed)
    history = []
    t = 0

    for epoch in range(epochs):
        lr_t = lr * (1.0 - 0.7 * epoch / epochs)
        order = rng.permutation(N)

        for start in range(0, N, batch_size):
            batch = order[start:start + batch_size]
            fraction = len(batch) / N
            grad = numerical_gradient(
                model, p, batch, lam, penalty_fraction=fraction
            )

            t += 1
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * grad**2

            m_hat = m / (1.0 - beta1**t)
            v_hat = v / (1.0 - beta2**t)
            p -= lr_t * m_hat / (np.sqrt(v_hat) + eps)

        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            save_history(model, p, epoch + 1, history)

    return TrainingResult(p, history)


# Вспомогательные функции для таблиц и графиков

def gd_learning_rate(model):
    return {"M1": 0.01, "M2": 0.005, "M3": 0.02}[model]


def weight_norm(model, p):
    return float(np.sqrt(sum(p[i] ** 2 for i in weight_indices(model))))


def print_result(method, model, result):
    print(
        f"{method:10s} {model:>2s} | "
        f"SSE = {sse(model, result.params):.6f} | "
        f"||w|| = {weight_norm(model, result.params):.4f}"
    )


def plot_fits(filename, title, fits):
    xx = np.linspace(0.0, 2.0, 400)
    plt.figure(figsize=(10, 6))
    plt.scatter(X, Y, color="black", label="Исходные данные", zorder=3)

    for label, model, params in fits:
        plt.plot(xx, predict(model, params, xx), label=label)

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / filename, dpi=160)
    plt.close()


def plot_losses(filename, title, curves):
    plt.figure(figsize=(10, 6))
    for label, history in curves:
        epochs = [point[0] for point in history]
        values = [max(point[1], 1e-15) for point in history]
        plt.plot(epochs, np.log10(values), label=label)

    plt.xlabel("Эпоха / проход по выборке")
    plt.ylabel("log10(SSE)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / filename, dpi=160)
    plt.close()


# Задача 2. Полный градиентный спуск

def task2():
    print("\nЗАДАЧА 2. ПОЛНЫЙ ГРАДИЕНТНЫЙ СПУСК")
    results = {}

    fits = []
    curves = []

    for model in MODELS:
        initial = initialize(model, SEED)
        result = train_gd(model, initial, gd_learning_rate(model))
        results[model] = result
        print_result("GD", model, result)
        fits.append((model, model, result.params))
        curves.append((model, result.history))

    plot_fits(
        "02_task2_fits.png",
        "Задача 2. Подгонка трёх моделей полным градиентным спуском",
        fits,
    )
    plot_losses(
        "03_task2_loss.png",
        "Задача 2. Кривые обучения полного градиентного спуска",
        curves,
    )
    return results


# Задача 3. SGD с минибатчами

def task3(gd_results):
    print("\nЗАДАЧА 3. SGD С МИНИБАТЧАМИ")
    results = {model: {} for model in MODELS}

    for model in MODELS:
        for batch in BATCHES:
            initial = initialize(model, SEED)
            result = train_sgd(
                model, initial, gd_learning_rate(model),
                PASSES, batch, SEED, lam=0.0
            )
            results[model][batch] = result
            print(
                f"{model} batch={batch:2d} | "
                f"SSE={sse(model, result.params):.6f} | "
                f"||w||={weight_norm(model, result.params):.4f}"
            )

    # Итоговая ошибка в зависимости от размера батча.
    plt.figure(figsize=(10, 6))
    for model in MODELS:
        values = [sse(model, results[model][b].params) for b in BATCHES]
        plt.plot(BATCHES, np.log10(np.maximum(values, 1e-15)),
                    marker="o", label=model)
    plt.xlabel("Размер минибатча")
    plt.ylabel("log10(итоговой SSE)")
    plt.title("Задача 3. Итоговая ошибка в зависимости от размера батча")
    plt.xticks(BATCHES)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "04_task3_final_vs_batch.png", dpi=160)
    plt.close()

    curves = [(f"batch = {b}", results["M3"][b].history) for b in BATCHES]
    curves.append(("Полный ГД", gd_results["M3"].history))
    plot_losses(
        "05_task3_sgd_loss_model3.png",
        "Задача 3. Обучение модели M3 при разных размерах батча",
        curves,
    )

    plot_fits(
        "06_task3_sgd_fits_model3.png",
        "Задача 3. Подгонка модели M3: полный ГД и SGD",
        [
            ("Полный ГД", "M3", gd_results["M3"].params),
            *[
                (f"SGD, batch={b}", "M3", results["M3"][b].params)
                for b in (1, 6, 12)
            ],
        ],
    )
    return results


# Задача 4. Нестеров и Adam

def task4(gd_results, sgd_results, best_batch):
    print("\nЗАДАЧА 4. НЕСТЕРОВ И ADAM")
    results = {model: {} for model in MODELS}

    for model in MODELS:
        initial = initialize(model, SEED)

        # Масштаб lr на (1 - mu) соответствует настройке эксперимента.
        nesterov = train_nesterov(
            model, initial, gd_learning_rate(model) * (1.0 - 0.9),
            mu=0.9, epochs=PASSES, batch_size=best_batch,
            seed=SEED, lam=0.0
        )
        results[model]["Nesterov"] = nesterov
        print_result("Nesterov", model, nesterov)

        initial = initialize(model, SEED)
        adam = train_adam(
            model, initial, lr=0.03, epochs=PASSES,
            batch_size=best_batch, seed=SEED, lam=0.0
        )
        results[model]["Adam"] = adam
        print_result("Adam", model, adam)

    curves = [
        ("Полный ГД", gd_results["M3"].history),
        (f"SGD, batch={best_batch}", sgd_results["M3"][best_batch].history),
        ("Нестеров", results["M3"]["Nesterov"].history),
        ("Adam", results["M3"]["Adam"].history),
    ]
    plot_losses(
        "07_task4_loss_model3.png",
        "Задача 4. Сравнение методов обучения модели M3",
        curves,
    )

    plot_fits(
        "08_task4_fits_model3.png",
        "Задача 4. Подгонка модели M3 разными методами",
        [
            ("Полный ГД", "M3", gd_results["M3"].params),
            (f"SGD, batch={best_batch}", "M3",
                sgd_results["M3"][best_batch].params),
            ("Нестеров", "M3", results["M3"]["Nesterov"].params),
            ("Adam", "M3", results["M3"]["Adam"].params),
        ],
    )
    return results


# Задача 5. L2-регуляризация

def task5(best_batch):
    print(
        f"\nЗАДАЧА 5*. L2-ШТРАФ "
        f"(lambda={LAMBDA}, batch={best_batch})"
    )
    results = {model: {} for model in MODELS}

    for model in MODELS:
        initial = initialize(model, SEED)
        results[model]["GD"] = train_gd(
            model, initial, gd_learning_rate(model), PASSES, LAMBDA
        )

        initial = initialize(model, SEED)
        results[model]["SGD"] = train_sgd(
            model, initial, gd_learning_rate(model), PASSES,
            best_batch, SEED, LAMBDA
        )

        initial = initialize(model, SEED)
        results[model]["Nesterov"] = train_nesterov(
            model, initial, gd_learning_rate(model) * (1.0 - 0.9),
            0.9, PASSES, best_batch, SEED, LAMBDA
        )

        initial = initialize(model, SEED)
        results[model]["Adam"] = train_adam(
            model, initial, 0.03, PASSES, best_batch, SEED, LAMBDA
        )

        for method in ("GD", "SGD", "Nesterov", "Adam"):
            print_result(method, model, results[model][method])

    # Сравнение квадратичной модели с регуляризацией и без неё.
    plain_m2 = train_gd(
        "M2", initialize("M2", SEED), gd_learning_rate("M2"), PASSES, 0.0
    )
    penalized_m2 = results["M2"]["GD"]
    plot_fits(
        "09_task5_model2_penalty.png",
        "Задача 5*. Модель M2: с L2-штрафом и без него",
        [
            ("Без штрафа", "M2", plain_m2.params),
            ("С L2-штрафом", "M2", penalized_m2.params),
        ],
    )

    # Сравнение кривых обучения Adam для модели M3.
    plain_m3 = train_adam(
        "M3", initialize("M3", SEED), 0.03, PASSES,
        best_batch, SEED, 0.0
    )
    penalized_m3 = results["M3"]["Adam"]
    plot_losses(
        "10_task5_model3_penalty.png",
        "Задача 5*. Модель M3 (Adam): с L2-штрафом и без него",
        [
            ("Без штрафа", plain_m3.history),
            ("С L2-штрафом", penalized_m3.history),
        ],
    )
    return results


def main():
    np.set_printoptions(precision=6, suppress=True)

    task1()
    gd_results = task2()
    sgd_results = task3(gd_results)

    # Выбор батча по минимальной итоговой SSE модели M3.
    best_batch = min(
        BATCHES,
        key=lambda b: sse("M3", sgd_results["M3"][b].params)
    )
    best_loss = sse("M3", sgd_results["M3"][best_batch].params)
    print(
        f"\nВыбранный размер батча для задач 4–5: "
        f"{best_batch}, SSE={best_loss:.8f}"
    )

    task4(gd_results, sgd_results, best_batch)
    task5(best_batch)

    print("\nВсе графики сохранены в папке results/.")


if __name__ == "__main__":
    main()
