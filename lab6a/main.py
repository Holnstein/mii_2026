
import numpy as np


# ЗАДАЧА 1. ПОДСЧЕТ ПАРАМЕТРОВ

def task1(N, D):
    # Три линейных преобразования: Q, K, V
    attention_params = 3 * (D * D + D)

    # Матрица внимания N x N
    attention_matrix_elements = N * N

    # Двуслойный MLP: DN -> DN -> DN
    mlp_params = 2 * (D * N) ** 2 + 2 * D * N

    print("\nЗАДАЧА 1")
    print(f"N = {N}, D = {D}")

    print(
        "Параметры самовнимания:",
        attention_params
    )

    print(
        "Элементы матрицы внимания:",
        attention_matrix_elements
    )

    print(
        "Параметры двуслойного MLP:",
        mlp_params
    )

    print(
        "Отношение MLP / Attention:",
        mlp_params / attention_params
    )


# ЗАДАЧА 2. САМОВНИМАНИЕ

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def self_attention(X, Wq, Wk, Wv):
    """
    X: D x N
    Wq, Wk, Wv: D x D
    """

    Q = Wq @ X
    K = Wk @ X
    V = Wv @ X

    scores = (Q.T @ K) / np.sqrt(X.shape[0])

    A = softmax(scores, axis=1)

    return V @ A


def task2():
    np.random.seed(42)

    D = 4
    N = 5

    X = np.random.randn(D, N)

    Wq = np.random.randn(D, D)
    Wk = np.random.randn(D, D)
    Wv = np.random.randn(D, D)

    # Случайная перестановка столбцов
    permutation = np.random.permutation(N)

    P = np.eye(N)[:, permutation]

    # Самовнимание исходной матрицы
    result_original = self_attention(
        X, Wq, Wk, Wv
    )

    # Самовнимание переставленной матрицы
    result_permuted = self_attention(
        X @ P, Wq, Wk, Wv
    )

    # Перестановка результата исходного самовнимания
    expected = result_original @ P

    difference = np.max(
        np.abs(result_permuted - expected)
    )

    print("\n========== ЗАДАЧА 2 ==========")

    print("Перестановка:", permutation)

    print(
        "Максимальное отклонение:",
        difference
    )

    if np.allclose(
        result_permuted,
        expected,
        atol=1e-10
    ):
        print("Эквивариантность подтверждена.")
    else:
        print("Эквивариантность не подтверждена.")


# ЗАДАЧА 3. SOFTMAX И ЕГО ПРОИЗВОДНЫЕ

def task3():
    z = np.array([
        -3.0,
        1.0,
        100.0,
        5.0,
        -1.0
    ])

    # Стабильное вычисление Softmax
    y = softmax(z)

    # Матрица Якоби
    # J[i,j] = dy_i / dz_j

    J = np.diag(y) - np.outer(y, y)

    print("\n========== ЗАДАЧА 3 ==========")

    print("\nИсходный вектор z:")
    print(z)

    print("\nЗначения Softmax:")
    for i, value in enumerate(y):
        print(f"y[{i + 1}] = {value:.12e}")

    print("\nМатрица производных:")

    for i in range(len(z)):
        for j in range(len(z)):
            print(
                f"dy{i+1}/dz{j+1} = {J[i, j]:.12e}"
            )

    print("\nПолная матрица Якоби:")
    print(J)

    # Проверка свойств матрицы Якоби
    print("\nПроверки:")

    print(
        "Симметричность:",
        np.allclose(J, J.T)
    )

    print(
        "Суммы строк:",
        np.sum(J, axis=1)
    )

    # Численная проверка производных
    epsilon = 1e-5
    J_numeric = np.zeros((5, 5))

    for j in range(5):
        z_plus = z.copy()
        z_minus = z.copy()

        z_plus[j] += epsilon
        z_minus[j] -= epsilon

        y_plus = softmax(z_plus)
        y_minus = softmax(z_minus)

        J_numeric[:, j] = (
            y_plus - y_minus
        ) / (2 * epsilon)

    print("\nМаксимальная разница аналитических")
    print(
        "и численных производных:",
        np.max(np.abs(J - J_numeric))
    )


# запуск

if __name__ == "__main__":

    # Задача 1: пример с N = 5, D = 4
    task1(N=5, D=4)

    # Задача 2
    task2()

    # Задача 3
    task3()