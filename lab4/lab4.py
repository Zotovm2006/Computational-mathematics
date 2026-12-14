"""Лабораторная 4. Экстраполяция населения США. Практикум, VI.9.29."""

import numpy as np


def newton_polynomial(x, y, t):
    # Коэффициенты многочлена Ньютона — разделённые разности.
    c = y.astype(float)
    n = len(x)
    for k in range(1, n):
        for i in range(n - 1, k - 1, -1):
            c[i] = (c[i] - c[i - 1]) / (x[i] - x[i - k])

    value = c[-1]
    for k in range(n - 2, -1, -1):
        value = c[k] + (t - x[k]) * value
    return value


def tridiagonal_sweep(a, b, c, f):
    # a, b, c — нижняя, главная и верхняя диагонали.
    n = len(f)
    diagonal = b.astype(float)
    x = f.astype(float)
    for i in range(1, n):
        factor = a[i] / diagonal[i - 1]
        diagonal[i] -= factor * c[i - 1]
        x[i] -= factor * x[i - 1]

    x[-1] /= diagonal[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (x[i] - c[i] * x[i + 1]) / diagonal[i]
    return x


def cubic_spline(x, y, t):
    n = len(x)
    h = np.diff(x)
    slopes = np.diff(y) / h

    # Свободный сплайн: в крайних узлах m[0] = m[-1] = 0.
    a = np.zeros(n)
    b = np.ones(n)
    c = np.zeros(n)
    f = np.zeros(n)
    a[1:-1] = h[:-1]
    b[1:-1] = 2 * (h[:-1] + h[1:])
    c[1:-1] = h[1:]
    f[1:-1] = 6 * np.diff(slopes)
    m = tridiagonal_sweep(a, b, c, f)

    # Справа от таблицы продолжаем кубический многочлен последнего отрезка.
    i = np.clip(np.searchsorted(x, t) - 1, 0, n - 2)
    u = (x[i + 1] - t) / h[i]
    v = (t - x[i]) / h[i]
    return (u * y[i] + v * y[i + 1]
            + h[i] ** 2 / 6 * ((u ** 3 - u) * m[i] + (v ** 3 - v) * m[i + 1]))


def least_squares(x, y, t):
    # Приближение c₀ + c₁s + c₂s², где s — число десятилетий от первого года.
    s = (x - x[0]) / 10
    A = np.column_stack((np.ones(len(s)), s, s ** 2))
    c = np.linalg.solve(A.T @ A, A.T @ y)
    s_target = (t - x[0]) / 10
    return c[0] + c[1] * s_target + c[2] * s_target ** 2


if __name__ == "__main__":
    years = np.arange(1910, 2001, 10)
    population = np.array([
        92_228_496, 106_021_537, 123_202_624, 132_164_569, 151_325_798,
        179_323_175, 203_211_926, 226_545_805, 248_709_873, 281_421_906,
    ])
    year = 2010
    exact = 308_745_538
    methods = [
        ("Многочлен Ньютона", newton_polynomial),
        ("Свободный кубический сплайн", cubic_spline),
        ("МНК, многочлен степени 2", least_squares),
    ]
    print(f"Перепись США за {year} год — {exact} человек")
    print(f"{'Метод':29} {'Прогноз, чел.':>15} {'Абс. погрешность, чел.':>24}")
    errors = {}
    for name, method in methods:
        value = method(years, population, year)
        errors[name] = abs(value - exact)
        print(f"{name:29} {value:15.0f} {errors[name]:24.0f}")
    print("Минимальная погрешность:", min(errors, key=errors.get))
