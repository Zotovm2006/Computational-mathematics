"""Лабораторная 3. Нелинейные уравнения и системы. Практикум, IV.12."""

import math

import numpy as np


def bisection(f, a, b, eps):
    fa = f(a)
    while (b - a) / 2 > eps:
        x = (a + b) / 2
        fx = f(x)
        if fa * fx <= 0:
            b = x
        else:
            a, fa = x, fx
    return (a + b) / 2


def iterate(step, x, eps):
    while True:
        x_new = step(x)
        if np.max(abs(x_new - x)) <= eps:
            return x_new
        x = x_new


# IV.12.3 д). Функция строго возрастает, знаки на концах [0, 0.5] разные.
def f1(x):
    return math.atan(x - 1) + 2 * x


def df1(x):
    return 1 / (1 + (x - 1) ** 2) + 2


def phi1(x):
    return -math.atan(x - 1) / 2


# IV.12.3 м). Корень возможен только при x > 0, где f строго возрастает.
def f2(x):
    return math.sqrt(x + 1) - 1 / x


def df2(x):
    return 1 / (2 * math.sqrt(x + 1)) + 1 / x ** 2


def phi2(x):
    return 1 / math.sqrt(x + 1)


# IV.12.4 а). Любой корень имеет 0.5 ≤ x ≤ 1.5.
# После подстановки y = y1(x) имеем |(x1(y1(x)))′| ≤ 1/2.
def x1(y):
    return 1 - math.cos(y) / 2


def y1(x):
    return math.sin(x + 1) - 1.2


def jacobian1(z):
    x, y = z
    return np.array([[1, -math.sin(y) / 2], [-math.cos(x + 1), 1]])


# IV.12.6 г). Из −0.15 ≤ x ≤ 1.85 следует −1.47 ≤ y ≤ −0.32 и x > 0.94.
# На [0.94, 1.85] имеем |(x2(y2(x)))′| ≤ |cos(x)| < 0.6.
def x2(y):
    return 0.85 + math.cos(y)


def y2(x):
    return math.sin(x) - 1.32


def jacobian2(z):
    x, y = z
    return np.array([[1, math.sin(y)], [-math.cos(x), 1]])


def solve_equation(name, f, df, phi, a, b, eps):
    x0 = (a + b) / 2
    slope0 = df(x0)

    def newton_step(x):
        return x - f(x) / df(x)

    def modified_newton_step(x):
        return x - f(x) / slope0

    print(f"\n{name}, x ∈ [{a:g}, {b:g}], ε = {eps:g}")
    results = [
        ("Половинное деление", bisection(f, a, b, eps)),
        ("Простая итерация", iterate(phi, x0, eps)),
        ("Ньютон", iterate(newton_step, x0, eps)),
        ("Модифицированный Ньютон", iterate(modified_newton_step, x0, eps)),
    ]
    for method, root in results:
        print(f"{method:25} x = {root:.9f}")


def solve_system(name, x_of_y, y_of_x, jacobian, a, b, eps):
    def phi(z):
        x, y = z
        return np.array([x_of_y(y), y_of_x(x)])

    # Для половинного деления подставляем y(x) в уравнение для x.
    def f(x):
        return x - x_of_y(y_of_x(x))

    x0 = (a + b) / 2
    z0 = np.array([x0, y_of_x(x0)])
    J0 = jacobian(z0)

    # Система в форме F(z) = z − φ(z) = 0.
    def newton_step(z):
        return z - np.linalg.solve(jacobian(z), z - phi(z))

    def modified_newton_step(z):
        return z - np.linalg.solve(J0, z - phi(z))

    root = bisection(f, a, b, eps)
    print(f"\n{name}, x ∈ [{a:g}, {b:g}], ε = {eps:g}")
    results = [
        ("Половинное деление", (root, y_of_x(root))),
        ("Простая итерация", iterate(phi, z0, eps)),
        ("Ньютон", iterate(newton_step, z0, eps)),
        ("Модифицированный Ньютон", iterate(modified_newton_step, z0, eps)),
    ]
    for method, (x, y) in results:
        print(f"{method:25} x = {x:.9f}   y = {y:.9f}")


if __name__ == "__main__":
    solve_equation("IV.12.3 д)", f1, df1, phi1, 0, 0.5, 1e-8)
    solve_equation("IV.12.3 м)", f2, df2, phi2, 0.5, 1.0, 1e-8)
    solve_system("IV.12.4 а)", x1, y1, jacobian1, 0.5, 0.55, 1e-3)
    solve_system("IV.12.6 г)", x2, y2, jacobian2, 1.75, 1.85, 1e-5)
