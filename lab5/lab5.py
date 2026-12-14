"""Лабораторная 5. Численное интегрирование. Практикум, VII.9.5 а)."""

import numpy as np


def midpoint_rectangles(x, y):
    # Табличные точки с нечётными индексами — середины отрезков ширины 2h.
    h = x[1] - x[0]
    return 2 * h * np.sum(y[1::2])


def trapezoids(x, y):
    h = x[1] - x[0]
    return h * (y[0] / 2 + np.sum(y[1:-1]) + y[-1] / 2)


def simpson(x, y):
    h = x[1] - x[0]
    return h / 3 * (y[0] + 4 * np.sum(y[1::2]) + 2 * np.sum(y[2:-1:2]) + y[-1])


def lagrange_polynomial(x, y, t):
    value = 0.0
    for i in range(len(x)):
        term = y[i]
        for j in range(len(x)):
            if j != i:
                term *= (t - x[j]) / (x[i] - x[j])
        value += term
    return value


def gauss(x, y, nodes, weights):
    a, b = x[0], x[-1]
    t = (a + b) / 2 + (b - a) / 2 * np.asarray(nodes)
    # Значения во всех узлах Гаусса берём из интерполяции исходной таблицы.
    values = lagrange_polynomial(x, y, t)
    return (b - a) / 2 * np.dot(weights, values)


if __name__ == "__main__":
    x = np.arange(9) / 4
    y = np.array([1.000000, 0.989616, 0.958851, 0.908852, 0.841471,
                  0.759188, 0.664997, 0.562278, 0.454649])
    t2 = 1 / np.sqrt(3)
    t3 = np.sqrt(3 / 5)
    quadratures = [
        ([-t2, t2], [1, 1]),
        ([-t3, 0, t3], [5 / 9, 8 / 9, 5 / 9]),
        ([-0.8611363, -0.3399810, 0.3399810, 0.8611363],
         [0.3478548, 0.6521451, 0.6521451, 0.3478548]),
    ]
    integral_h = trapezoids(x, y)
    integral_2h = trapezoids(x[::2], y[::2])
    runge = integral_h + (integral_h - integral_2h) / 3
    print(f"Средние прямоугольники (шаг 0.5)   {midpoint_rectangles(x, y):.8f}")
    print(f"Трапеции (шаг 0.5)                 {integral_2h:.8f}")
    print(f"Трапеции (шаг 0.25)                {integral_h:.8f}")
    print(f"Трапеции с уточнением по Рунге     {runge:.8f}")
    print(f"Симпсон (шаг 0.25)                 {simpson(x, y):.8f}")
    for nodes, weights in quadratures:
        print(f"Гаусс, число узлов {len(nodes)}               {gauss(x, y, nodes, weights):.8f}")
