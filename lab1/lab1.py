"""Лабораторная 1. Численное дифференцирование."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def f1(x):
    return np.sin(x ** 2)


def df1(x):
    return 2 * x * np.cos(x ** 2)


def f2(x):
    return np.cos(np.sin(x))


def df2(x):
    return -np.sin(np.sin(x)) * np.cos(x)


def f3(x):
    return np.exp(np.sin(np.cos(x)))


def df3(x):
    return -f3(x) * np.cos(np.cos(x)) * np.sin(x)


def f4(x):
    return np.log(x + 3)


def df4(x):
    return 1 / (x + 3)


def f5(x):
    return np.sqrt(x + 3)


def df5(x):
    return 1 / (2 * np.sqrt(x + 3))


def central_difference(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


def derivatives(f, x, h):
    d1 = (f(x + h) - f(x)) / h
    d2 = (f(x) - f(x - h)) / h
    d3 = central_difference(f, x, h)
    central_2h = central_difference(f, x, 2 * h)
    central_3h = central_difference(f, x, 3 * h)
    d4 = (4 / 3) * d3 - (1 / 3) * central_2h
    d5 = (3 / 2) * d3 - (3 / 5) * central_2h + (1 / 10) * central_3h
    return d1, d2, d3, d4, d5


def draw_graph(f, df, x, name, path):
    h = 2 / 2 ** np.arange(1, 22)
    exact = df(x)
    curves = [
        ("Правая разность", "o-"),
        ("Левая разность", "+--"),
        ("Центральная разность", "^-"),
        ("Формула 4-го порядка", "D-."),
        ("Формула 6-го порядка", "v:"),
    ]
    plt.figure(figsize=(9, 6))
    for value, (label, style) in zip(derivatives(f, x, h), curves):
        plt.loglog(h, abs(value - exact), style, label=label,
                   markerfacecolor="none", nonpositive="mask")
    plt.title(f"{name}, x = {x:g}")
    plt.xlabel("Шаг h")
    plt.ylabel("Абсолютная погрешность")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)


if __name__ == "__main__":
    x = 1.0
    folder = Path(__file__).parent / "graphs"
    folder.mkdir(exist_ok=True)
    functions = [
        (f1, df1, "sin(x²)"),
        (f2, df2, "cos(sin(x))"),
        (f3, df3, "exp(sin(cos(x)))"),
        (f4, df4, "ln(x + 3)"),
        (f5, df5, "√(x + 3)"),
    ]
    for number, (f, df, name) in enumerate(functions, 1):
        draw_graph(f, df, x, name, folder / f"graph_{number}.png")
    plt.show()
