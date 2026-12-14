"""Лабораторная 2. Решение СЛАУ. Практикум, II.10.5 м)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from numpy.linalg import norm


def build_system():
    n = 20
    A = 10 * np.eye(n)
    A += np.eye(n, k=-1) + np.eye(n, k=1)
    A += 0.1 * (np.eye(n, k=-2) + np.eye(n, k=2))
    f = np.arange(1, n + 1, dtype=float)
    return A, f


def back_substitution(U, f):
    n = len(f)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (f[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def gauss(A, f):
    # При перестановке строк свободный член переносится вместе с коэффициентами.
    n = len(f)
    augmented = np.column_stack((A, f)).astype(float)
    for k in range(n - 1):
        pivot = k + np.argmax(abs(augmented[k:, k]))
        augmented[[k, pivot]] = augmented[[pivot, k]]
        for i in range(k + 1, n):
            factor = augmented[i, k] / augmented[k, k]
            augmented[i, k:] -= factor * augmented[k, k:]
    return back_substitution(augmented[:, :-1], augmented[:, -1])


def lu(A, f):
    n = len(f)
    L = np.eye(n)
    U = A.astype(float)
    for k in range(n - 1):
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]

    y = np.zeros(n)
    for i in range(n):
        y[i] = f[i] - L[i, :i] @ y[:i]
    return back_substitution(U, y)


def jacobi_step(A, f, x):
    return x + (f - A @ x) / A.diagonal()


def relaxation_step(A, f, x, omega=1.05):
    for i in range(len(f)):
        x[i] += omega * (f[i] - A[i] @ x) / A[i, i]
    return x


def seidel_step(A, f, x):
    return relaxation_step(A, f, x, omega=1)


def gradient_step(A, f, x):
    r = f - A @ x
    tau = (r @ r) / (r @ (A @ r))
    return x + tau * r


def minimum_residual_step(A, f, x):
    r = f - A @ x
    Ar = A @ r
    tau = (Ar @ r) / (Ar @ Ar)
    return x + tau * r


def converged(residuals, eps):
    if residuals[-1] <= eps:
        return True
    if len(residuals) > 1000:
        raise RuntimeError("За 1000 итераций заданная точность не достигнута")
    return False


def iterate(A, f, step, eps):
    x = np.zeros(len(f))
    residuals = [norm(f)]
    while not converged(residuals, eps):
        x = step(A, f, x)
        residuals.append(norm(f - A @ x))
    return x, residuals


def conjugate_gradients(A, f, eps):
    x = np.zeros(len(f))
    r = f.copy()
    p = r.copy()
    residuals = [norm(r)]
    while not converged(residuals, eps):
        Ap = A @ p
        alpha = (r @ r) / (p @ Ap)
        x = x + alpha * p
        r_new = f - A @ x
        beta = (r_new @ r_new) / (r @ r)
        p = r_new + beta * p
        r = r_new
        residuals.append(norm(r))
    return x, residuals


def bicgstab(A, f, eps):
    x = np.zeros(len(f))
    r0 = f.copy()
    p = r0.copy()
    rho = r0 @ r0
    residuals = [norm(r0)]
    while not converged(residuals, eps):
        v = A @ p
        alpha = rho / (r0 @ v)
        x = x + alpha * p
        s = f - A @ x
        s_norm = norm(s)
        if s_norm <= eps:
            residuals.append(s_norm)
            break
        t = A @ s
        omega = (t @ s) / (t @ t)
        x = x + omega * s
        r = f - A @ x
        rho_new = r0 @ r
        beta = (rho_new / rho) * (alpha / omega)
        p = r + beta * (p - omega * v)
        rho = rho_new
        residuals.append(norm(r))
    return x, residuals


if __name__ == "__main__":
    A, f = build_system()
    eps = 1e-10
    x = gauss(A, f)
    print("Решение x =", np.array2string(x, precision=10))
    print(f"{'Метод':26} {'Итерации':>8} {'Норма невязки':>15}")
    print(f"{'Гаусса':26} {'—':>8} {norm(f - A @ x):15.3e}")
    x = lu(A, f)
    print(f"{'LU-разложение':26} {'—':>8} {norm(f - A @ x):15.3e}")

    methods = [
        ("Якоби", iterate(A, f, jacobi_step, eps), "o-"),
        ("Зейделя", iterate(A, f, seidel_step, eps), "s--"),
        ("Верхняя релаксация", iterate(A, f, relaxation_step, eps), "^-"),
        ("Градиентный спуск", iterate(A, f, gradient_step, eps), "D-."),
        ("Минимальные невязки", iterate(A, f, minimum_residual_step, eps), "v:"),
        ("Сопряжённые градиенты", conjugate_gradients(A, f, eps), "x--"),
        ("BiCGStab", bicgstab(A, f, eps), "+-"),
    ]
    plt.figure(figsize=(9, 6))
    for name, (x, residuals), style in methods:
        print(f"{name:26} {len(residuals) - 1:8} {residuals[-1]:15.3e}")
        plt.semilogy(residuals, style, label=name, markerfacecolor="none")
    plt.title("Решение СЛАУ, II.10.5 м)")
    plt.xlabel("Номер итерации k")
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.ylabel("Норма невязки ‖f − Ax‖₂")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    folder = Path(__file__).parent / "graphs"
    folder.mkdir(exist_ok=True)
    plt.savefig(folder / "residuals.png", dpi=180)
    plt.show()
