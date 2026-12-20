# -*- coding: utf-8 -*-

import os
import sys

import numpy as np

# Импортирую из задания 1: ряд Тейлора (уже векторный) и границы отрезка.
from task1_taylor import ci_series, A, B, H

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Числа узлов, на которых изучаю зависимость погрешности (2, 3, ..., 19).
NODES_RANGE = list(range(2, 20))

# Густая сетка для поиска максимума погрешности и для графиков.
# Строится от числа узлов: чем больше узлов, тем гуще сетка (10*n + 1 точек).
def dense_grid(n_nodes):
    """Густая сетка из 10*n_nodes + 1 точек на [A, B]."""
    return np.linspace(A, B, 10 * n_nodes + 1)


#                         ИНТЕРПОЛЯЦИОННЫЙ МНОГОЧЛЕН ЛАГРАНЖА
# ЛАГРАНЖ: строит многочлен по таблице и считает его в точках x.
# Вход:  x — число или массив точек; xs — узлы; fs — значения Ci в узлах.
# Выход: значения L_n(x) той же формы, что x.
def lagrange(x, xs, fs):
    """Полином Лагранжа L_n(x). Работает и с числом, и с массивом x.

    xs, fs — узлы и значения в них (массивы numpy одинаковой длины).
    """
    x = np.asarray(x, dtype=float)        # принимаю и число, и массив
    xs = np.asarray(xs, dtype=float)
    fs = np.asarray(fs, dtype=float)
    n = len(xs) - 1                       # степень полинома(на 1 меньше числа узлов)

    total = np.zeros_like(x)              # накопитель, той же формы, что x
    for i in range(n + 1):
        # Базисный множитель l_i(x): произведение дробей по всем j != i.
        li = np.ones_like(x)
        for j in range(n + 1):
            if j == i:
                continue
            li *= (x - xs[j]) / (xs[i] - xs[j])
        total += fs[i] * li               # слагаемое f_i * l_i(x)
    return total


# СЕТКИ УЗЛОВ
# РАВНОМЕРНАЯ СЕТКА: n_nodes точек, равные промежутки от a до b.
# Вход: число узлов.  Выход: массив узлов.
def uniform_nodes(n_nodes):
    """Равномерные узлы: n_nodes точек от a до b включительно."""
    return np.linspace(A, B, n_nodes)


# СЕТКА ЧЕБЫШЕВА: узлы сгущаются к краям отрезка — меньше погрешность.
# Вход: число узлов.  Выход: массив узлов по возрастанию.
def chebyshev_nodes(n_nodes):
    """Корни полинома Чебышева на [a, b] (формула из методички):

        xi_i = (b-a)/2 * cos( (2i+1)pi / (2(n+1)) ) + (a+b)/2,  i = 0..n

    где n = n_nodes - 1. Узлы сгущаются к краям отрезка — именно поэтому
    на краях они дают меньшую погрешность, чем равномерная сетка.
    """
    n = n_nodes - 1
    i = np.arange(n_nodes)
    # Формула даёт узлы по убыванию (косинус убывает) — сортирую по
    # возрастанию, чтобы таблица в отчёте читалась слева направо.
    return np.sort(
        (B - A) / 2 * np.cos((2 * i + 1) * np.pi / (2 * (n + 1))) + (A + B) / 2
    )


# МАКСИМАЛЬНАЯ ПОГРЕШНОСТЬ: сравнивает полином с "истинной" Ci(x) на сетке.
# Вход:  nodes — узлы интерполяции; method — функция lagrange.
# Выход: одно число eps_n = max|Ci(x) - L_n(x)|.
def max_error(nodes, method):
    """Максимальная погрешность интерполирования на густой сетке.

    nodes  — узлы интерполяции,
    method — функция (lagrange).
    """
    grid = dense_grid(len(nodes))         # густая сетка от числа узлов
    fs = ci_series(nodes)[0]              # значения Ci в узлах (ряд Тейлора)
    approx = method(grid, nodes, fs)      # полином сразу во всех точках сетки
    exact = ci_series(grid)[0]            # "истинная" Ci(x) тем же рядом
    return float(np.max(np.abs(exact - approx)))


# ГЛАВНАЯ ФУНКЦИЯ: печатает таблицы, считает погрешности, рисует графики.
def main():
    lines = []

    def out(s=""):
        """Печатаю строку на экран И параллельно сохраняю её в отчёт."""
        print(s)
        lines.append(s)

    # 1) Таблица из задания 1 (равномерные узлы, h = 0.2)
    n = round((B - A) / H)
    xs = np.array([A + i * H for i in range(n + 1)])
    fs = ci_series(xs)[0]

    out("=" * 78)
    out("ЗАДАНИЕ 2. Интерполяция Ci(x): многочлен Лагранжа")
    out(f"Узлов: {n + 1} (степень многочлена n = {n}), отрезок [{A}, {B}]")
    out("=" * 78)

    # 3) Погрешность на полной таблице из задания 1
    eps_full = max_error(xs, lagrange)
    out("")
    out(f"Погрешность интерполирования по {n + 1} равномерным узлам:")
    out(f"    eps_n = max|Ci(x) - L_n(x)| = {eps_full:.3e}")

    # 4) Контрольные точки между узлами
    # В узлах погрешность нулевая по построению, поэтому смотрю середины.
    out("")
    out("Контроль в серединах промежутков между узлами:")
    out(f"{'x':>10} {'Ci(x)':>16} {'L_n(x)':>16} {'|разница|':>14}")
    mids = (xs[:-1] + xs[1:]) / 2
    ci_mid = ci_series(mids)[0]
    ln_mid = lagrange(mids, xs, fs)
    for k in range(len(mids)):
        out(f"{mids[k]:>10.4f} {ci_mid[k]:>16.10f} {ln_mid[k]:>16.10f} "
            f"{abs(ci_mid[k] - ln_mid[k]):>14.3e}")

    # 5) Зависимость погрешности от числа узлов
    # Для каждого числа узлов строю равномерную и чебышевскую сетку,
    # интерполирую и беру максимум погрешности.
    out("")
    out("Зависимость eps_max от числа узлов интерполяции:")
    out(f"{'узлов':>7} {'eps равномерно':>18} {'eps Чебышев':>18} {'лучше, раз':>12}")

    eps_uniform, eps_cheb = [], []
    for m in NODES_RANGE:
        e_u = max_error(uniform_nodes(m), lagrange)
        e_c = max_error(chebyshev_nodes(m), lagrange)
        eps_uniform.append(e_u)
        eps_cheb.append(e_c)
        ratio = e_u / e_c if e_c > 0 else float('inf')
        out(f"{m:>7} {e_u:>18.3e} {e_c:>18.3e} {ratio:>12.1f}")

    # 6) Сохранить отчёт
    path = os.path.join(OUT_DIR, "task2_results.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nРезультаты записаны в файл: {path}")

    # 7) Графики — все в ОДНОМ окне, три панели.
    try:
        import matplotlib.pyplot as plt

        grid = dense_grid(len(xs))
        exact_grid = ci_series(grid)[0]
        lag_grid = lagrange(grid, xs, fs)

        # fig — всё окно, ax — три панели в нём (1 строка, 3 столбца).
        fig, ax = plt.subplots(1, 3, figsize=(18, 5))

        # --- Панель 1: Ci(x) и полином Лагранжа по 19 узлам ---
        ax[0].plot(grid, exact_grid, label="Ci(x) — ряд Тейлора", linewidth=2)
        ax[0].plot(grid, lag_grid, "--", label="L_n(x) — Лагранж (19 узлов)")
        ax[0].plot(xs, fs, "o", color="black", markersize=4, label="узлы")
        ax[0].set_title("1. Ci(x) и многочлен Лагранжа")
        ax[0].set_xlabel("x")
        ax[0].set_ylabel("y")
        ax[0].grid(True, alpha=0.3)
        ax[0].legend(fontsize=9)

        # --- Панель 2: погрешность eps(x) на полной таблице ---
        ax[1].plot(grid, np.abs(exact_grid - lag_grid), color="crimson")
        ax[1].set_yscale("log")
        ax[1].set_title("2. Погрешность eps(x) = |Ci(x) - L_n(x)|")
        ax[1].set_xlabel("x")
        ax[1].set_ylabel("eps(x)  (лог. шкала)")
        ax[1].grid(True, alpha=0.3, which="both")

        # --- Панель 3: eps_max против числа узлов, две сетки ---
        ax[2].semilogy(NODES_RANGE, eps_uniform, "o-", label="равномерная сетка")
        ax[2].semilogy(NODES_RANGE, eps_cheb, "s-", label="узлы Чебышева")
        ax[2].set_title("3. Зависимость eps_max от числа узлов")
        ax[2].set_xlabel("число узлов интерполяции")
        ax[2].set_ylabel("eps_max  (лог. шкала)")
        ax[2].grid(True, alpha=0.3, which="both")
        ax[2].legend(fontsize=9)

        fig.suptitle("Задание 2. Интерполяция Ci(x): многочлен Лагранжа",
                     fontsize=14)
        fig.tight_layout()                       # чтобы подписи не наезжали

        p_all = os.path.join(OUT_DIR, "task2_all_plots.png")
        fig.savefig(p_all, dpi=150)

        print(f"Все графики в одном окне. Сохранено: {p_all}")
        plt.show()   # одно окно с тремя графиками
    except ImportError:
        print("matplotlib не установлен — графики пропущены, расчёт готов.")


if __name__ == "__main__":
    main()
