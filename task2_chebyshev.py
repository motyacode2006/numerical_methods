# -*- coding: utf-8 -*-

import os
import sys

import numpy as np

from task1_taylor import ci_series, A, B
# Из задания 2 беру готовые функции — не копирую их второй раз.
from task2_lagrange import lagrange, newton, uniform_nodes, chebyshev_nodes

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

GRID = np.linspace(A, B, 2001)     # густая сетка для графиков и погрешности

# Сколько узлов беру в основной демонстрации (то же, что в таблице задания 1).
N_NODES = 19


# ГЛАВНАЯ ФУНКЦИЯ: строит узлы Чебышева, интерполирует, считает погрешность,
# сравнивает с равномерной сеткой и рисует два графика в одном окне.
def main():
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    # 1) Узлы Чебышева и значения Ci в них
    xs = chebyshev_nodes(N_NODES)          # 19 узлов, сгущённых к краям
    fs = ci_series(xs)[0]

    out("=" * 78)
    out("ЗАДАНИЕ 2. Интерполяция на узлах Чебышева")
    out(f"Отрезок [{A}, {B}], узлов {N_NODES}, eps ряда = 1e-6")
    out("=" * 78)
    out("")
    out("Узлы Чебышева (обратите внимание: к краям отрезка они сгущаются):")
    out(f"{'i':>4} {'xi_i':>12} {'f_i = Ci(xi_i)':>20}")
    for i in range(len(xs)):
        out(f"{i:>4} {xs[i]:>12.6f} {fs[i]:>20.10f}")

    # 2) Погрешность интерполирования на узлах Чебышева
    exact = ci_series(GRID)[0]
    approx_lag = lagrange(GRID, xs, fs)
    approx_new = newton(GRID, xs, fs)

    eps_cheb = np.max(np.abs(exact - approx_lag))

    # Для сравнения — та же интерполяция на равномерной сетке из 19 узлов.
    xs_u = uniform_nodes(N_NODES)
    fs_u = ci_series(xs_u)[0]
    approx_u = lagrange(GRID, xs_u, fs_u)
    eps_uniform = np.max(np.abs(exact - approx_u))

    out("")
    out(f"Погрешность eps_n на узлах Чебышева : {eps_cheb:.3e}")
    out(f"Погрешность eps_n на равномерных    : {eps_uniform:.3e}")
    out(f"Выигрыш Чебышева                    : {eps_uniform / eps_cheb:.1f} раз")
    out("")
    out(f"Контроль Лагранж vs Ньютон (Чебышев): "
        f"{np.max(np.abs(approx_lag - approx_new)):.3e}")

    # 3) Погрешность в узлах и в серединах промежутков
    # В узлах должно быть ~0 (многочлен проходит через точки).
    out("")
    out("Проверка: погрешность в самих узлах Чебышева (должна быть ~0):")
    in_nodes = np.abs(ci_series(xs)[0] - lagrange(xs, xs, fs))
    out(f"    max = {np.max(in_nodes):.3e}")

    out("")
    out("Погрешность в серединах между узлами Чебышева:")
    mids = (xs[:-1] + xs[1:]) / 2
    e_mid = np.abs(ci_series(mids)[0] - lagrange(mids, xs, fs))
    out(f"    max = {np.max(e_mid):.3e}, min = {np.min(e_mid):.3e}")

    # 4) Сохраняю отчёт
    path = os.path.join(OUT_DIR, "task2_chebyshev_results.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nРезультаты записаны в файл: {path}")

    # 5) Графики
    try:
        import matplotlib.pyplot as plt

        # fig — окно, ax — две панели в нём.
        fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))

        # --- Панель 1: функция и два полинома (Чебышев и равномерный) ---
        ax[0].plot(GRID, exact, label="Ci(x) — ряд Тейлора", linewidth=2)
        ax[0].plot(GRID, approx_lag, "--", label="L_n(x) — узлы Чебышева")
        ax[0].plot(GRID, approx_u, ":", label="L_n(x) — равномерные узлы")
        ax[0].plot(xs, fs, "o", color="black", markersize=4,
                   label="узлы Чебышева")
        ax[0].set_title("1. Интерполяция: Чебышев против равномерной")
        ax[0].set_xlabel("x")
        ax[0].set_ylabel("y")
        ax[0].grid(True, alpha=0.3)
        ax[0].legend(fontsize=9)

        # --- Панель 2: погрешности eps(x) обеих сеток (лог. шкала) ---
        ax[1].semilogy(GRID, np.abs(exact - approx_lag), "-",
                       label="узлы Чебышева")
        ax[1].semilogy(GRID, np.abs(exact - approx_u), "-",
                       label="равномерные узлы")
        ax[1].set_title("2. Погрешность eps(x): Чебышев против равномерной")
        ax[1].set_xlabel("x")
        ax[1].set_ylabel("eps(x)  (лог. шкала)")
        ax[1].grid(True, alpha=0.3, which="both")
        ax[1].legend(fontsize=9)

        fig.suptitle("Задание 2. Интерполяция на узлах Чебышева", fontsize=14)
        fig.tight_layout()

        p_all = os.path.join(OUT_DIR, "task2_chebyshev_all_plots.png")
        fig.savefig(p_all, dpi=150)

        print(f"Все графики в одном окне. Сохранено: {p_all}")
        plt.show()   # одно окно с двумя графиками
    except ImportError:
        print("matplotlib не установлен — графики пропущены, расчёт готов.")


if __name__ == "__main__":
    main()
