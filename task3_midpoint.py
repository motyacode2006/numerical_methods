# -*- coding: utf-8 -*-

# Задание 3. Численное интегрирование для Ci(x).
# Считаем Ci(x) = gamma + ln(x) + integral(0, x) phi(t) dt,
# где phi(t) = (cos(t) - 1) / t.
# Реализованы шесть квадратурных формул:
# левые, правые, центральные прямоугольники, трапеции,
# Симпсон и Гаусс-2. Точность интеграла контролируем правилом
# Рунге: удваиваем N, пока |S^N - S^{2N}| <= EPS_INT.

import os
import sys

import numpy as np

# Импорт из первого задания: эталон Ci(x) и константы A, B, H.
# Если файла нет — берём запасные значения, чтобы код запускался.
try:
    from task1_taylor import ci_series as _ci_series_task1, A, B, H, EPS, GAMMA
except ImportError:
    GAMMA = 0.5772156649015329
    A = 0.4
    B = 4.0
    H = 0.2
    EPS = 1e-6
    _ci_series_task1 = None

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

EPS_INT = 1e-4  # точность вычисления интеграла
OUT_DIR = os.path.dirname(os.path.abspath(__file__))


# Эталон: значение Ci(x) по ряду Тейлора из задания 1.
def ci_exact_ref(x, eps=EPS):
    """Возвращает эталонное значение Ci(x) по ряду Тейлора из задания 1."""
    if _ci_series_task1 is not None:
        return _ci_series_task1(x, eps=eps)[0]
    return _ci_taylor_fallback(x, eps=eps)[0]


# Подынтегральная функция phi(t) = (cos(t) - 1) / t.
# В нуле — устранимый разрыв, предел равен 0.
def phi(t):
    """
    Подынтегральная функция phi(t) = (cos(t) - 1) / t.
    Работает и со скаляром, и с массивом numpy.
    В точке t = 0 по пределу (cos(t) - 1)/t ~ -t/2 -> 0 (устранимый разрыв),
    поэтому при |t| < 1e-12 возвращаю 0.0, чтобы избежать деления на ноль.
    """
    t_arr = np.asarray(t, dtype=float)
    safe_mask = np.abs(t_arr) >= 1e-12
    result = np.zeros_like(t_arr)
    # Считаю дробь только там, где |t| не слишком близок к нулю
    result[safe_mask] = (np.cos(t_arr[safe_mask]) - 1.0) / t_arr[safe_mask]
    if np.isscalar(t):
        return float(result)
    return result


# Квадратурные формулы на отрезке [c, d]:
# левые, правые, центральные прямоугольники, трапеции,
# Симпсон и Гаусс-2.

# Левые прямоугольники.
def left_integral(c, d, n_sub):
    """
    Составная квадратурная формула левых прямоугольников на [c, d]:
        S^N = sum_{i=1}^{N} h_N * phi(z_{i-1}),
    где h_N = (d - c) / N, а z_i = c + i * h_N.
    """
    if n_sub < 1:
        raise ValueError("Число разбиений n_sub должно быть >= 1")
    if abs(d - c) < 1e-15:
        return 0.0

    h_n = (d - c) / n_sub
    # Левые концы i-го отрезка: z_{i-1} = c + (i-1)*h_N, i = 1..N
    i = np.arange(0, n_sub, dtype=float)
    z_left = c + i * h_n
    return float(h_n * np.sum(phi(z_left)))


# Правые прямоугольники.
def right_integral(c, d, n_sub):
    """
    Составная квадратурная формула правых прямоугольников на [c, d]:
        S^N = sum_{i=1}^{N} h_N * phi(z_i),
    где h_N = (d - c) / N, а z_i = c + i * h_N.
    """
    if n_sub < 1:
        raise ValueError("Число разбиений n_sub должно быть >= 1")
    if abs(d - c) < 1e-15:
        return 0.0

    h_n = (d - c) / n_sub
    # Правые концы i-го отрезка: z_i = c + i*h_N, i = 1..N
    i = np.arange(1, n_sub + 1, dtype=float)
    z_right = c + i * h_n
    return float(h_n * np.sum(phi(z_right)))


# Центральные прямоугольники.
def midpoint_integral(c, d, n_sub):
    """
    Составная квадратурная формула центральных прямоугольников на [c, d]:
        S^N = sum_{i=1}^{N} h_N * phi((z_{i-1} + z_i) / 2),
    где h_N = (d - c) / N, а z_i = c + i * h_N.
    """
    if n_sub < 1:
        raise ValueError("Число разбиений n_sub должно быть >= 1")
    if abs(d - c) < 1e-15:
        return 0.0

    h_n = (d - c) / n_sub
    # Середины i-го отрезка: c + (i - 0.5) * h_n, i = 1..N
    i = np.arange(1, n_sub + 1, dtype=float)
    z_mid = c + (i - 0.5) * h_n
    return float(h_n * np.sum(phi(z_mid)))


# Трапеции.
def trapezoid_integral(c, d, n_sub):
    """
    Составная квадратурная формула трапеций на [c, d]:
        S^N = h_N * (0.5*phi(z_0) + phi(z_1) + ... + phi(z_{N-1}) + 0.5*phi(z_N)).
    """
    if n_sub < 1:
        raise ValueError("Число разбиений n_sub должно быть >= 1")
    if abs(d - c) < 1e-15:
        return 0.0

    h_n = (d - c) / n_sub
    z = c + np.arange(n_sub + 1, dtype=float) * h_n
    f = phi(z)
    return float(h_n * (0.5 * f[0] + np.sum(f[1:-1]) + 0.5 * f[-1]))


# Симпсон.
def simpson_integral(c, d, n_sub):
    """
    Составная квадратурная формула Симпсона на [c, d].
    Требует чётного n_sub: при нечётном увеличиваем на 1.
    """
    if n_sub < 1:
        raise ValueError("Число разбиений n_sub должно быть >= 1")
    if abs(d - c) < 1e-15:
        return 0.0
    if n_sub % 2 == 1:
        n_sub += 1

    h_n = (d - c) / n_sub
    z = c + np.arange(n_sub + 1, dtype=float) * h_n
    f = phi(z)
    s = f[0] + f[-1] + 4.0 * np.sum(f[1:-1:2]) + 2.0 * np.sum(f[2:-1:2])
    return float(h_n / 3.0 * s)


# Гаусс-2: на каждом подотрезке два узла ±1/sqrt(3) с весами 1, 1.
def gauss2_integral(c, d, n_sub):
    """
    Составная квадратура Гаусса (2 узла) на каждом подотрезке [z_{i-1}, z_i].
    Узлы на [-1, 1]: ±1/sqrt(3), веса: 1, 1.
    """
    if n_sub < 1:
        raise ValueError("Число разбиений n_sub должно быть >= 1")
    if abs(d - c) < 1e-15:
        return 0.0

    h_n = (d - c) / n_sub
    z = c + np.arange(n_sub + 1, dtype=float) * h_n
    a_i, b_i = z[:-1], z[1:]
    mid = 0.5 * (a_i + b_i)
    half = 0.5 * (b_i - a_i)
    x1 = mid - half / np.sqrt(3.0)
    x2 = mid + half / np.sqrt(3.0)
    return float(np.sum(half * (phi(x1) + phi(x2))))


# Ci(x) для одной точки: контроль точности по правилу Рунге.
# Удваиваем N, пока |S^N - S^{2N}| > EPS_INT.
# Затем Ci = gamma + ln(x) + S^{2N}.

# По левым прямоугольникам.
def ci_left_single(x, eps_int=EPS_INT):
    """То же, что ci_midpoint_single, но по формуле левых прямоугольников."""
    n = 1
    s_n = left_integral(0.0, x, n)
    s_2n = left_integral(0.0, x, 2 * n)

    while abs(s_n - s_2n) > eps_int:
        n *= 2
        s_n = s_2n
        s_2n = left_integral(0.0, x, 2 * n)

    n_final = 2 * n
    diff_last = abs(s_n - s_2n)
    ci_approx = GAMMA + np.log(x) + s_2n
    return float(ci_approx), int(n_final), float(diff_last)


# По правым прямоугольникам.
def ci_right_single(x, eps_int=EPS_INT):
    """То же, что ci_midpoint_single, но по формуле правых прямоугольников."""
    n = 1
    s_n = right_integral(0.0, x, n)
    s_2n = right_integral(0.0, x, 2 * n)

    while abs(s_n - s_2n) > eps_int:
        n *= 2
        s_n = s_2n
        s_2n = right_integral(0.0, x, 2 * n)

    n_final = 2 * n
    diff_last = abs(s_n - s_2n)
    ci_approx = GAMMA + np.log(x) + s_2n
    return float(ci_approx), int(n_final), float(diff_last)


# По центральным прямоугольникам.
def ci_midpoint_single(x, eps_int=EPS_INT):
    """
    Вычисляет приближённое значение Ci(x) для одной точки x > 0,
    вычисляя интеграл от 0 до x по формуле центральных прямоугольников
    с контролем точности |S^N - S^{2N}| <= eps_int.

    Возвращает:
        ci_approx — приближённое значение Ci(x),
        n_final   — число разбиений N, на котором достигнута точность,
        diff_last — итоговая разница |S^N - S^{2N}| для контроля.
    """
    n = 1
    s_n = midpoint_integral(0.0, x, n)
    s_2n = midpoint_integral(0.0, x, 2 * n)

    # Крутим цикл, пока разница между разбиениями N и 2N больше eps_int
    while abs(s_n - s_2n) > eps_int:
        n *= 2
        s_n = s_2n  # переиспользуем уже посчитанное значение
        s_2n = midpoint_integral(0.0, x, 2 * n)

    n_final = 2 * n
    diff_last = abs(s_n - s_2n)
    ci_approx = GAMMA + np.log(x) + s_2n
    return float(ci_approx), int(n_final), float(diff_last)


# По трапециям.
def ci_trapezoid_single(x, eps_int=EPS_INT):
    """То же, что ci_midpoint_single, но по формуле трапеций."""
    n = 2  # трапециям нужно минимум 2 отрезка для удвоения
    s_n = trapezoid_integral(0.0, x, n)
    s_2n = trapezoid_integral(0.0, x, 2 * n)

    while abs(s_n - s_2n) > eps_int:
        n *= 2
        s_n = s_2n
        s_2n = trapezoid_integral(0.0, x, 2 * n)

    n_final = 2 * n
    diff_last = abs(s_n - s_2n)
    ci_approx = GAMMA + np.log(x) + s_2n
    return float(ci_approx), int(n_final), float(diff_last)


# По Симпсону.
def ci_simpson_single(x, eps_int=EPS_INT):
    """То же, что ci_midpoint_single, но по формуле Симпсона."""
    n = 2  # Симпсону нужен чётный n_sub
    s_n = simpson_integral(0.0, x, n)
    s_2n = simpson_integral(0.0, x, 2 * n)

    while abs(s_n - s_2n) > eps_int:
        n *= 2
        s_n = s_2n
        s_2n = simpson_integral(0.0, x, 2 * n)

    n_final = 2 * n
    diff_last = abs(s_n - s_2n)
    ci_approx = GAMMA + np.log(x) + s_2n
    return float(ci_approx), int(n_final), float(diff_last)


# По Гауссу-2.
def ci_gauss2_single(x, eps_int=EPS_INT):
    """То же, что ci_midpoint_single, но по квадратуре Гаусса-2."""
    n = 1
    s_n = gauss2_integral(0.0, x, n)
    s_2n = gauss2_integral(0.0, x, 2 * n)

    while abs(s_n - s_2n) > eps_int:
        n *= 2
        s_n = s_2n
        s_2n = gauss2_integral(0.0, x, 2 * n)

    n_final = 2 * n
    diff_last = abs(s_n - s_2n)
    ci_approx = GAMMA + np.log(x) + s_2n
    return float(ci_approx), int(n_final), float(diff_last)


# Векторные обёртки: применяем *_single к каждой точке массива xs.

def _vector_wrap(xs, single_func, eps_int):
    """Общий каркас векторной обёртки: применяем single_func к каждой точке."""
    xs_arr = np.atleast_1d(np.asarray(xs, dtype=float))
    ci_vals = np.zeros_like(xs_arr)
    n_vals = np.zeros(xs_arr.shape, dtype=int)
    diffs = np.zeros_like(xs_arr)

    for idx, x_val in enumerate(xs_arr):
        val, n_used, d_last = single_func(float(x_val), eps_int=eps_int)
        ci_vals[idx] = val
        n_vals[idx] = n_used
        diffs[idx] = d_last

    return ci_vals, n_vals, diffs


def ci_left_vector(xs, eps_int=EPS_INT):
    """Векторная обёртка над ci_left_single."""
    return _vector_wrap(xs, ci_left_single, eps_int)


def ci_right_vector(xs, eps_int=EPS_INT):
    """Векторная обёртка над ci_right_single."""
    return _vector_wrap(xs, ci_right_single, eps_int)


def ci_midpoint_vector(xs, eps_int=EPS_INT):
    """Векторная обёртка над ci_midpoint_single."""
    return _vector_wrap(xs, ci_midpoint_single, eps_int)


def ci_trapezoid_vector(xs, eps_int=EPS_INT):
    """Векторная обёртка над ci_trapezoid_single."""
    return _vector_wrap(xs, ci_trapezoid_single, eps_int)


def ci_simpson_vector(xs, eps_int=EPS_INT):
    """Векторная обёртка над ci_simpson_single."""
    return _vector_wrap(xs, ci_simpson_single, eps_int)


def ci_gauss2_vector(xs, eps_int=EPS_INT):
    """Векторная обёртка над ci_gauss2_single."""
    return _vector_wrap(xs, ci_gauss2_single, eps_int)


# main: строим сетку, считаем шесть формул, сравниваем с эталоном,
# печатаем таблицы, сохраняем отчёт.
def main():
    lines = []

    def out(s=""):
        """Печатаю строку на экран И параллельно сохраняю её в отчёт."""
        print(s)
        lines.append(s)

    # 1) Та же сетка узлов, что и в задании 1: x_i = A + i*H
    n_steps = round((B - A) / H)
    xs = np.array([A + i * H for i in range(n_steps + 1)], dtype=float)

    # 2) Считаем Ci(x) шестью формулами
    ci_left,   n_left,   diff_left   = ci_left_vector(xs, eps_int=EPS_INT)
    ci_right,  n_right,  diff_right  = ci_right_vector(xs, eps_int=EPS_INT)
    ci_mid,    n_mid,    diff_mid    = ci_midpoint_vector(xs, eps_int=EPS_INT)
    ci_trap,   n_trap,   diff_trap   = ci_trapezoid_vector(xs, eps_int=EPS_INT)
    ci_simp,   n_simp,   diff_simp   = ci_simpson_vector(xs, eps_int=EPS_INT)
    ci_gauss,  n_gauss,  diff_gauss  = ci_gauss2_vector(xs, eps_int=EPS_INT)

    # 3) Эталон из задания 1 и погрешности каждой формулы
    ci_ref = ci_exact_ref(xs, eps=EPS)
    err_left   = np.abs(ci_ref - ci_left)
    err_right  = np.abs(ci_ref - ci_right)
    err_mid    = np.abs(ci_ref - ci_mid)
    err_trap   = np.abs(ci_ref - ci_trap)
    err_simp   = np.abs(ci_ref - ci_simp)
    err_gauss  = np.abs(ci_ref - ci_gauss)

    out("=" * 110)
    out("ЗАДАНИЕ 3. Шесть квадратурных формул для Ci(x)")
    out(f"Отрезок [{A}, {B}], шаг h = {H}, узлов n+1 = {n_steps + 1}, "
        f"eps_инт = {EPS_INT:g}, eps_эталон = {EPS:g}")
    out("=" * 110)
    out("")

    # Таблица по каждой формуле
    def print_table(title, ci_vals, n_vals, diff_vals, err_vals):
        out(title)
        out(f"{'i':>3} {'x_i':>8} {'Ci_кв (S)':>16} {'Ci_эталон':>16} "
            f"{'N':>7} {'|S^N-S^2N|':>13} {'error':>13}")
        out("-" * 110)
        for i in range(len(xs)):
            out(f"{i:>3} {xs[i]:>8.4f} {ci_vals[i]:>16.10f} {ci_ref[i]:>16.10f} "
                f"{n_vals[i]:>7d} {diff_vals[i]:>13.3e} {err_vals[i]:>13.3e}")
        out("-" * 110)
        out(f"Максимальная фактическая погрешность |Ci_эталон - Ci_кв|: "
            f"{np.max(err_vals):.3e}")
        out(f"Максимальное число разбиений N: {np.max(n_vals)}")
        out("")

    print_table("Формула ЛЕВЫХ прямоугольников:",
                ci_left, n_left, diff_left, err_left)
    print_table("Формула ПРАВЫХ прямоугольников:",
                ci_right, n_right, diff_right, err_right)
    print_table("Формула ЦЕНТРАЛЬНЫХ прямоугольников:",
                ci_mid, n_mid, diff_mid, err_mid)
    print_table("Формула ТРАПЕЦИЙ:",
                ci_trap, n_trap, diff_trap, err_trap)
    print_table("Формула СИМПСОНА:",
                ci_simp, n_simp, diff_simp, err_simp)
    print_table("Формула ГАУССА-2:",
                ci_gauss, n_gauss, diff_gauss, err_gauss)

    # Сводная таблица сравнения всех шести формул
    out("Сводное сравнение шести формул:")
    out(f"{'формула':>22} {'max error':>16} {'max N':>10}")
    out("-" * 52)
    out(f"{'левые':>22} {np.max(err_left):>16.3e} {np.max(n_left):>10d}")
    out(f"{'правые':>22} {np.max(err_right):>16.3e} {np.max(n_right):>10d}")
    out(f"{'центральные':>22} {np.max(err_mid):>16.3e} {np.max(n_mid):>10d}")
    out(f"{'трапеции':>22} {np.max(err_trap):>16.3e} {np.max(n_trap):>10d}")
    out(f"{'Симпсон':>22} {np.max(err_simp):>16.3e} {np.max(n_simp):>10d}")
    out(f"{'Гаусс-2':>22} {np.max(err_gauss):>16.3e} {np.max(n_gauss):>10d}")

    # Сохраняем отчёт рядом со скриптом
    path = os.path.join(OUT_DIR, "task3_midpoint_results.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nРезультаты записаны в файл: {path}")


if __name__ == "__main__":
    main()
