"""Вариант 6. Запуск: python experiments.py [3.5|3.6]."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import solution as s

LAM, MU, C = 1350., 150., 10.
A, B = 2., 3.
RATES = np.array([MU, 200.])
R = LAM/RATES
OPT = R + np.sqrt(B*R/A)
U = R[0]/OPT[0]
K = LAM*(1-U)**2/(4*U)
INITIAL = s.equilibrium(LAM, MU, U)
DT, TAU = 0.001, 0.01
SCALE = np.array([5e-5, 10.])
FIGURES = Path(__file__).resolve().parent / "figures"
BLUE, RED, GREEN = "#22568A", "#C34B27", "#087B70"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.22, "legend.frameon": False,
                     "lines.linewidth": 1.7, "pdf.fonttype": 42})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / (name+".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


@lru_cache(maxsize=256)
def run_day(u, k, dt=DT):
    return s.day(u, k, LAM, MU, A, B, INITIAL, dt, TAU)


def day_cost(pair):
    try:
        return run_day(*pair).mean
    except ValueError:
        # Такая точка исключается из спуска и из линий уровня.
        return np.inf


def tune():
    start = np.array([U, K])
    base = day_cost(start)

    def objective(z):
        return 1e6*(day_cost(start + SCALE*z)-base)

    def grad(z):
        return s.gradient(objective, z, [0.02, 0.01])

    z = s.descent(objective, grad, [0., 0.], lambda n: 1.1, 0.005, 60, backtrack=True)
    path = start + z*SCALE
    for i, x in enumerate(path):
        print(f"{i:2d}  u={x[0]:.10f}  k={x[1]:.7f}  cost={day_cost(x):.12f}")
    print("Нормы градиента в начале и конце:", np.linalg.norm(grad(z[0])),
          np.linalg.norm(grad(z[-1])))
    return path


def contour_grid():
    us, ks = np.linspace(.71005, .71060, 23), np.arange(35., 81., 5.)
    with ProcessPoolExecutor(max_workers=4) as pool:
        values = list(pool.map(day_cost, [(u, k) for k in ks for u in us]))
    return us, ks, np.array(values).reshape(len(ks), len(us))


def differences():
    point = np.array([LAM, C])
    spare = MU*C-LAM
    exact = 1/spare**2
    steps = np.array([float(f"{m}e{j}") for j in range(-13, 2) for m in (1, 2, 5)] + [100.])
    fig, ax = plt.subplots(figsize=(7, 2.85), layout="constrained")
    for central, label, color in [(False, "Односторонняя", RED), (True, "Центральная", BLUE)]:
        vals = np.array([s.partial(lambda x: s.delay(x, MU), point, 0, h, central)
                         for h in steps])
        err = abs(vals-exact)
        idx = err.argmin()
        print(label, "h, D, абсолютная и относительная ошибки:",
              steps[idx], vals[idx], err[idx], err[idx]/exact)
        ax.loglog(steps, err, ".-", color=color, label=label, markersize=4)
        ax.scatter(steps[idx], err[idx], s=65, color=color, edgecolor="white", zorder=4)
    ax.set(xlabel="Шаг h, запросов/с", ylabel="Абсолютная ошибка, с²/запрос")
    ax.legend(loc="upper center", ncols=2)
    save(fig, "3_5_diff")

    h = np.arange(1., spare)
    truth = 1/(spare-h)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.85), layout="constrained")
    for order, color in enumerate([RED, BLUE, GREEN], 1):
        err = abs(s.forecast(spare, h, order)-truth)
        print(f"P{order}: ошибки при h=75, 135, 149:", err[[74, 134, 148]])
        assert np.allclose(err/truth, (h/spare)**(order+1))
        left.semilogy(h, 1000*err, color=color, label=f"Порядок {order}")
        right.plot(h, 100*err/truth, color=color)
    for ax in (left, right):
        ax.set(xlabel="Прирост h, запросов/с", xticks=[0, 50, 100, 150], xlim=(0, 150))
        ax.axvline(spare/2, linestyle=":", color="0.5")
    left.set_ylabel("Абсолютная ошибка, мс")
    right.set_ylabel("Относительная ошибка, %")
    left.legend(fontsize=9)
    save(fig, "3_5_taylor")


def dynamics():
    u, k = .75, 10.
    q0, c0 = s.equilibrium(LAM, MU, u)
    nu = s.eigenvalues(LAM, u, k)
    exact = min(-2*nu.real/abs(nu)**2)
    limit = s.euler_limit(LAM, MU, u, k)
    print("Собственные числа:", nu, "граница (теория, эксперимент), Δ, δ:",
          exact, limit, abs(limit-exact), abs(limit/exact-1))
    fig, axes = plt.subplots(2, 1, figsize=(7., 3.65), sharex=True, layout="constrained")
    for dt, color in [(0.0195, BLUE), (0.020, RED)]:
        t, q, c = s.simulate(LAM, MU, u, k, (q0+.001, c0), dt, 60)
        print("dt, множители, конечные отклонения:", dt, 1+dt*nu, q[-1]-q0, c[-1]-c0)
        for ax, dev in zip(axes, (q-q0, c-c0)):
            ax.plot(t, dev, ".-", markersize=3, lw=1., color=color, label=f"Δt = {1000*dt:g} мс")
    axes[0].set_ylabel("q − 3, запросов")
    axes[1].set(xlabel="Время, с", ylabel="c − 12, реплик", xlim=(0, 1.2))
    axes[0].legend(ncols=2, loc="upper left")
    save(fig, "3_5_euler")

    for u in [.6, .75, .9]:
        rate = LAM*(1-u)**2/u
        limits = [s.flapping_limit(LAM, MU, u, r/rate, eps)
                  for r, eps in [(.02, 1e-8), (.01, 1e-8), (.01, 1e-10)]]
        print("u, теория, пороги, Δ, δ:", u, rate/4, limits,
              limits[1]-rate/4, limits[1]*4/rate-1)

    u = .75
    rate = LAM*(1-u)**2/u
    offset = .001*c0
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.7), layout="constrained")
    for k, color in [(26., BLUE), (30., RED), (32., GREEN)]:
        t, _, c = s.simulate(LAM, MU, u, k, (q0, c0+offset), .01/rate, 6000)
        d = (c-c0)/offset
        left.plot(t, d, color=color, label=f"k = {k:g}")
        right.plot(t, d, color=color)
    left.set(xlim=(0, .24), xlabel="Время, с", ylabel="Отклонение / начальное")
    left.legend(fontsize=9)
    right.set_yscale("symlog", linthresh=1e-8)
    right.axhspan(-1e-8, 1e-8, color="0.88")
    right.set(xlim=(.10, .45), ylim=(-.01, .01), xlabel="Время, с",
              title="Малые отклонения", yticks=[-.01, -1e-5, -1e-8, 0, 1e-8, 1e-5, .01])
    save(fig, "3_5_flap")


def allocation():
    def f(c):
        return s.cost(c, RATES, LAM, A, B)

    print("Аналитический минимум:", *OPT, f(OPT), "Старт:", f([10, 10]))
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 3.1),
                                      width_ratios=(1.35, 1), layout="constrained")
    x, y = np.meshgrid(np.linspace(9.8, 16.3, 400), np.linspace(9.91, 10.02, 200))
    z = s.cost([x, y], RATES[:, None, None], LAM, A, B)
    lines = left.contour(x, y, z, levels=[58.925, 58.926, 58.93, 59, 59.5, 60, 61, 64, 70],
                         colors="#9FAEB8", linewidths=.9)
    left.clabel(lines, levels=[59, 60, 61, 64, 70], fontsize=8, colors="#475B6E",
                manual=[(10.1, 9.94), (10.5, 9.95), (12, 9.95), (14.3, 10.01), (15.25, 10.01)])
    for name, eta, color in [("Постоянный", lambda n: .14, BLUE),
                             ("Убывающий", lambda n: .24/np.sqrt(1+.1*n), RED)]:
        path = s.descent(f, lambda x: s.gradient(f, x, 1e-5), [10., 10.], eta, 1e-6)
        end = path[-1]
        delta = np.abs(np.r_[end-OPT, f(end)-f(OPT)])
        print(name, "шагов:", len(path)-1, "точка и затраты:", *end, f(end),
              "Δ:", delta, "δ:", delta/np.r_[OPT, f(OPT)])
        left.plot(*path.T, ".-", color=color, ms=4)
        right.semilogy(np.linalg.norm(path-OPT, axis=1), color=color, label=name)
    left.scatter(*OPT, marker="*", color="black", s=95, zorder=5)
    left.annotate("Старт", (10, 10), (10.15, 10.006))
    left.annotate("Минимум", OPT, (11.8, 9.916))
    left.set(xlabel="Первое звено, реплик", ylabel="Второе звено, реплик")
    right.set(xlabel="Номер шага", ylabel="Расстояние до минимума")
    right.legend(fontsize=9)
    save(fig, "3_5_gd")


def draw_day(path, us, ks, values):
    fig, ax = plt.subplots(figsize=(7, 3.35), layout="constrained")
    levels = [.04, .12, .3, .6, 1, 2, 4, 8, 12, 16, 20, 24, 28]
    excess = 1e6*(values-day_cost(path[-1]))
    colors = plt.get_cmap("viridis")(np.linspace(.52, .12, len(levels)))
    lines = ax.contour(us, ks, excess, levels=levels, colors=colors, linewidths=1.15)
    ax.clabel(lines, levels=[.12, .6, 1, 2, 4, 8, 12, 16, 20, 24, 28], fontsize=8, fmt="%g")
    ax.plot(*path.T, "o-", color=RED, ms=4, lw=2)
    ax.scatter(*path[0], s=47, color=BLUE, zorder=4)
    ax.scatter(*path[-1], s=110, color="black", marker="*", zorder=4)
    ax.annotate("Старт", path[0], (7, -4), textcoords="offset points")
    ax.annotate("Итог", path[-1], (9, 0), textcoords="offset points")
    ax.ticklabel_format(useOffset=False, axis="x")
    ax.set(xlabel="Целевая загрузка u₀", ylabel="Коэффициент k, с⁻¹")
    save(fig, "3_6_contour")

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.85), layout="constrained")
    for (u, k), label, color in [(path[0], "Исходная", BLUE), (path[-1], "Новая", RED)]:
        # Повторный расчёт участка непрерывным методом Эйлера, начиная за 2 с до скачка.
        start = s.PEAK-2
        t, q, c = s.simulate(lambda t: s.traffic(start+t, LAM), MU, u, k,
                             s.equilibrium(s.traffic(start, LAM), MU, u), DT, 2300, TAU)
        left.plot(t-2, q, color=color, label=label)
        right.plot(t-2, c, color=color)
        result = run_day(u, k)
        assert abs(q.max()-result.max_queue) < 1e-8
        assert abs(c.max()-result.max_resource) < 1e-8
    for ax in (left, right):
        ax.set(xlim=(-.01, .30), xlabel="Время от начала всплеска, с")
    left.set_ylabel("Очередь, запросов")
    right.set_ylabel("Ресурс, реплик")
    left.legend(fontsize=9)
    save(fig, "3_6_peak")


def realistic():
    path = tune()
    for dt in [.002, DT, DT/2, DT/4]:
        first, last = (run_day(*p, dt) for p in (path[0], path[-1]))
        print("Шаг, затраты до и после, снижение, %:", dt, first.mean, last.mean,
              100*(1-last.mean/first.mean))
        print("Пики (q, c):", first.max_queue, first.max_resource,
              last.max_queue, last.max_resource, "Стыки:", max(first.mismatch, last.mismatch))
    draw_day(path, *contour_grid())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", nargs="?", choices=["3.5", "3.6"])
    part = parser.parse_args().part
    if part != "3.6":
        differences()
        dynamics()
        allocation()
    if part != "3.5":
        realistic()
