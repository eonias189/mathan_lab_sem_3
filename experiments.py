"""Вариант 6. Запуск: python experiments.py [2|2.1|2.2|2.3|3.5|3.6]."""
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

def run_section_1():
    """Раздел 1: двойные интегралы, вариант 6 (a=2, b=2)."""
    a, b = 2.0, 2.0

    ns = [4, 8, 16, 32, 64]
    I1_exact = s.I1_analytic(a, b)
    I2_exact = s.I2_analytic(a, b)
    print(f"Вариант 6: a={a}, b={b}")
    print(f"I1 exact = {I1_exact:.12f}  (= 44/3)")
    print(f"I2 exact = {I2_exact:.12f}  (= 8/3)")

    rows1, rows2 = [], []
    for n in ns:
        m1 = s.midpoint_2d(s.f1, 0, a, 0, b, n)
        t1 = s.trapezoid_2d(s.f1, 0, a, 0, b, n)
        rows1.append((n, a/n, b/n, m1, abs(m1-I1_exact), t1, abs(t1-I1_exact)))

        g = lambda xi, eta: s.g_triangle(xi, eta, a, b)
        m2 = s.midpoint_2d(g, 0, 1, 0, 1, n)
        t2 = s.trapezoid_2d(g, 0, 1, 0, 1, n)
        rows2.append((n, 1/n, m2, abs(m2-I2_exact), t2, abs(t2-I2_exact)))

    print("\nI1 (прямоугольник): n, hx, hy, mid, err_mid, trap, err_trap")
    for r in rows1:
        print(f"{r[0]:3d} {r[1]:.4f} {r[2]:.4f} "
              f"{r[3]:.10f} {r[4]:.3e} {r[5]:.10f} {r[6]:.3e}")

    print("\nI2 (треугольник): n, h, mid, err_mid, trap, err_trap")
    for r in rows2:
        print(f"{r[0]:3d} {r[1]:.4f} "
              f"{r[2]:.10f} {r[3]:.3e} {r[4]:.10f} {r[5]:.3e}")

    # Графики ошибок
    h1 = np.array([r[1] for r in rows1])
    em1 = np.array([r[4] for r in rows1])
    et1 = np.array([r[6] for r in rows1])
    h2 = np.array([r[1] for r in rows2])
    em2 = np.array([r[3] for r in rows2])
    et2 = np.array([r[5] for r in rows2])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, h, em, et, title in [
        (axes[0], h1, em1, et1, "I1 (прямоугольник)"),
        (axes[1], h2, em2, et2, "I2 (треугольник)"),
    ]:
        m = em > 0
        ax.loglog(h[m], em[m], "o-", color=BLUE, label="средние прямоугольники")
        m = et > 0
        ax.loglog(h[m], et[m], "s-", color=RED, label="трапеции")
        ax.set_xlabel("шаг h")
        ax.set_ylabel("абсолютная ошибка")
        ax.set_title(title)
        ax.grid(True, which="both", ls=":")
        ax.legend()
    save(fig, "1_errors")

    # Области интегрирования
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    left.add_patch(plt.Rectangle((0, 0), a, b, fill=False, edgecolor=BLUE, lw=2))
    left.set(xlim=(-0.1*a, 1.1*a), ylim=(-0.1*b, 1.1*b), aspect="equal",
             xlabel="x", ylabel="y", title="I1: прямоугольник [0,2]×[0,2]")
    right.plot([0, a, 0, 0], [0, 0, b, 0], color=RED, lw=2)
    right.fill([0, a, 0], [0, 0, b], color=RED, alpha=0.15)
    right.set(xlim=(-0.1*a, 1.1*a), ylim=(-0.1*b, 1.1*b), aspect="equal",
              xlabel="x", ylabel="y", title="I2: треугольник x/2+y/2≤1")
    save(fig, "1_domains")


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


def draw_half_cylinder():
    radius = 1
    height = 4
    theta = np.linspace(0, np.pi, 100)

    fig = plt.figure(figsize=(6, 7), layout="constrained")
    ax = fig.add_subplot(projection="3d")

    # Изогнутая стенка.
    angle, z = np.meshgrid(theta, [0, height])
    ax.plot_surface(
        radius * np.cos(angle), radius * np.sin(angle), z,
        color="steelblue", alpha=0.35,
    )

    # Два основания: полукруги на высотах 0 и H.
    r, angle = np.meshgrid(np.linspace(0, radius, 20), theta)
    for level in (0, height):
        ax.plot_surface(
            r * np.cos(angle), r * np.sin(angle), np.full_like(r, level),
            color="steelblue", alpha=0.35,
        )
        ax.plot(radius * np.cos(theta), radius * np.sin(theta),
                zs=level, color="navy")

    # Плоская грань в плоскости y = 0.
    x, z = np.meshgrid([-radius, radius], [0, height])
    ax.plot_surface(x, np.zeros_like(x), z, color="orange", alpha=0.35)
    ax.text(0, 0, height / 2, "$y=0$")

    ax.plot([0, 0], [0, radius], [height, height], color="black")
    ax.text(0, radius / 2, height, "$R=1$")
    ax.plot([-radius, -radius], [0, 0], [0, height], color="black")
    ax.text(-radius, 0, height / 2, "$H=4$")

    ax.set(xlabel="$x$", ylabel="$y$", zlabel="$z$",
           xlim=(-radius, radius), ylim=(0, radius), zlim=(0, height))
    ax.set_box_aspect((2 * radius, radius, height))
    ax.view_init(elev=25, azim=-55)
    save(fig, "2_2_half_cylinder")


def draw_boxes():
    fig = plt.figure(figsize=(9, 4), layout="constrained")
    for index, angle in enumerate((np.pi / 6, 0), start=1):
        ax = fig.add_subplot(1, 2, index, projection="3d")
        u = np.array([0, 2, 2, 0, 0])
        v = np.array([0, 0, 2, 2, 0])
        x = u * np.cos(angle) - v * np.sin(angle)
        y = u * np.sin(angle) + v * np.cos(angle)
        for z in (0, 3):
            ax.plot(x, y, zs=z, color=BLUE)
        for i in range(4):
            ax.plot([x[i]] * 2, [y[i]] * 2, [0, 3], color=GREEN)
        labels = "xyz" if index == 1 else "uvw"
        ax.set(xlabel=labels[0], ylabel=labels[1], zlabel=labels[2],
               title="Исходная область" if index == 1 else "После замены")
        ax.set_box_aspect((np.ptp(x), np.ptp(y), 3))
        ax.set(xlim=(x.min(), x.max()), ylim=(0, y.max()), zlim=(0, 3))
        ax.view_init(24, -68)
    save(fig, "2_1_boxes")


def draw_hemisphere():
    fig = plt.figure(figsize=(6, 4), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    theta = np.linspace(0, 2 * np.pi, 100)
    angle, phi = np.meshgrid(theta, np.linspace(0, np.pi / 2, 40))
    ax.plot_surface(np.sin(phi) * np.cos(angle), np.sin(phi) * np.sin(angle),
                    np.cos(phi), color=BLUE, alpha=0.36)
    ax.plot(np.cos(theta), np.sin(theta), zs=0, color=BLUE)
    ax.plot([0, 1], [0, 0], [0, 0], color=RED)
    ax.text(0.35, 0, 0.04, "$R=1$")
    ax.text(-0.45, -0.65, 0, "$z=0$")
    ax.set(xlabel="x", ylabel="y", zlabel="z", xlim=(-1, 1),
           ylim=(-1, 1), zlim=(0, 1))
    ax.set_box_aspect((2, 2, 1))
    save(fig, "2_3_hemisphere")


def compare_integrals(task, bounds, integrand, jacobian, exact, volume):
    sizes = np.array([8, 16, 32, 64])
    errors = []
    print(f"{task}: I={exact:.12g}, V={volume:.12g}")
    print("n   h1 h2 h3   I_n   abs_error   rel_error   V_n   volume_error")
    for n in sizes:
        result = s.midpoint_triple(integrand, bounds, n)
        measured = s.midpoint_triple(jacobian, bounds, n)
        error = abs(result - exact)
        errors.append(error)
        steps = [(b - a) / n for a, b in bounds]
        print(n, *(f"{value:.12g}" for value in
                   (*steps, result, error, error / abs(exact), measured, abs(measured - volume))))

    fig, ax = plt.subplots(figsize=(6, 3.1), layout="constrained")
    ax.loglog(1 / sizes, errors, "o-", color=BLUE)
    ax.set_xticks(1 / sizes, [f"1/{n}" for n in sizes])
    ax.minorticks_off()
    ax.set(xlabel="Нормированный шаг h", ylabel="Абсолютная ошибка",
           title=f"Задача {task}. Метод средних прямоугольников")
    save(fig, task.replace(".", "_") + "_error")


def run_section_2(part="2"):
    if part in ("2", "2.1"):
        draw_boxes()
        compare_integrals("2.1", ((0, 2), (0, 2), (0, 3)),
                          lambda u, v, w: u**2 + v**2 + w**2,
                          lambda u, v, w: 1, 68, 12)
    if part in ("2", "2.2"):
        draw_half_cylinder()
        compare_integrals("2.2", ((0, 1), (0, np.pi), (0, 4)),
                          lambda r, theta, z: (1 + r**2 + z) * r,
                          lambda r, theta, z: r, 7 * np.pi, 2 * np.pi)
    if part in ("2", "2.3"):
        draw_hemisphere()
        compare_integrals("2.3", ((0, 1), (0, 2 * np.pi), (0, np.pi / 2)),
                          lambda r, theta, phi: r**4 * np.cos(phi)**2 * np.sin(phi),
                          lambda r, theta, phi: r**2 * np.sin(phi),
                          2 * np.pi / 15, 2 * np.pi / 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", nargs="?",
                    choices=["1", "2", "2.1", "2.2", "2.3", "3.5", "3.6"])
    part = parser.parse_args().part
    if part == "1":
        run_section_1()
    elif part is None or part.startswith("2"):
        run_section_2(part or "2")
    if part in (None, "3.5"):
        differences()
        dynamics()
        allocation()
    if part in (None, "3.6"):
        realistic()

    
