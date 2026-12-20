"""Численные методы для разделов 2, 3.5 и 3.6. Единица времени — секунда."""
from collections import deque
from dataclasses import dataclass

import numpy as np


def partial(f, x, i, h, central=True):
    """Производная скалярной функции по координате с индексом i."""
    x = np.asarray(x, dtype=float)
    if h <= 0:
        raise ValueError("Шаг разности должен быть положительным")
    e = np.zeros_like(x)
    e[i] = h
    if central:
        return (f(x + e) - f(x - e)) / (2 * h)
    return (f(x + e) - f(x)) / h


def gradient(f, x, h, central=True):
    steps = np.broadcast_to(h, np.shape(x))
    return np.array([partial(f, x, i, step, central) for i, step in enumerate(steps)])


def delay(x, mu):
    lam, c = x
    if mu*c <= lam:
        raise ValueError("Нет запаса мощности")
    return 1 / (mu*c - lam)


def forecast(s, h, order):
    """Частичная сумма ряда Тейлора для T при увеличении потока на h."""
    return sum((h/s)**i for i in range(order+1)) / s


def equilibrium(lam, mu, u0):
    return u0/(1-u0), lam/(mu*u0)


def eigenvalues(lam, u0, k):
    A = lam*(1-u0)**2/u0
    return np.roots([1, A, k*A])


def _step(q, c, load, past, lam, mu, u0, k, dt):
    # Обе правые части вычисляются до обновления состояния.
    return q + dt*(lam - mu*c*load), c + dt*k*c*(past/u0 - 1)


def _steps(seconds, dt):
    n = round(seconds/dt)
    if seconds < 0 or abs(n*dt-seconds) > 1e-9:
        raise ValueError("Время должно быть кратно шагу")
    return n


def simulate(flow, mu, u0, k, initial, dt, steps, tau=0):
    """Явный Эйлер. flow — число или функция времени, история постоянна."""
    if dt <= 0 or not 0 < u0 < 1 or k <= 0:
        raise ValueError("Недопустимый шаг или параметры регулятора")
    t = np.arange(steps+1)*dt
    q, c = np.empty((2, steps+1))
    q[0], c[0] = initial
    lag = _steps(tau, dt)
    for i in range(steps):
        lam = flow(t[i]) if callable(flow) else flow
        old = q[max(0, i-lag)]
        q[i+1], c[i+1] = _step(q[i], c[i], q[i]/(1+q[i]), old/(1+old),
                               lam, mu, u0, k, dt)
        if not (0 <= q[i+1] < np.inf and 0 < c[i+1] < np.inf):
            raise ValueError("Траектория вышла из допустимой области")
    return t, q, c


def boundary(test, left, right, tol):
    """Сужаем скобку [нет, да] до заданной ширины."""
    if test(left) or not test(right):
        raise ValueError("Проверьте границы интервала")
    while right-left > tol:
        mid = (left+right)/2
        if test(mid):
            right = mid
        else:
            left = mid
    return right


def euler_limit(lam, mu, u0, k):
    q0, c0 = equilibrium(lam, mu, u0)

    def grows(dt):
        _, q, _ = simulate(lam, mu, u0, k, (q0+0.001, c0), dt, 80)
        return np.linalg.norm(q[61:81]-q0) >= np.linalg.norm(q[21:41]-q0)

    return boundary(grows, 0.019, 0.020, 1e-10)


def flapping_limit(lam, mu, u0, dt, fraction=1e-8):
    q0, c0 = equilibrium(lam, mu, u0)
    A = lam*(1-u0)**2/u0
    offset = 0.001*c0

    def oscillates(k):
        _, _, c = simulate(lam, mu, u0, k, (q0, c0+offset), dt, round(60/(A*dt)))
        d = c-c0
        # Убираем полосу шума. Требуем не менее двух смен знака.
        signs = np.sign(d[np.abs(d) > fraction*offset])
        return np.count_nonzero(np.diff(signs)) >= 2

    return boundary(oscillates, 0.1, 150., 1e-5)


def cost(c, rates, lam, a, b):
    spare = rates*np.asarray(c) - lam
    if np.any(spare <= 0):
        return np.inf
    return a*np.sum(c, axis=0) + b*lam*np.sum(1/spare, axis=0)


def descent(f, grad, initial, step, tol, max_steps=500, backtrack=False):
    """Траектория включает старт. Остановка по евклидовой норме градиента."""
    x = np.array(initial, dtype=float)
    path = [x]
    value = f(x)
    if not np.isfinite(value):
        raise ValueError("Недопустимый старт")
    for n in range(max_steps+1):
        g = grad(x)
        if not np.all(np.isfinite(g)):
            raise ValueError("Не удалось вычислить градиент")
        if np.linalg.norm(g) <= tol:
            return np.array(path)
        eta = step(n)
        for _ in range(30):
            trial = x-eta*g
            new = f(trial)
            if np.isfinite(new) and (not backtrack or new <= value-1e-4*eta*(g@g)):
                break
            eta *= 0.5
        else:
            raise RuntimeError("Не удалось выбрать допустимый шаг")
        x, value = trial, new
        path.append(x)
    raise RuntimeError("Превышено число итераций")


DAY = 86400
PEAK = 43200
WIDTH = 600


def traffic(t, lam):
    return lam*(1 + 0.2*np.sin(2*np.pi*t/DAY) + 0.5*((t >= PEAK) & (t < PEAK+WIDTH)))


@dataclass
class DayResult:
    mean: float
    max_queue: float
    max_resource: float
    mismatch: float


def day(u0, k, lam, mu, a, b, initial, dt=0.001, tau=0.01, block=6):
    """Суточный Эйлер с задержкой. NumPy обрабатывает блоки времени параллельно.

    Перед каждым блоком рассчитываем ещё 2 с для восстановления истории.
    Сверяем границы блоков, включая последние tau секунд загрузки. Участки
    разгона в интеграл не входят. Первому блоку задаём общую историю initial.
    """
    if not (0 < u0 < 1 and k > 0 and dt > 0 and 0 <= tau < 2):
        raise ValueError("Проверьте параметры суточной модели")
    if block < 2 or DAY % block:
        raise ValueError("Блоки должны покрывать сутки целиком")
    m, n, warm = (_steps(s, dt) for s in (tau, block, 2))
    starts = np.arange(0, DAY, block)
    q0, c0 = initial
    q, c = equilibrium(traffic(starts-2, lam), mu, u0)
    q = np.full_like(c, q)
    past = deque([q/(1+q)]*m)
    # Формула сложения синусов исключает миллионы повторных вызовов sin.
    phase = (2*np.pi/DAY)*starts
    sin0, cos0 = 0.2*lam*np.sin(phase), 0.2*lam*np.cos(phase)
    total = np.zeros_like(c)
    qmax = cmax = 0.
    for i in range(-warm, n+1):
        if i == 0:
            q[0], c[0] = q0, c0
            for z in past:
                z[0] = q0/(1+q0)
            left = np.array([q, c, *past])
        if i >= 0:
            total += (a*c + b*q) * (0.5 if i in (0, n) else 1.)
            qmax, cmax = max(qmax, q.max()), max(cmax, c.max())
        if i == n:
            break
        t = i*dt
        angle = (2*np.pi/DAY)*t
        flow = lam + sin0*np.cos(angle) + cos0*np.sin(angle)
        lo, hi = np.searchsorted(starts, (PEAK-t, PEAK+WIDTH-t))
        flow[lo:hi] += 0.5*lam
        load = q/(1+q)
        past.append(load)
        q, c = _step(q, c, load, past.popleft(), flow, mu, u0, k, dt)
        if not (q.min() >= 0 and c.min() > 0 and np.isfinite(q.max()+c.max())):
            raise ValueError("Недопустимая суточная траектория")
    right = np.array([q, c, *past])
    mismatch = np.max(np.abs(right[:, :-1]-left[:, 1:]))
    if mismatch > 1e-9:
        raise ValueError("Не совпадают состояния на границах блоков")
    return DayResult(float(total.sum()*dt/DAY), qmax, cmax, mismatch)


def midpoint_triple(f, bounds, n):
    """Интеграл по прямоугольному блоку. Якобиан входит в f."""
    if len(bounds) != 3 or n <= 0 or not isinstance(n, (int, np.integer)):
        raise ValueError("Нужны три интервала и целое число разбиений n > 0")
    steps = [(right - left) / n for left, right in bounds]
    centers = [left + (np.arange(n) + 0.5) * step
               for (left, _), step in zip(bounds, steps)]
    grid = np.meshgrid(*centers, indexing="ij", sparse=True)
    # Если функция не зависит от угла, учитываем все n ячеек и по этой оси.
    values = np.broadcast_to(f(*grid), (n, n, n))
    return float(np.sum(values, dtype=float) * np.prod(steps))


def f1(x, y):
    """Подынтегральная функция для I1."""
    return x**2 + x*y + y**2


def I1_analytic(a, b):
    """Аналитическое значение I1 = ∫₀ᵃ∫₀ᵇ (x²+xy+y²) dy dx."""
    return a**3*b/3 + a**2*b**2/4 + a*b**3/3


def I2_analytic(a, b):
    """Аналитическое значение I2 = ∬_D (x+y) dx dy, D: x/a+y/b≤1, x,y≥0."""
    return a*b*(a + b)/6


def midpoint_2d(func, ax, bx, ay, by, n):
    """Метод средних прямоугольников на прямоугольнике [ax,bx]×[ay,by]."""
    if n <= 0 or not isinstance(n, (int, np.integer)):
        raise ValueError("n должно быть целым положительным")
    hx = (bx - ax) / n
    hy = (by - ay) / n
    xs = ax + (np.arange(n) + 0.5) * hx
    ys = ay + (np.arange(n) + 0.5) * hy
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return float(hx * hy * np.sum(func(X, Y)))


def trapezoid_2d(func, ax, bx, ay, by, n):
    """Метод трапеций на прямоугольнике [ax,bx]×[ay,by]."""
    if n <= 0 or not isinstance(n, (int, np.integer)):
        raise ValueError("n должно быть целым положительным")
    hx = (bx - ax) / n
    hy = (by - ay) / n
    xs = ax + np.arange(n + 1) * hx
    ys = ay + np.arange(n + 1) * hy
    wx = np.ones(n + 1); wx[0] = wx[-1] = 0.5
    wy = np.ones(n + 1); wy[0] = wy[-1] = 0.5
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    W = np.outer(wx, wy)
    return float(hx * hy * np.sum(W * func(X, Y)))


def g_triangle(xi, eta, a, b):
    """Преобразованная подынтегральная функция для I2 с якобианом ab(1-ξ)."""
    return (a*xi + b*(1 - xi)*eta) * a*b*(1 - xi)
