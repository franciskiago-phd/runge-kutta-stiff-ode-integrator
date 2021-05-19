import numpy as np


def _fd_jacobian(f, t, y, eps=1e-7):
    n = y.size
    J = np.zeros((n, n), dtype=float)
    f0 = f(t, y)
    for j in range(n):
        step = eps * max(1.0, abs(y[j]))
        yp = y.copy()
        yp[j] += step
        J[:, j] = (f(t, yp) - f0) / step
    return J


def rk45_adaptive(f, t_span, y0, rtol=1e-6, atol=1e-9, max_steps=50000):
    t0, tf = float(t_span[0]), float(t_span[1])
    y = np.array(y0, dtype=float)
    t = t0
    h = min((tf - t0) * 0.01, 0.05)

    c = np.array([0.0, 1/5, 3/10, 4/5, 8/9, 1.0, 1.0])
    a = [
        [],
        [1/5],
        [3/40, 9/40],
        [44/45, -56/15, 32/9],
        [19372/6561, -25360/2187, 64448/6561, -212/729],
        [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656],
        [35/384, 0.0, 500/1113, 125/192, -2187/6784, 11/84],
    ]
    b_err = np.array([71/57600, 0.0, -71/16695, 71/1920, -17253/339200, 22/525, -1/40])

    ts = [t]
    ys = [y.copy()]
    k1 = f(t, y)

    for _ in range(max_steps):
        if t >= tf - 1e-14:
            break
        if t + h > tf:
            h = tf - t
        ks = [k1]
        for s in range(1, 7):
            yi = y.copy()
            for j in range(s):
                if a[s][j] != 0.0:
                    yi = yi + h * a[s][j] * ks[j]
            ks.append(f(t + c[s] * h, yi))

        y_next = y + h * (a[6][0]*ks[0] + a[6][2]*ks[2] + a[6][3]*ks[3] + a[6][4]*ks[4] + a[6][5]*ks[5])
        err_vec = sum(h * b_err[j] * ks[j] for j in range(7))
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y_next))
        err = float(np.sqrt(np.mean((err_vec / scale) ** 2)))

        if err <= 1.0:
            t += h
            y = y_next
            k1 = ks[6]
            ts.append(t)
            ys.append(y.copy())

        factor = 0.9 * (err ** -0.2) if err > 1e-16 else 4.0
        h = h * min(4.0, max(0.2, factor))

    return np.array(ts), np.array(ys)


def sdirk23(f, t_span, y0, rtol=1e-5, atol=1e-8, max_steps=20000):
    gamma = 1.0 - 1.0 / np.sqrt(2.0)
    t0, tf = float(t_span[0]), float(t_span[1])
    y = np.array(y0, dtype=float)
    n = y.size
    I = np.eye(n)
    t = t0
    h = min((tf - t0) * 1e-4, 1e-3)

    ts = [t]
    ys = [y.copy()]

    def newton_stage(t_stage, base_y, y_guess, h_step):
        z = y_guess.copy()
        for it in range(10):
            fz = f(t_stage, z)
            if not np.all(np.isfinite(fz)):
                return None, False
            res = z - base_y - h_step * gamma * fz
            if np.linalg.norm(res) < 1e-10 * (1.0 + np.linalg.norm(z)):
                return z, True
            if it % 2 == 0:
                J = _fd_jacobian(f, t_stage, z)
                if not np.all(np.isfinite(J)):
                    return None, False
                M = I - h_step * gamma * J
            try:
                dz = np.linalg.solve(M, -res)
            except np.linalg.LinAlgError:
                return None, False
            z = z + dz
            if not np.all(np.isfinite(z)) or np.linalg.norm(z) > 1e12:
                return None, False
            if np.linalg.norm(dz) < 1e-10 * (1.0 + np.linalg.norm(z)):
                return z, True
        return None, False

    for _ in range(max_steps):
        if t >= tf - 1e-14:
            break
        if t + h > tf:
            h = tf - t

        z1, ok1 = newton_stage(t + gamma * h, y, y, h)
        if not ok1:
            h *= 0.5
            continue
        k1 = (z1 - y) / (h * gamma)
        base2 = y + h * (1.0 - gamma) * k1
        z2, ok2 = newton_stage(t + h, base2, z1, h)
        if not ok2:
            h *= 0.5
            continue
        k2 = (z2 - base2) / (h * gamma)

        # Embedded 1st-order estimate for adaptive step control
        y_low = y + h * (0.5 * k1 + 0.5 * k2)
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(z2))
        err = float(np.sqrt(np.mean(((z2 - y_low) / scale) ** 2)))

        if err <= 1.0 or h <= 1e-11:
            t += h
            y = z2
            ts.append(t)
            ys.append(y.copy())
            factor = 0.9 * (err ** -0.5) if err > 1e-16 else 2.5
            h = h * min(2.5, max(0.5, factor))
        else:
            factor = 0.85 * (err ** -0.5)
            h = h * max(0.2, min(0.8, factor))

    return np.array(ts), np.array(ys)
