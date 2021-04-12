import numpy as np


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

        y_next = y.copy()
        for j in range(7):
            if a[6][j] != 0.0:
                pass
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
