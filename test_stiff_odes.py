import numpy as np
from rk_solvers import rk45_adaptive, sdirk23


def vanderpol_stiff(t, y, mu=50.0):
    return np.array([y[1], mu * (1.0 - y[0] ** 2) * y[1] - y[0]])


def robertson(t, y):
    y1, y2, y3 = y
    return np.array([
        -0.04 * y1 + 1e4 * y2 * y3,
        0.04 * y1 - 1e4 * y2 * y3 - 3e7 * y2 * y2,
        3e7 * y2 * y2,
    ])


def test_rk45_accuracy_on_harmonic_oscillator():
    f = lambda t, y: np.array([y[1], -y[0]])
    ts, ys = rk45_adaptive(f, (0.0, 2.0 * np.pi), [1.0, 0.0], rtol=1e-7, atol=1e-10)
    assert abs(ys[-1, 0] - 1.0) < 1e-5
    assert abs(ys[-1, 1]) < 1e-5


def test_sdirk23_conserves_mass_on_robertson():
    ts, ys = sdirk23(robertson, (0.0, 40.0), [1.0, 0.0, 0.0], rtol=1e-4, atol=1e-8)
    totals = np.sum(ys, axis=1)
    assert np.max(np.abs(totals - 1.0)) < 1e-6
    assert ys[-1, 2] > 0.25


def test_sdirk23_beats_rk45_step_count_on_stiff_vdp():
    f = lambda t, y: vanderpol_stiff(t, y, mu=60.0)
    ts_exp, _ = rk45_adaptive(f, (0.0, 80.0), [2.0, 0.0], rtol=1e-4, atol=1e-7)
    ts_imp, ys_imp = sdirk23(f, (0.0, 80.0), [2.0, 0.0], rtol=1e-4, atol=1e-7)
    assert len(ts_imp) < len(ts_exp)
    assert np.all(np.isfinite(ys_imp))
