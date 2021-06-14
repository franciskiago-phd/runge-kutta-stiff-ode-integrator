# Runge Kutta Stiff ODE Integrator

Adaptive explicit Dormand-Prince RK45 and L-stable 2-stage SDIRK23 implicit integrators implemented with NumPy for stiff chemical reaction and nonlinear oscillator ODEs.

## Files

- `rk_solvers.py`: `rk45_adaptive` and `sdirk23` with finite-difference Jacobians and embedded error estimation.
- `test_stiff_odes.py`: Harmonic oscillator accuracy, Robertson mass conservation, and stiff Van der Pol step efficiency checks.

## Run Tests

```bash
pytest -q
```
