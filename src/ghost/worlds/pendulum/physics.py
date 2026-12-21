"""Exact nonlinear simple-pendulum physics engine on S^1 x R for Project Ghost.

Implements the full nonlinear pendulum ODE without small-angle approximation:
    d(theta)/dt = omega
    d(omega)/dt = -(g / L) * sin(theta)

Uses pure NumPy and the Python standard library only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, overload

import numpy as np

RegimeLabel = Literal["libration", "separatrix", "rotation"]

_TWO_PI = 2.0 * math.pi


def _validate_positive_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a positive finite real number.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and > 0 (got {value!r}).")
    return fval


def _validate_non_negative_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a non-negative finite real number.")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and >= 0 (got {value!r}).")
    return fval


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer.")
    ival = int(value)
    if ival <= 0:
        raise ValueError(f"{name} must be > 0 (got {ival}).")
    return ival


@dataclass(frozen=True)
class PendulumParams:
    """Frozen physical and numerical parameters for the nonlinear simple pendulum.

    Attributes
    ----------
    gravity:
        Gravitational acceleration ``g > 0`` [m/s^2].
    length:
        Pendulum rod length ``L > 0`` [m].
    dt:
        Macro time step ``dt > 0`` [s].
    substeps:
        Number of internal RK4 substeps per macro step ``dt`` (must be >= 1).
    separatrix_tol:
        Relative energy band around the separatrix energy ``E_sep = 2 * g * L``
        used by ``classify_regime`` when ``separatrix_tol`` is not explicitly passed.
    """

    gravity: float = 9.81
    length: float = 1.0
    dt: float = 0.05
    substeps: int = 4
    separatrix_tol: float = 0.05

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "gravity", _validate_positive_finite_float(self.gravity, "gravity")
        )
        object.__setattr__(
            self, "length", _validate_positive_finite_float(self.length, "length")
        )
        object.__setattr__(
            self, "dt", _validate_positive_finite_float(self.dt, "dt")
        )
        object.__setattr__(
            self, "substeps", _validate_positive_int(self.substeps, "substeps")
        )
        tol = _validate_non_negative_finite_float(self.separatrix_tol, "separatrix_tol")
        if tol >= 1.0:
            raise ValueError(f"separatrix_tol must be in [0, 1) (got {tol}).")
        object.__setattr__(self, "separatrix_tol", tol)

    @property
    def separatrix_energy(self) -> float:
        """Exact separatrix energy ``E_sep = 2 * g * L``."""
        return 2.0 * self.gravity * self.length

    @property
    def natural_frequency(self) -> float:
        """Small-oscillation angular frequency ``sqrt(g / L)`` [rad/s]."""
        return math.sqrt(self.gravity / self.length)


def _is_scalar(value: object) -> bool:
    return np.ndim(value) == 0


@overload
def wrap_angle(theta: float) -> float: ...


@overload
def wrap_angle(theta: np.ndarray) -> np.ndarray: ...


def wrap_angle(theta: float | np.ndarray) -> float | np.ndarray:
    """Normalize angle(s) strictly into the canonical interval ``[-pi, pi)``."""
    scalar = _is_scalar(theta)
    arr = np.asarray(theta, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("theta must contain only finite values.")
    wrapped = np.remainder(arr + math.pi, _TWO_PI) - math.pi
    # Guard against floating-point edge case where remainder rounds up to +pi.
    wrapped = np.where(wrapped >= math.pi, wrapped - _TWO_PI, wrapped)
    if scalar:
        return float(wrapped)
    return wrapped


@overload
def mechanical_energy(
    theta: float, omega: float, params: PendulumParams
) -> float: ...


@overload
def mechanical_energy(
    theta: np.ndarray, omega: np.ndarray, params: PendulumParams
) -> np.ndarray: ...


def mechanical_energy(
    theta: float | np.ndarray,
    omega: float | np.ndarray,
    params: PendulumParams,
) -> float | np.ndarray:
    """Compute exact mechanical energy ``E = 0.5 * L^2 * omega^2 + g * L * (1 - cos(theta))``."""
    if not isinstance(params, PendulumParams):
        raise ValueError("params must be a PendulumParams instance.")
    scalar = _is_scalar(theta) and _is_scalar(omega)
    th = np.asarray(theta, dtype=np.float64)
    om = np.asarray(omega, dtype=np.float64)
    if not bool(np.all(np.isfinite(th))) or not bool(np.all(np.isfinite(om))):
        raise ValueError("theta and omega must contain only finite values.")
    kinetic = 0.5 * (params.length ** 2) * (om ** 2)
    potential = params.gravity * params.length * (1.0 - np.cos(th))
    energy = kinetic + potential
    if scalar:
        return float(energy)
    return energy


@overload
def classify_regime(
    theta: float,
    omega: float,
    params: PendulumParams,
    separatrix_tol: float | None = None,
) -> RegimeLabel: ...


@overload
def classify_regime(
    theta: np.ndarray,
    omega: np.ndarray,
    params: PendulumParams,
    separatrix_tol: float | None = None,
) -> np.ndarray: ...


def classify_regime(
    theta: float | np.ndarray,
    omega: float | np.ndarray,
    params: PendulumParams,
    separatrix_tol: float | None = None,
) -> RegimeLabel | np.ndarray:
    """Classify pendulum state(s) into ``'libration'``, ``'separatrix'``, or ``'rotation'``.

    ``separatrix_tol`` is a relative tolerance around ``E_sep = 2 * g * L``:
    - ``|E - E_sep| <= separatrix_tol * E_sep`` -> ``'separatrix'``
    - ``E < E_sep * (1 - separatrix_tol)`` -> ``'libration'``
    - ``E > E_sep * (1 + separatrix_tol)`` -> ``'rotation'``
    """
    if not isinstance(params, PendulumParams):
        raise ValueError("params must be a PendulumParams instance.")
    tol = (
        params.separatrix_tol
        if separatrix_tol is None
        else _validate_non_negative_finite_float(separatrix_tol, "separatrix_tol")
    )
    if tol >= 1.0:
        raise ValueError(f"separatrix_tol must be in [0, 1) (got {tol}).")

    scalar = _is_scalar(theta) and _is_scalar(omega)
    energy = mechanical_energy(theta, omega, params)
    e_sep = params.separatrix_energy
    band = tol * e_sep

    if scalar:
        e_val = float(energy)
        if abs(e_val - e_sep) <= band:
            return "separatrix"
        if e_val < e_sep:
            return "libration"
        return "rotation"

    e_arr = np.asarray(energy, dtype=np.float64)
    labels = np.where(
        np.abs(e_arr - e_sep) <= band,
        "separatrix",
        np.where(e_arr < e_sep, "libration", "rotation"),
    )
    return labels


def _rk4_single_substep(
    theta: np.ndarray,
    omega: np.ndarray,
    h: float,
    g_over_l: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform one classical 4th-order Runge-Kutta substep of size ``h``."""
    k1_th = omega
    k1_om = -g_over_l * np.sin(theta)

    th2 = theta + 0.5 * h * k1_th
    om2 = omega + 0.5 * h * k1_om
    k2_th = om2
    k2_om = -g_over_l * np.sin(th2)

    th3 = theta + 0.5 * h * k2_th
    om3 = omega + 0.5 * h * k2_om
    k3_th = om3
    k3_om = -g_over_l * np.sin(th3)

    th4 = theta + h * k3_th
    om4 = omega + h * k3_om
    k4_th = om4
    k4_om = -g_over_l * np.sin(th4)

    next_theta = theta + (h / 6.0) * (k1_th + 2.0 * k2_th + 2.0 * k3_th + k4_th)
    next_omega = omega + (h / 6.0) * (k1_om + 2.0 * k2_om + 2.0 * k3_om + k4_om)
    return next_theta, next_omega


@overload
def rk4_step(
    theta: float,
    omega: float,
    dt: float,
    params: PendulumParams,
    substeps: int | None = None,
) -> tuple[float, float]: ...


@overload
def rk4_step(
    theta: np.ndarray,
    omega: np.ndarray,
    dt: float,
    params: PendulumParams,
    substeps: int | None = None,
) -> tuple[np.ndarray, np.ndarray]: ...


def rk4_step(
    theta: float | np.ndarray,
    omega: float | np.ndarray,
    dt: float,
    params: PendulumParams,
    substeps: int | None = None,
) -> tuple[float, float] | tuple[np.ndarray, np.ndarray]:
    """Advance ``(theta, omega)`` by ``dt`` (forward ``dt > 0`` or backward ``dt < 0``) via RK4."""
    if not isinstance(params, PendulumParams):
        raise ValueError("params must be a PendulumParams instance.")
    if isinstance(dt, bool) or not isinstance(dt, (int, float, np.integer, np.floating)):
        raise ValueError("dt must be a finite real number.")
    dt_val = float(dt)
    if not math.isfinite(dt_val):
        raise ValueError(f"dt must be finite (got {dt!r}).")

    n_sub = params.substeps if substeps is None else _validate_positive_int(substeps, "substeps")

    scalar = _is_scalar(theta) and _is_scalar(omega)
    th = np.asarray(theta, dtype=np.float64)
    om = np.asarray(omega, dtype=np.float64)
    if th.shape != om.shape:
        th, om = np.broadcast_arrays(th, om)
    if not bool(np.all(np.isfinite(th))) or not bool(np.all(np.isfinite(om))):
        raise ValueError("theta and omega must contain only finite values.")

    if dt_val == 0.0:
        wrapped_th = wrap_angle(th)
        if scalar:
            return float(wrapped_th), float(om)
        return np.asarray(wrapped_th, dtype=np.float64), np.array(om, dtype=np.float64, copy=True)

    h = dt_val / n_sub
    g_over_l = params.gravity / params.length
    cur_th = np.array(th, dtype=np.float64, copy=True)
    cur_om = np.array(om, dtype=np.float64, copy=True)
    for _ in range(n_sub):
        cur_th, cur_om = _rk4_single_substep(cur_th, cur_om, h, g_over_l)

    cur_th = np.asarray(wrap_angle(cur_th), dtype=np.float64)
    if scalar:
        return float(cur_th), float(cur_om)
    return cur_th, cur_om


def integrate_trajectory(
    theta0: float | np.ndarray,
    omega0: float | np.ndarray,
    steps: int,
    dt: float,
    params: PendulumParams,
    substeps: int | None = None,
    include_initial: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate a nonlinear pendulum trajectory for ``steps`` macro steps of size ``dt``.

    Supports both forward (``dt > 0``) and backward (``dt < 0``) integration as well
    as scalar or 1D batched initial conditions.

    Returns
    -------
    thetas, omegas : tuple[np.ndarray, np.ndarray]
        If scalar inputs: shape ``(T,)`` where ``T = steps + 1`` if
        ``include_initial`` else ``steps``.
        If array inputs of shape ``S``: shape ``(*S, T)``.
    """
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)):
        raise ValueError("steps must be a non-negative integer.")
    n_steps = int(steps)
    if n_steps < 0:
        raise ValueError(f"steps must be >= 0 (got {n_steps}).")
    if not isinstance(include_initial, bool):
        raise ValueError("include_initial must be a boolean.")
    if not isinstance(params, PendulumParams):
        raise ValueError("params must be a PendulumParams instance.")
    if isinstance(dt, bool) or not isinstance(dt, (int, float, np.integer, np.floating)):
        raise ValueError("dt must be a finite real number.")
    dt_val = float(dt)
    if not math.isfinite(dt_val):
        raise ValueError(f"dt must be finite (got {dt!r}).")

    n_sub = params.substeps if substeps is None else _validate_positive_int(substeps, "substeps")

    scalar = _is_scalar(theta0) and _is_scalar(omega0)
    th0 = np.asarray(theta0, dtype=np.float64)
    om0 = np.asarray(omega0, dtype=np.float64)
    if th0.shape != om0.shape:
        th0, om0 = np.broadcast_arrays(th0, om0)
    if not bool(np.all(np.isfinite(th0))) or not bool(np.all(np.isfinite(om0))):
        raise ValueError("theta0 and omega0 must contain only finite values.")

    total_len = n_steps + 1 if include_initial else n_steps
    out_shape = (total_len,) if scalar else (*th0.shape, total_len)
    thetas = np.empty(out_shape, dtype=np.float64)
    omegas = np.empty(out_shape, dtype=np.float64)

    cur_th = np.asarray(wrap_angle(th0), dtype=np.float64)
    cur_om = np.array(om0, dtype=np.float64, copy=True)

    write_idx = 0
    if include_initial:
        thetas[..., 0] = cur_th
        omegas[..., 0] = cur_om
        write_idx = 1

    for _ in range(n_steps):
        cur_th, cur_om = rk4_step(cur_th, cur_om, dt_val, params, substeps=n_sub)
        thetas[..., write_idx] = cur_th
        omegas[..., write_idx] = cur_om
        write_idx += 1

    return thetas, omegas
