"""Exact 3D chaotic Lorenz attractor physics engine for Project Ghost Phase 2.

Implements the dissipative Lorenz ODE system:
    dx/dt = sigma * (y - x)
    dy/dt = x * (rho - z) - y
    dz/dt = x * y - beta * z

Because the Lorenz flow contracts phase-space volume (div f = -(sigma + 1 + beta) < 0),
backward integration amplifies numerical errors exponentially and is strictly forbidden.
Only forward RK4 integration (dt > 0, steps >= 0) is permitted.

Uses pure NumPy and the Python standard library only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, overload

import numpy as np

RegimeLabel = Literal["left_wing", "transition", "right_wing"]

# Boundedness constants for the standard chaotic Lorenz attractor (sigma=10, rho=28, beta=8/3).
STANDARD_X_BOUND: float = 35.0
STANDARD_Y_BOUND: float = 45.0
STANDARD_Z_MIN: float = 0.0
STANDARD_Z_MAX: float = 65.0

# Fixed normalization constants derived from the standard Lorenz attractor invariant measure.
STATE_MEAN: np.ndarray = np.array([0.0, 0.0, 25.0], dtype=np.float64)
STATE_MEAN.setflags(write=False)

STATE_SCALE: np.ndarray = np.array([8.0, 9.0, 9.0], dtype=np.float64)
STATE_SCALE.setflags(write=False)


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


def _validate_state_array(state: object, name: str = "state") -> np.ndarray:
    arr = np.asarray(state, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(
            f"{name} must have trailing dimension 3 (shape (..., 3)), got {arr.shape}."
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


@dataclass(frozen=True)
class LorenzParams:
    """Frozen physical and numerical parameters for the 3D Lorenz system.

    Attributes
    ----------
    sigma:
        Prandtl number ``sigma > 0`` (standard chaotic value: ``10.0``).
    rho:
        Rayleigh number ``rho > 0`` (standard chaotic value: ``28.0``).
    beta:
        Geometric factor ``beta > 0`` (standard chaotic value: ``8.0 / 3.0``).
    dt:
        Forward macro time step ``dt > 0`` (default ``0.01``).
    substeps:
        Number of internal RK4 substeps per macro step ``dt`` (must be >= 1).
    """

    sigma: float = 10.0
    rho: float = 28.0
    beta: float = 8.0 / 3.0
    dt: float = 0.01
    substeps: int = 2

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "sigma", _validate_positive_finite_float(self.sigma, "sigma")
        )
        object.__setattr__(
            self, "rho", _validate_positive_finite_float(self.rho, "rho")
        )
        object.__setattr__(
            self, "beta", _validate_positive_finite_float(self.beta, "beta")
        )
        object.__setattr__(
            self, "dt", _validate_positive_finite_float(self.dt, "dt")
        )
        object.__setattr__(
            self, "substeps", _validate_positive_int(self.substeps, "substeps")
        )

    @property
    def divergence(self) -> float:
        """Constant phase-space divergence ``-(sigma + 1 + beta) < 0``."""
        return -(self.sigma + 1.0 + self.beta)


def normalize_state(state: np.ndarray) -> np.ndarray:
    """Apply fixed affine scaling to Lorenz ``[x, y, z]`` state(s) of shape ``(..., 3)``."""
    arr = _validate_state_array(state, "state")
    return (arr - STATE_MEAN) / STATE_SCALE


def denormalize_state(norm_state: np.ndarray) -> np.ndarray:
    """Invert ``normalize_state`` on scaled Lorenz state(s) of shape ``(..., 3)``."""
    arr = _validate_state_array(norm_state, "norm_state")
    return arr * STATE_SCALE + STATE_MEAN


def is_within_standard_bounds(state: np.ndarray) -> bool:
    """Check whether all states in ``state`` lie within standard Lorenz attractor bounds."""
    arr = _validate_state_array(state, "state")
    x = arr[..., 0]
    y = arr[..., 1]
    z = arr[..., 2]
    return bool(
        np.all(np.abs(x) < STANDARD_X_BOUND)
        and np.all(np.abs(y) < STANDARD_Y_BOUND)
        and np.all((z >= STANDARD_Z_MIN) & (z < STANDARD_Z_MAX))
    )


def lorenz_rhs(state: np.ndarray, params: LorenzParams) -> np.ndarray:
    """Evaluate the Lorenz vector field ``[dx/dt, dy/dt, dz/dt]`` at ``state``."""
    if not isinstance(params, LorenzParams):
        raise ValueError("params must be a LorenzParams instance.")
    arr = _validate_state_array(state, "state")

    x = arr[..., 0]
    y = arr[..., 1]
    z = arr[..., 2]

    dx = params.sigma * (y - x)
    dy = x * (params.rho - z) - y
    dz = x * y - params.beta * z
    return np.stack([dx, dy, dz], axis=-1)


def _rk4_single_substep(
    state: np.ndarray,
    h: float,
    params: LorenzParams,
) -> np.ndarray:
    """Perform one classical 4th-order Runge-Kutta substep of size ``h > 0``."""
    k1 = lorenz_rhs(state, params)
    k2 = lorenz_rhs(state + 0.5 * h * k1, params)
    k3 = lorenz_rhs(state + 0.5 * h * k2, params)
    k4 = lorenz_rhs(state + h * k3, params)
    return state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rk4_step(
    state: np.ndarray,
    dt: float,
    params: LorenzParams,
    substeps: int | None = None,
) -> np.ndarray:
    """Advance Lorenz ``state`` strictly forward in time by ``dt > 0`` via RK4.

    Backward or zero time steps (``dt <= 0``) raise ``ValueError`` because the
    dissipative Lorenz system is numerically unstable under time reversal.
    """
    if not isinstance(params, LorenzParams):
        raise ValueError("params must be a LorenzParams instance.")
    dt_val = _validate_positive_finite_float(dt, "dt")
    n_sub = params.substeps if substeps is None else _validate_positive_int(substeps, "substeps")

    cur = np.array(_validate_state_array(state, "state"), dtype=np.float64, copy=True)
    h = dt_val / n_sub
    for _ in range(n_sub):
        cur = _rk4_single_substep(cur, h, params)
        if not bool(np.all(np.isfinite(cur))):
            raise ValueError("Lorenz RK4 integration diverged to non-finite values.")
    return cur


def integrate_forward(
    state0: np.ndarray,
    steps: int,
    dt: float,
    params: LorenzParams,
    substeps: int | None = None,
    include_initial: bool = True,
) -> np.ndarray:
    """Integrate Lorenz trajectory strictly forward for ``steps >= 0`` macro steps of size ``dt > 0``.

    Parameters
    ----------
    state0:
        Initial state(s) of shape ``(3,)`` or ``(*batch, 3)``.
    steps:
        Number of forward macro steps (must be ``>= 0``).
    dt:
        Positive forward macro time step (``dt > 0``).
    params:
        ``LorenzParams`` instance.
    substeps:
        Optional override for RK4 substeps per macro step.
    include_initial:
        If ``True``, prepend ``state0`` so the time axis has length ``steps + 1``.

    Returns
    -------
    np.ndarray
        Trajectory array of shape ``(T, 3)`` for single state or ``(*batch, T, 3)``
        for batched states, where ``T = steps + 1`` if ``include_initial`` else ``steps``.
    """
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)):
        raise ValueError("steps must be a non-negative integer.")
    n_steps = int(steps)
    if n_steps < 0:
        raise ValueError(f"steps must be >= 0 (got {n_steps}).")
    if not isinstance(include_initial, bool):
        raise ValueError("include_initial must be a boolean.")
    if not isinstance(params, LorenzParams):
        raise ValueError("params must be a LorenzParams instance.")
    dt_val = _validate_positive_finite_float(dt, "dt")
    n_sub = params.substeps if substeps is None else _validate_positive_int(substeps, "substeps")

    cur = np.array(_validate_state_array(state0, "state0"), dtype=np.float64, copy=True)
    batch_shape = cur.shape[:-1]
    total_len = n_steps + 1 if include_initial else n_steps
    traj = np.empty((*batch_shape, total_len, 3), dtype=np.float64)

    write_idx = 0
    if include_initial:
        traj[..., 0, :] = cur
        write_idx = 1

    for _ in range(n_steps):
        cur = rk4_step(cur, dt_val, params, substeps=n_sub)
        traj[..., write_idx, :] = cur
        write_idx += 1

    return traj


@overload
def classify_regime(
    x: float,
    transition_threshold: float = 3.0,
) -> RegimeLabel: ...


@overload
def classify_regime(
    x: np.ndarray,
    transition_threshold: float = 3.0,
) -> np.ndarray: ...


def classify_regime(
    x: float | np.ndarray,
    transition_threshold: float = 3.0,
) -> RegimeLabel | np.ndarray:
    """Classify Lorenz state(s) by ``x`` coordinate into butterfly regimes.

    - ``x < -transition_threshold`` -> ``"left_wing"``
    - ``x > +transition_threshold`` -> ``"right_wing"``
    - ``|x| <= transition_threshold`` -> ``"transition"``
    """
    th = _validate_non_negative_finite_float(transition_threshold, "transition_threshold")
    scalar = np.ndim(x) == 0
    x_arr = np.asarray(x, dtype=np.float64)
    if not bool(np.all(np.isfinite(x_arr))):
        raise ValueError("x must contain only finite values.")

    if scalar:
        x_val = float(x_arr)
        if x_val < -th:
            return "left_wing"
        if x_val > th:
            return "right_wing"
        return "transition"

    return np.where(
        x_arr < -th,
        "left_wing",
        np.where(x_arr > th, "right_wing", "transition"),
    )
