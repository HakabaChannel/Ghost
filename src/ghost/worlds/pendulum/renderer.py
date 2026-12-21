"""Pure-NumPy anti-aliased 2D renderer for the nonlinear simple pendulum.

Renders the pivot, rod, and bob disk from signed/unsigned distance fields into
``float32`` arrays in ``[0.0, 1.0]`` with zero external imaging dependencies
(no PIL, OpenCV, or matplotlib) and zero numeric leakage.
"""

from __future__ import annotations

import math

import numpy as np

# Normalized geometry in [-1, 1] x [-1, 1] with pivot at (0, 0) and theta=0 pointing down (+y).
_ROD_LENGTH = 0.68
_ROD_HALF_WIDTH = 0.045
_BOB_RADIUS = 0.16
_PIVOT_RADIUS = 0.07

_ROD_INTENSITY = 0.65
_PIVOT_INTENSITY = 0.50
_BOB_INTENSITY = 1.00


def _validate_size(size: int) -> int:
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)):
        raise ValueError("size must be a positive integer.")
    val = int(size)
    if val < 8:
        raise ValueError(f"size must be >= 8 for anti-aliased rendering (got {val}).")
    return val


def _validate_angle(theta: float, name: str = "theta") -> float:
    if isinstance(theta, bool) or not isinstance(theta, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number.")
    val = float(theta)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite (got {theta!r}).")
    return val


def _smooth_coverage(distance: np.ndarray, radius: float, aa_width: float) -> np.ndarray:
    """Compute smooth anti-aliased coverage in [0, 1] from a distance field."""
    # Linear ramp over [radius - 0.5*aa_width, radius + 0.5*aa_width] followed by cubic smoothstep.
    t = np.clip((radius + 0.5 * aa_width - distance) / aa_width, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _coordinate_grid(size: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Construct normalized pixel-center grid ``(xx, yy)`` in [-1, 1]^2 and AA width."""
    half_pixel = 1.0 / size
    coords = np.linspace(-1.0 + half_pixel, 1.0 - half_pixel, size, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords)
    aa_width = 1.5 * (2.0 / size)
    return xx, yy, aa_width


def render_pendulum_frame(theta: float, size: int = 32) -> np.ndarray:
    """Render a single anti-aliased 2D pendulum frame at angle ``theta``.

    Parameters
    ----------
    theta:
        Pendulum angle in radians (``theta = 0`` points straight down along ``+y``;
        ``theta = +pi/2`` points right along ``+x``; ``theta = +-pi`` points straight up).
    size:
        Output image width and height in pixels (default ``32``).

    Returns
    -------
    np.ndarray
        Grayscale image of shape ``(size, size)``, dtype ``np.float32``, values in ``[0.0, 1.0]``.
    """
    th = _validate_angle(theta, "theta")
    sz = _validate_size(size)
    xx, yy, aa_width = _coordinate_grid(sz)

    bob_x = _ROD_LENGTH * math.sin(th)
    bob_y = _ROD_LENGTH * math.cos(th)

    # Distance to line segment from pivot (0, 0) to bob center (bob_x, bob_y).
    proj = np.clip((xx * bob_x + yy * bob_y) / (_ROD_LENGTH * _ROD_LENGTH), 0.0, 1.0)
    dist_rod = np.hypot(xx - proj * bob_x, yy - proj * bob_y)

    # Distance to bob disk and pivot disk.
    dist_bob = np.hypot(xx - bob_x, yy - bob_y)
    dist_pivot = np.hypot(xx, yy)

    rod_layer = _smooth_coverage(dist_rod, _ROD_HALF_WIDTH, aa_width) * _ROD_INTENSITY
    pivot_layer = _smooth_coverage(dist_pivot, _PIVOT_RADIUS, aa_width) * _PIVOT_INTENSITY
    bob_layer = _smooth_coverage(dist_bob, _BOB_RADIUS, aa_width) * _BOB_INTENSITY

    frame = np.maximum(np.maximum(rod_layer, pivot_layer), bob_layer)
    return np.clip(frame, 0.0, 1.0).astype(np.float32)


def render_two_frame_image(
    theta_prev: float,
    theta_curr: float,
    size: int = 32,
) -> np.ndarray:
    """Render a 2-channel motion image ``(2, size, size)`` at ``t - dt`` and ``t``.

    Channel 0 contains ``theta_prev`` (at ``t - dt``) and channel 1 contains
    ``theta_curr`` (at ``t``), enabling velocity inference without numeric leakage.
    """
    th_prev = _validate_angle(theta_prev, "theta_prev")
    th_curr = _validate_angle(theta_curr, "theta_curr")
    sz = _validate_size(size)

    frame_prev = render_pendulum_frame(th_prev, size=sz)
    frame_curr = render_pendulum_frame(th_curr, size=sz)
    return np.stack([frame_prev, frame_curr], axis=0).astype(np.float32, copy=False)
