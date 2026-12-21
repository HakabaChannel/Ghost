"""Pure-NumPy anti-aliased 2D x-z projection renderer for the Lorenz attractor.

Renders a short trajectory trail and head marker projected strictly onto the x-z
plane (completely hiding the y-axis) using distance-field anti-aliasing into
``float32`` arrays in ``[0.0, 1.0]``. Zero external imaging dependencies and zero
y-coordinate leakage.
"""

from __future__ import annotations

import math

import numpy as np

_TRAIL_HALF_WIDTH_MIN = 0.028
_TRAIL_HALF_WIDTH_MAX = 0.050
_TRAIL_INTENSITY_MIN = 0.25
_TRAIL_INTENSITY_MAX = 0.80
_HEAD_RADIUS = 0.105
_HEAD_INTENSITY = 1.00


def _validate_size(size: int) -> int:
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)):
        raise ValueError("size must be a positive integer.")
    val = int(size)
    if val < 8:
        raise ValueError(f"size must be >= 8 for anti-aliased rendering (got {val}).")
    return val


def _validate_range(bounds: tuple[float, float], name: str) -> tuple[float, float]:
    if not isinstance(bounds, tuple) or len(bounds) != 2:
        raise ValueError(f"{name} must be a (min, max) tuple of two finite numbers.")
    lo_raw, hi_raw = bounds
    if (
        isinstance(lo_raw, bool)
        or isinstance(hi_raw, bool)
        or not isinstance(lo_raw, (int, float, np.integer, np.floating))
        or not isinstance(hi_raw, (int, float, np.integer, np.floating))
    ):
        raise ValueError(f"{name} entries must be finite real numbers.")
    lo, hi = float(lo_raw), float(hi_raw)
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
        raise ValueError(f"{name} must satisfy finite min < max (got {bounds!r}).")
    return lo, hi


def _validate_trail_xz(trail_xz: np.ndarray, name: str = "trail_xz") -> np.ndarray:
    arr = np.asarray(trail_xz, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 1:
        raise ValueError(
            f"{name} must have shape (L, 2) with L >= 1 (x, z only; got {arr.shape})."
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _smooth_coverage(distance: np.ndarray, radius: float, aa_width: float) -> np.ndarray:
    """Compute smooth cubic-smoothstep anti-aliased coverage in [0, 1]."""
    t = np.clip((radius + 0.5 * aa_width - distance) / aa_width, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _coordinate_grid(size: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Construct normalized pixel-center grid ``(uu, vv)`` in [-1, 1]^2 and AA width.

    Horizontal ``u`` increases left-to-right (corresponding to ``+x``);
    vertical ``v`` increases bottom-to-top (corresponding to ``+z``).
    """
    half_pixel = 1.0 / size
    u_coords = np.linspace(-1.0 + half_pixel, 1.0 - half_pixel, size, dtype=np.float64)
    # Row 0 is top of image (+z -> v = +1), row size-1 is bottom (-z -> v = -1).
    v_coords = np.linspace(1.0 - half_pixel, -1.0 + half_pixel, size, dtype=np.float64)
    uu, vv = np.meshgrid(u_coords, v_coords)
    aa_width = 1.5 * (2.0 / size)
    return uu, vv, aa_width


def _project_xz_to_uv(
    trail_xz: np.ndarray,
    x_range: tuple[float, float],
    z_range: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    x_min, x_max = x_range
    z_min, z_max = z_range
    u = 2.0 * (trail_xz[:, 0] - x_min) / (x_max - x_min) - 1.0
    v = 2.0 * (trail_xz[:, 1] - z_min) / (z_max - z_min) - 1.0
    return u, v


def render_lorenz_xz_frame(
    trail_xz: np.ndarray,
    size: int = 32,
    x_range: tuple[float, float] = (-25.0, 25.0),
    z_range: tuple[float, float] = (0.0, 55.0),
) -> np.ndarray:
    """Render a single anti-aliased 2D x-z projection frame of a Lorenz trajectory trail.

    Parameters
    ----------
    trail_xz:
        Array of shape ``(L, 2)`` containing ``[x, z]`` coordinates in chronological
        order (oldest at index ``0``, current head at index ``-1``). The ``y``
        coordinate is intentionally excluded from this interface.
    size:
        Output image width and height in pixels (default ``32``).
    x_range:
        World ``x`` range mapped linearly onto horizontal image coordinates.
    z_range:
        World ``z`` range mapped linearly onto vertical image coordinates.

    Returns
    -------
    np.ndarray
        Grayscale image of shape ``(size, size)``, dtype ``np.float32``, values in ``[0.0, 1.0]``.
    """
    pts = _validate_trail_xz(trail_xz, "trail_xz")
    sz = _validate_size(size)
    xr = _validate_range(x_range, "x_range")
    zr = _validate_range(z_range, "z_range")

    uu, vv, aa_width = _coordinate_grid(sz)
    u_pts, v_pts = _project_xz_to_uv(pts, xr, zr)

    frame = np.zeros((sz, sz), dtype=np.float64)
    n_pts = pts.shape[0]

    # Render trajectory trail segments with brightness and width ramping toward the newest point.
    if n_pts >= 2:
        n_segs = n_pts - 1
        for i in range(n_segs):
            u0, v0 = float(u_pts[i]), float(v_pts[i])
            u1, v1 = float(u_pts[i + 1]), float(v_pts[i + 1])
            du = u1 - u0
            dv = v1 - v0
            seg_len_sq = du * du + dv * dv
            if seg_len_sq > 1e-12:
                proj = np.clip(((uu - u0) * du + (vv - v0) * dv) / seg_len_sq, 0.0, 1.0)
                dist_seg = np.hypot(uu - (u0 + proj * du), vv - (v0 + proj * dv))
            else:
                dist_seg = np.hypot(uu - u1, vv - v1)

            alpha = (i + 1) / n_segs
            intensity = _TRAIL_INTENSITY_MIN + alpha * (
                _TRAIL_INTENSITY_MAX - _TRAIL_INTENSITY_MIN
            )
            half_width = _TRAIL_HALF_WIDTH_MIN + alpha * (
                _TRAIL_HALF_WIDTH_MAX - _TRAIL_HALF_WIDTH_MIN
            )
            seg_layer = _smooth_coverage(dist_seg, half_width, aa_width) * intensity
            frame = np.maximum(frame, seg_layer)

    # Render bright circular head marker at the latest point.
    dist_head = np.hypot(uu - float(u_pts[-1]), vv - float(v_pts[-1]))
    head_layer = _smooth_coverage(dist_head, _HEAD_RADIUS, aa_width) * _HEAD_INTENSITY
    frame = np.maximum(frame, head_layer)

    return np.clip(frame, 0.0, 1.0).astype(np.float32)


def render_two_frame_xz_image(
    trail_prev_xz: np.ndarray,
    trail_curr_xz: np.ndarray,
    size: int = 32,
    x_range: tuple[float, float] = (-25.0, 25.0),
    z_range: tuple[float, float] = (0.0, 55.0),
) -> np.ndarray:
    """Render a 2-channel motion image ``(2, size, size)`` in the x-z plane.

    Channel 0 renders ``trail_prev_xz`` (ending at ``t - dt_obs``) and channel 1
    renders ``trail_curr_xz`` (ending at ``t``).
    """
    prev_pts = _validate_trail_xz(trail_prev_xz, "trail_prev_xz")
    curr_pts = _validate_trail_xz(trail_curr_xz, "trail_curr_xz")
    sz = _validate_size(size)
    xr = _validate_range(x_range, "x_range")
    zr = _validate_range(z_range, "z_range")

    frame_prev = render_lorenz_xz_frame(prev_pts, size=sz, x_range=xr, z_range=zr)
    frame_curr = render_lorenz_xz_frame(curr_pts, size=sz, x_range=xr, z_range=zr)
    return np.stack([frame_prev, frame_curr], axis=0).astype(np.float32, copy=False)
