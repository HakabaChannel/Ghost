"""Nonlinear simple-pendulum World (S^1 x R) for Project Ghost Phase 1."""

from __future__ import annotations

import math

import numpy as np

from ghost.core.knn import build_local_chart
from ghost.core.types import AnchorSet, EmbeddingBundle, LocalChart, ObservationView
from ghost.worlds.base import BaseWorld
from ghost.worlds.pendulum.physics import (
    PendulumParams,
    classify_regime,
    integrate_trajectory,
    mechanical_energy,
    rk4_step,
    wrap_angle,
)
from ghost.worlds.pendulum.renderer import render_two_frame_image


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    copied = np.array(arr, copy=True)
    copied.setflags(write=False)
    return copied


def _validate_positive_int(value: object, name: str, *, min_value: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {min_value}.")
    ival = int(value)
    if ival < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {ival}).")
    return ival


def _validate_seed(seed: object) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer.")
    return int(seed)


class PendulumWorld(BaseWorld):
    """Phase 1 World: exact nonlinear simple pendulum on cylindrical phase space ``S^1 x R``.

    Stratifies anchors across all three topological regimes:
    - ``"libration"`` (closed rings, ``E < 2 g L``)
    - ``"separatrix"`` (unstable saddle/homoclinic boundary, ``E ≈ 2 g L``)
    - ``"rotation"`` (open cylindrical bands, ``E > 2 g L``)

    Provides three heterogeneous, non-leaking observation views per anchor:
    - ``"numeric"``: ``(N, 3)`` of ``[sin(theta), cos(theta), omega]``
    - ``"image"``: ``(N, 2, size, size)`` 2-frame grayscale rendering at ``t - dt`` and ``t``
    - ``"sequence"``: ``(N, H, 2)`` position-only history ``[sin(theta), cos(theta)]``
      over the past ``H`` steps (``omega`` strictly excluded).
    """

    def __init__(
        self,
        params: PendulumParams | None = None,
        *,
        image_size: int = 32,
        sequence_length: int = 8,
        omega_scale: float = 1.5,
        world_id: str = "pendulum_nonlinear_v1",
    ) -> None:
        if params is None:
            params = PendulumParams()
        if not isinstance(params, PendulumParams):
            raise ValueError("params must be a PendulumParams instance.")
        if not isinstance(world_id, str) or not world_id.strip():
            raise ValueError("world_id must be a non-empty string.")

        self._params = params
        self._image_size = _validate_positive_int(image_size, "image_size", min_value=8)
        self._sequence_length = _validate_positive_int(
            sequence_length, "sequence_length", min_value=2
        )
        if isinstance(omega_scale, bool) or not isinstance(
            omega_scale, (int, float, np.integer, np.floating)
        ):
            raise ValueError("omega_scale must be a positive finite real number.")
        scale_val = float(omega_scale)
        if not math.isfinite(scale_val) or scale_val <= 0.0:
            raise ValueError(f"omega_scale must be finite and > 0 (got {omega_scale!r}).")
        self._omega_scale = scale_val
        self._world_id = world_id

    @property
    def world_id(self) -> str:
        return self._world_id

    @property
    def params(self) -> PendulumParams:
        return self._params

    @property
    def image_size(self) -> int:
        return self._image_size

    @property
    def sequence_length(self) -> int:
        return self._sequence_length

    @property
    def omega_scale(self) -> float:
        return self._omega_scale

    def _sample_libration(self, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        if count == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        p = self._params
        e_sep = p.separatrix_energy
        e_min = 0.05 * e_sep
        e_max = (1.0 - p.separatrix_tol - 0.05) * e_sep
        if e_max <= e_min:
            e_max = (1.0 - p.separatrix_tol) * 0.99 * e_sep
            e_min = 0.02 * e_sep

        energies = rng.uniform(e_min, e_max, size=count)
        cos_max = np.clip(1.0 - energies / (p.gravity * p.length), -1.0, 1.0)
        theta_max = np.arccos(cos_max)
        phase = rng.uniform(-math.pi, math.pi, size=count)
        theta = theta_max * np.sin(phase)

        kinetic = np.maximum(energies - p.gravity * p.length * (1.0 - np.cos(theta)), 0.0)
        omega_mag = np.sqrt(2.0 * kinetic) / p.length
        signs = rng.choice(np.array([-1.0, 1.0]), size=count)
        omega = signs * omega_mag
        return np.asarray(wrap_angle(theta), dtype=np.float64), omega

    def _sample_separatrix(self, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        if count == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        p = self._params
        e_sep = p.separatrix_energy
        half_band = 0.8 * p.separatrix_tol * e_sep
        energies = rng.uniform(e_sep - half_band, e_sep + half_band, size=count)

        # For sub-separatrix energies, restrict theta to reachable interval [-theta_max, theta_max].
        cos_bound = np.clip(1.0 - energies / (p.gravity * p.length), -1.0, 1.0)
        theta_max = np.where(energies >= e_sep, math.pi, np.arccos(cos_bound))
        theta = rng.uniform(-theta_max, theta_max)

        kinetic = np.maximum(energies - p.gravity * p.length * (1.0 - np.cos(theta)), 0.0)
        omega_mag = np.sqrt(2.0 * kinetic) / p.length
        signs = rng.choice(np.array([-1.0, 1.0]), size=count)
        omega = signs * omega_mag
        return np.asarray(wrap_angle(theta), dtype=np.float64), omega

    def _sample_rotation(self, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        if count == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        p = self._params
        e_sep = p.separatrix_energy
        e_min = (1.0 + p.separatrix_tol + 0.05) * e_sep
        e_max = 2.2 * e_sep
        energies = rng.uniform(e_min, e_max, size=count)

        theta = rng.uniform(-math.pi, math.pi, size=count)
        kinetic = np.maximum(energies - p.gravity * p.length * (1.0 - np.cos(theta)), 0.0)
        omega_mag = np.sqrt(2.0 * kinetic) / p.length
        signs = rng.choice(np.array([-1.0, 1.0]), size=count)
        omega = signs * omega_mag
        return np.asarray(wrap_angle(theta), dtype=np.float64), omega

    def sample_anchors(self, n: int, seed: int) -> AnchorSet:
        """Deterministically sample ``n`` stratified anchors across all three regimes."""
        n_anchors = _validate_positive_int(n, "n", min_value=1)
        seed_val = _validate_seed(seed)
        rng = np.random.default_rng(seed_val)

        # Stratify as evenly as possible across libration, separatrix, and rotation.
        base_count = n_anchors // 3
        rem = n_anchors % 3
        n_lib = base_count + (1 if rem > 0 else 0)
        n_sep = base_count + (1 if rem > 1 else 0)
        n_rot = base_count

        th_lib, om_lib = self._sample_libration(n_lib, rng)
        th_sep, om_sep = self._sample_separatrix(n_sep, rng)
        th_rot, om_rot = self._sample_rotation(n_rot, rng)

        theta = np.concatenate([th_lib, th_sep, th_rot])
        omega = np.concatenate([om_lib, om_sep, om_rot])

        perm = rng.permutation(n_anchors)
        theta = np.asarray(wrap_angle(theta[perm]), dtype=np.float64)
        omega = np.asarray(omega[perm], dtype=np.float64)

        energy = np.asarray(mechanical_energy(theta, omega, self._params), dtype=np.float64)
        regime = np.asarray(classify_regime(theta, omega, self._params))
        anchor_ids = np.arange(n_anchors, dtype=np.int64)

        return AnchorSet(
            world_id=self._world_id,
            anchor_ids=anchor_ids,
            metadata={
                "theta": _freeze_array(theta),
                "omega": _freeze_array(omega),
                "energy": _freeze_array(energy),
                "regime": _freeze_array(regime),
                "params": self._params,
                "seed": seed_val,
            },
        )

    def sample_uniform_anchors(
        self,
        n: int,
        seed: int,
        omega_max: float | None = None,
    ) -> AnchorSet:
        """Deterministically sample ``n`` anchors uniformly over ``[-pi, pi) x [-omega_max, omega_max]``."""
        n_anchors = _validate_positive_int(n, "n", min_value=1)
        seed_val = _validate_seed(seed)

        if omega_max is None:
            # Match the maximum |omega| support reached by sample_anchors (E_max = 2.2 * E_sep at theta = 0).
            e_max = 2.2 * self._params.separatrix_energy
            omega_max_val = math.sqrt(2.0 * e_max) / self._params.length
        else:
            if isinstance(omega_max, bool) or not isinstance(
                omega_max, (int, float, np.integer, np.floating)
            ):
                raise ValueError("omega_max must be a positive finite real number.")
            omega_max_val = float(omega_max)
            if not math.isfinite(omega_max_val) or omega_max_val <= 0.0:
                raise ValueError(
                    f"omega_max must be finite and > 0 (got {omega_max!r})."
                )

        rng = np.random.default_rng(seed_val)
        theta_raw = rng.uniform(-math.pi, math.pi, size=n_anchors)
        theta = np.asarray(wrap_angle(theta_raw), dtype=np.float64)
        omega = np.asarray(
            rng.uniform(-omega_max_val, omega_max_val, size=n_anchors),
            dtype=np.float64,
        )

        energy = np.asarray(
            mechanical_energy(theta, omega, self._params), dtype=np.float64
        )
        regime = np.asarray(classify_regime(theta, omega, self._params))
        anchor_ids = np.arange(n_anchors, dtype=np.int64)

        return AnchorSet(
            world_id=self._world_id,
            anchor_ids=anchor_ids,
            metadata={
                "theta": _freeze_array(theta),
                "omega": _freeze_array(omega),
                "energy": _freeze_array(energy),
                "regime": _freeze_array(regime),
                "params": self._params,
                "seed": seed_val,
                "sampling_mode": "uniform",
                "omega_max": omega_max_val,
            },
        )

    def _extract_state(self, anchors: AnchorSet) -> tuple[np.ndarray, np.ndarray]:
        if not isinstance(anchors, AnchorSet):
            raise ValueError("anchors must be an AnchorSet instance.")
        if anchors.world_id != self._world_id:
            raise ValueError(
                f"AnchorSet world_id mismatch: expected {self._world_id!r}, got {anchors.world_id!r}."
            )
        if "theta" not in anchors.metadata or "omega" not in anchors.metadata:
            raise ValueError("anchors.metadata must contain 'theta' and 'omega' arrays.")

        theta = np.asarray(anchors.metadata["theta"], dtype=np.float64)
        omega = np.asarray(anchors.metadata["omega"], dtype=np.float64)
        if theta.shape != (anchors.n_anchors,) or omega.shape != (anchors.n_anchors,):
            raise ValueError(
                f"theta/omega shape mismatch with n_anchors ({anchors.n_anchors}): "
                f"theta={theta.shape}, omega={omega.shape}."
            )
        if not bool(np.all(np.isfinite(theta))) or not bool(np.all(np.isfinite(omega))):
            raise ValueError("anchors theta and omega must contain only finite values.")
        return theta, omega

    def render_views(self, anchors: AnchorSet) -> dict[str, ObservationView]:
        """Render ``numeric``, ``image``, and ``sequence`` views aligned to ``anchors``."""
        theta, omega = self._extract_state(anchors)
        n_anchors = anchors.n_anchors

        # 1. Numeric view: [sin(theta), cos(theta), omega]
        numeric_data = np.stack([np.sin(theta), np.cos(theta), omega], axis=1).astype(
            np.float64, copy=False
        )
        numeric_view = ObservationView(
            view_name="numeric",
            modality="numeric",
            anchor_ids=anchors.anchor_ids,
            data=numeric_data,
        )

        # 2. Image view: 2 frames at (t - dt, t) via exact backward RK4 step.
        theta_prev, _ = rk4_step(theta, omega, -self._params.dt, self._params)
        images = np.empty(
            (n_anchors, 2, self._image_size, self._image_size), dtype=np.float32
        )
        for idx in range(n_anchors):
            images[idx] = render_two_frame_image(
                float(theta_prev[idx]),
                float(theta[idx]),
                size=self._image_size,
            )
        image_view = ObservationView(
            view_name="image",
            modality="image",
            anchor_ids=anchors.anchor_ids,
            data=images,
        )

        # 3. Sequence view: past H steps of [sin(theta), cos(theta)] only (omega strictly hidden).
        thetas_back, _ = integrate_trajectory(
            theta,
            omega,
            steps=self._sequence_length - 1,
            dt=-self._params.dt,
            params=self._params,
            include_initial=True,
        )
        # Reverse to chronological order: t - (H - 1)*dt, ..., t - dt, t.
        thetas_hist = thetas_back[:, ::-1]
        seq_data = np.stack([np.sin(thetas_hist), np.cos(thetas_hist)], axis=-1).astype(
            np.float64, copy=False
        )
        sequence_view = ObservationView(
            view_name="sequence",
            modality="sequence",
            anchor_ids=anchors.anchor_ids,
            data=seq_data,
        )

        return {
            "numeric": numeric_view,
            "image": image_view,
            "sequence": sequence_view,
        }

    def render_targets(
        self,
        anchors: AnchorSet,
        horizon_steps: int = 1,
    ) -> dict[str, np.ndarray]:
        """Compute exact future state and energy targets ``horizon_steps * dt`` ahead."""
        h_steps = _validate_positive_int(horizon_steps, "horizon_steps", min_value=1)
        theta, omega = self._extract_state(anchors)

        thetas_fwd, omegas_fwd = integrate_trajectory(
            theta,
            omega,
            steps=h_steps,
            dt=self._params.dt,
            params=self._params,
            include_initial=False,
        )
        theta_next = thetas_fwd[:, -1]
        omega_next = omegas_fwd[:, -1]

        next_state = np.stack(
            [np.sin(theta_next), np.cos(theta_next), omega_next], axis=1
        ).astype(np.float64, copy=False)
        energy = np.asarray(
            mechanical_energy(theta_next, omega_next, self._params), dtype=np.float64
        )
        return {
            "next_state": next_state,
            "energy": energy,
        }

    def ground_truth_chart(self, anchors: AnchorSet, k: int) -> LocalChart:
        """Construct the ground-truth cylindrical phase-space k-NN ``LocalChart``."""
        theta, omega = self._extract_state(anchors)
        # Cylindrical embedding on S^1 x R preserves continuity across theta = +-pi.
        coords = np.stack(
            [np.sin(theta), np.cos(theta), omega / self._omega_scale], axis=1
        ).astype(np.float64, copy=False)
        bundle = EmbeddingBundle(
            body_id=self._world_id,
            layer_name="ground_truth_phase_space",
            anchor_ids=anchors.anchor_ids,
            embeddings=coords,
        )
        return build_local_chart(bundle, k=k, metric="euclidean", mutual_only=False)
