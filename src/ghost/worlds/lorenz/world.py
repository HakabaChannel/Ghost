"""3D chaotic Lorenz attractor World for Project Ghost Phase 2."""

from __future__ import annotations

import numpy as np

from ghost.core.knn import build_local_chart
from ghost.core.types import AnchorSet, EmbeddingBundle, LocalChart, ObservationView
from ghost.worlds.base import BaseWorld
from ghost.worlds.lorenz.physics import (
    STATE_MEAN,
    STATE_SCALE,
    LorenzParams,
    classify_regime,
    integrate_forward,
    normalize_state,
)
from ghost.worlds.lorenz.renderer import render_two_frame_xz_image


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


class LorenzWorld(BaseWorld):
    """Phase 2 World: 3D dissipative chaotic Lorenz strange attractor.

    Samples anchors from the attractor's natural invariant measure by burning in
    independent initial conditions via strictly forward RK4 integration, then
    generating a full forward trajectory window
    ``[t - past * dt_obs, ..., t, ..., t + max_horizon * dt_obs]`` per anchor
    without ever integrating backward in time.

    Provides three heterogeneous, non-leaking observation views per anchor:
    - ``"numeric"``: ``(N, 3)`` fixed-scale normalized ``[x, y, z]``
    - ``"image"``: ``(N, 2, size, size)`` 2-frame x-z projection (``y`` hidden)
    - ``"sequence"``: ``(N, H, 1)`` past ``H`` steps of normalized ``x(t)`` only
      (``y`` and ``z`` strictly hidden; Takens delay-embedding view)
    """

    def __init__(
        self,
        params: LorenzParams | None = None,
        *,
        image_size: int = 32,
        sequence_length: int = 16,
        trail_length: int = 8,
        obs_stride: int = 2,
        burn_in_steps: int = 1000,
        max_horizon: int = 10,
        transition_threshold: float = 3.0,
        world_id: str = "lorenz_attractor_v1",
    ) -> None:
        if params is None:
            params = LorenzParams()
        if not isinstance(params, LorenzParams):
            raise ValueError("params must be a LorenzParams instance.")
        if not isinstance(world_id, str) or not world_id.strip():
            raise ValueError("world_id must be a non-empty string.")
        if isinstance(transition_threshold, bool) or not isinstance(
            transition_threshold, (int, float, np.integer, np.floating)
        ):
            raise ValueError("transition_threshold must be a non-negative finite number.")
        th_val = float(transition_threshold)
        if not np.isfinite(th_val) or th_val < 0.0:
            raise ValueError(
                f"transition_threshold must be finite and >= 0 (got {transition_threshold!r})."
            )

        self._params = params
        self._image_size = _validate_positive_int(image_size, "image_size", min_value=8)
        self._sequence_length = _validate_positive_int(
            sequence_length, "sequence_length", min_value=2
        )
        self._trail_length = _validate_positive_int(trail_length, "trail_length", min_value=2)
        self._obs_stride = _validate_positive_int(obs_stride, "obs_stride", min_value=1)
        self._burn_in_steps = _validate_positive_int(
            burn_in_steps, "burn_in_steps", min_value=100
        )
        self._max_horizon = _validate_positive_int(max_horizon, "max_horizon", min_value=1)
        self._transition_threshold = th_val
        self._world_id = world_id

    @property
    def world_id(self) -> str:
        return self._world_id

    @property
    def params(self) -> LorenzParams:
        return self._params

    @property
    def image_size(self) -> int:
        return self._image_size

    @property
    def sequence_length(self) -> int:
        return self._sequence_length

    @property
    def trail_length(self) -> int:
        return self._trail_length

    @property
    def obs_stride(self) -> int:
        return self._obs_stride

    @property
    def obs_dt(self) -> float:
        """Observation step size ``obs_stride * params.dt``."""
        return float(self._obs_stride * self._params.dt)

    @property
    def burn_in_steps(self) -> int:
        return self._burn_in_steps

    @property
    def max_horizon(self) -> int:
        return self._max_horizon

    @property
    def transition_threshold(self) -> float:
        return self._transition_threshold

    def _sample_initial_conditions(
        self,
        n: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample independent 3D initial conditions away from the unstable origin."""
        x0 = rng.uniform(-15.0, 15.0, size=n)
        y0 = rng.uniform(-15.0, 15.0, size=n)
        z0 = rng.uniform(5.0, 45.0, size=n)
        # Ensure no trajectory starts on the invariant z-axis (x = y = 0).
        near_axis = (x0 * x0 + y0 * y0) < 0.25
        if bool(np.any(near_axis)):
            signs = rng.choice(np.array([-1.0, 1.0]), size=int(np.count_nonzero(near_axis)))
            x0[near_axis] = signs * 1.0
        return np.stack([x0, y0, z0], axis=-1).astype(np.float64, copy=False)

    def sample_anchors(self, n: int, seed: int) -> AnchorSet:
        """Deterministically sample ``n`` anchors from the natural Lorenz invariant measure."""
        n_anchors = _validate_positive_int(n, "n", min_value=1)
        seed_val = _validate_seed(seed)
        rng = np.random.default_rng(seed_val)

        # 1. Sample independent initial conditions and burn in strictly forward via RK4.
        init_states = self._sample_initial_conditions(n_anchors, rng)
        burn_in_traj = integrate_forward(
            init_states,
            steps=self._burn_in_steps,
            dt=self._params.dt,
            params=self._params,
            include_initial=False,
        )
        post_burn_in = burn_in_traj[:, -1, :]

        # 2. Generate the entire forward trajectory window in one forward pass:
        #    [0 .. anchor_step] covers past observations up to current time t,
        #    [anchor_step + 1 .. anchor_step + max_horizon] covers future targets.
        anchor_step = max(self._sequence_length - 1, self._trail_length)
        total_obs_steps = anchor_step + self._max_horizon
        window_xyz = integrate_forward(
            post_burn_in,
            steps=total_obs_steps,
            dt=self.obs_dt,
            params=self._params,
            substeps=self._params.substeps * self._obs_stride,
            include_initial=True,
        )

        xyz = window_xyz[:, anchor_step, :]
        regime = np.asarray(classify_regime(xyz[:, 0], self._transition_threshold))
        anchor_ids = np.arange(n_anchors, dtype=np.int64)

        return AnchorSet(
            world_id=self._world_id,
            anchor_ids=anchor_ids,
            metadata={
                "xyz": _freeze_array(xyz),
                "regime": _freeze_array(regime),
                "window_xyz": _freeze_array(window_xyz),
                "anchor_step": anchor_step,
                "obs_dt": self.obs_dt,
                "params": self._params,
                "seed": seed_val,
            },
        )

    def _extract_window(self, anchors: AnchorSet) -> tuple[np.ndarray, np.ndarray, int]:
        if not isinstance(anchors, AnchorSet):
            raise ValueError("anchors must be an AnchorSet instance.")
        if anchors.world_id != self._world_id:
            raise ValueError(
                f"AnchorSet world_id mismatch: expected {self._world_id!r}, got {anchors.world_id!r}."
            )
        for key in ("xyz", "window_xyz", "anchor_step"):
            if key not in anchors.metadata:
                raise ValueError(f"anchors.metadata must contain {key!r}.")

        xyz = np.asarray(anchors.metadata["xyz"], dtype=np.float64)
        window_xyz = np.asarray(anchors.metadata["window_xyz"], dtype=np.float64)
        anchor_step_raw = anchors.metadata["anchor_step"]

        if isinstance(anchor_step_raw, bool) or not isinstance(
            anchor_step_raw, (int, np.integer)
        ):
            raise ValueError("anchors.metadata['anchor_step'] must be a non-negative integer.")
        anchor_step = int(anchor_step_raw)

        if xyz.shape != (anchors.n_anchors, 3):
            raise ValueError(
                f"xyz shape mismatch: expected ({anchors.n_anchors}, 3), got {xyz.shape}."
            )
        if window_xyz.ndim != 3 or window_xyz.shape[0] != anchors.n_anchors or window_xyz.shape[2] != 3:
            raise ValueError(
                f"window_xyz must have shape ({anchors.n_anchors}, T, 3), got {window_xyz.shape}."
            )
        if anchor_step < 0 or anchor_step >= window_xyz.shape[1]:
            raise ValueError(
                f"anchor_step ({anchor_step}) out of bounds for window length {window_xyz.shape[1]}."
            )
        if not bool(np.all(np.isfinite(xyz))) or not bool(np.all(np.isfinite(window_xyz))):
            raise ValueError("anchors xyz and window_xyz must contain only finite values.")
        return xyz, window_xyz, anchor_step

    def render_views(self, anchors: AnchorSet) -> dict[str, ObservationView]:
        """Render ``numeric``, ``image``, and ``sequence`` views aligned to ``anchors``."""
        xyz, window_xyz, anchor_step = self._extract_window(anchors)
        n_anchors = anchors.n_anchors

        if anchor_step < self._sequence_length - 1:
            raise ValueError(
                f"window_xyz has insufficient past steps ({anchor_step}) for sequence_length={self._sequence_length}."
            )
        if anchor_step < self._trail_length:
            raise ValueError(
                f"window_xyz has insufficient past steps ({anchor_step}) for trail_length={self._trail_length}."
            )

        # 1. Numeric view: fixed-scale normalized [x, y, z] of shape (N, 3).
        numeric_data = normalize_state(xyz).astype(np.float64, copy=False)
        numeric_view = ObservationView(
            view_name="numeric",
            modality="numeric",
            anchor_ids=anchors.anchor_ids,
            data=numeric_data,
        )

        # 2. Image view: 2-frame x-z projection (N, 2, size, size); y-axis strictly excluded.
        prev_start = anchor_step - self._trail_length
        prev_end = anchor_step  # exclusive -> ends at anchor_step - 1 (t - dt_obs)
        curr_start = anchor_step - self._trail_length + 1
        curr_end = anchor_step + 1  # exclusive -> ends at anchor_step (t)

        trails_prev_xz = window_xyz[:, prev_start:prev_end, :][:, :, [0, 2]]
        trails_curr_xz = window_xyz[:, curr_start:curr_end, :][:, :, [0, 2]]

        images = np.empty(
            (n_anchors, 2, self._image_size, self._image_size), dtype=np.float32
        )
        for idx in range(n_anchors):
            images[idx] = render_two_frame_xz_image(
                trails_prev_xz[idx],
                trails_curr_xz[idx],
                size=self._image_size,
            )
        image_view = ObservationView(
            view_name="image",
            modality="image",
            anchor_ids=anchors.anchor_ids,
            data=images,
        )

        # 3. Sequence view: past H steps of normalized x(t) only (N, H, 1); y and z strictly hidden.
        seq_start = anchor_step - self._sequence_length + 1
        seq_end = anchor_step + 1
        x_hist = window_xyz[:, seq_start:seq_end, 0]
        x_hist_norm = (x_hist - float(STATE_MEAN[0])) / float(STATE_SCALE[0])
        seq_data = x_hist_norm[:, :, np.newaxis].astype(np.float64, copy=False)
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
        horizon_steps: int = 5,
    ) -> dict[str, np.ndarray]:
        """Return future normalized 3D state ``next_state`` at ``t + horizon_steps * dt_obs``."""
        h_steps = _validate_positive_int(horizon_steps, "horizon_steps", min_value=1)
        _, window_xyz, anchor_step = self._extract_window(anchors)

        target_idx = anchor_step + h_steps
        if target_idx < window_xyz.shape[1]:
            future_xyz = window_xyz[:, target_idx, :]
        else:
            extra_steps = target_idx - (window_xyz.shape[1] - 1)
            obs_dt = float(anchors.metadata.get("obs_dt", self.obs_dt))
            extra_traj = integrate_forward(
                window_xyz[:, -1, :],
                steps=extra_steps,
                dt=obs_dt,
                params=self._params,
                substeps=self._params.substeps * self._obs_stride,
                include_initial=False,
            )
            future_xyz = extra_traj[:, -1, :]

        next_state = normalize_state(future_xyz).astype(np.float64, copy=False)
        return {
            "next_state": next_state,
        }

    def ground_truth_chart(self, anchors: AnchorSet, k: int) -> LocalChart:
        """Construct the ground-truth 3D strange-attractor k-NN ``LocalChart``."""
        xyz, _, _ = self._extract_window(anchors)
        coords = normalize_state(xyz).astype(np.float64, copy=False)
        bundle = EmbeddingBundle(
            body_id=self._world_id,
            layer_name="ground_truth_attractor",
            anchor_ids=anchors.anchor_ids,
            embeddings=coords,
        )
        return build_local_chart(bundle, k=k, metric="euclidean", mutual_only=False)
