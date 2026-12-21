"""Physics invariants, chaos/boundedness, non-leakage, and M1 integration tests for LorenzWorld (M5)."""

from __future__ import annotations

import numpy as np
import pytest

from ghost.core import (
    AnchorSet,
    EmbeddingBundle,
    assert_anchor_alignment,
    build_local_chart,
    calibrate_pair,
)
from ghost.worlds import (
    BaseWorld,
    LorenzParams,
    LorenzWorld,
    PendulumParams,
    PendulumWorld,
)
from ghost.worlds.lorenz import (
    STANDARD_X_BOUND,
    STANDARD_Y_BOUND,
    STANDARD_Z_MAX,
    STANDARD_Z_MIN,
    classify_regime,
    denormalize_state,
    integrate_forward,
    is_within_standard_bounds,
    lorenz_rhs,
    normalize_state,
    render_lorenz_xz_frame,
    render_two_frame_xz_image,
    rk4_step,
)


def test_params_validation_and_public_exports() -> None:
    """R5-1 & R5-4: LorenzParams validation, divergence check, and public API exports."""
    params = LorenzParams()
    assert params.sigma == pytest.approx(10.0)
    assert params.rho == pytest.approx(28.0)
    assert params.beta == pytest.approx(8.0 / 3.0)
    assert params.dt == pytest.approx(0.01)
    assert params.substeps == 2
    assert params.divergence == pytest.approx(-(10.0 + 1.0 + 8.0 / 3.0))
    assert params.divergence < 0.0

    # Public API exports in ghost.worlds keep Pendulum intact and expose Lorenz.
    assert issubclass(LorenzWorld, BaseWorld)
    assert issubclass(PendulumWorld, BaseWorld)
    assert PendulumParams().gravity == pytest.approx(9.81)

    with pytest.raises(ValueError):
        LorenzParams(sigma=0.0)
    with pytest.raises(ValueError):
        LorenzParams(rho=-28.0)
    with pytest.raises(ValueError):
        LorenzParams(beta=float("nan"))
    with pytest.raises(ValueError):
        LorenzParams(dt=0.0)
    with pytest.raises(ValueError):
        LorenzParams(dt=-0.01)
    with pytest.raises(ValueError):
        LorenzParams(substeps=0)
    with pytest.raises(ValueError):
        LorenzParams(sigma=True)  # type: ignore[arg-type]

    # Normalization round-trip sanity check.
    sample = np.array([[10.0, -5.0, 28.0], [-12.0, 8.0, 18.0]], dtype=np.float64)
    np.testing.assert_allclose(denormalize_state(normalize_state(sample)), sample, atol=1e-12)


def test_chaos_butterfly_effect_and_boundedness() -> None:
    """R5-5 (1): Butterfly effect (>100x divergence from delta_0=1e-5) and strict boundedness."""
    params = LorenzParams(sigma=10.0, rho=28.0, beta=8.0 / 3.0, dt=0.01, substeps=2)

    # Burn in a point onto the strange attractor first.
    burn = integrate_forward(np.array([1.0, 1.0, 20.0]), steps=1000, dt=params.dt, params=params)
    s0 = burn[-1]
    delta0 = 1e-5
    s0_perturbed = s0 + np.array([delta0, 0.0, 0.0], dtype=np.float64)

    # Integrate both trajectories strictly forward for T = 15.0 (1500 steps).
    traj_a = integrate_forward(s0, steps=1500, dt=params.dt, params=params)
    traj_b = integrate_forward(s0_perturbed, steps=1500, dt=params.dt, params=params)

    assert traj_a.shape == (1501, 3)
    assert traj_b.shape == (1501, 3)
    assert bool(np.all(np.isfinite(traj_a)))
    assert bool(np.all(np.isfinite(traj_b)))

    # Chaos check: distance grows by far more than 100x from delta_0 = 1e-5.
    dists = np.linalg.norm(traj_a - traj_b, axis=-1)
    initial_dist = float(dists[0])
    final_dist = float(dists[-1])
    max_dist = float(np.max(dists))
    assert initial_dist == pytest.approx(delta0, rel=1e-9)
    assert final_dist / initial_dist > 100.0
    assert max_dist / initial_dist > 100.0

    # Boundedness check on both trajectories: |x| < 35, |y| < 45, 0 <= z < 65.
    for traj in (traj_a, traj_b):
        assert is_within_standard_bounds(traj)
        assert float(np.max(np.abs(traj[:, 0]))) < STANDARD_X_BOUND
        assert float(np.max(np.abs(traj[:, 1]))) < STANDARD_Y_BOUND
        assert float(np.min(traj[:, 2])) >= STANDARD_Z_MIN
        assert float(np.max(traj[:, 2])) < STANDARD_Z_MAX


def test_backward_integration_strictly_rejected() -> None:
    """R5-5 (2): Dissipative Lorenz integrator explicitly rejects dt <= 0 and steps < 0."""
    params = LorenzParams()
    state = np.array([5.0, 5.0, 25.0], dtype=np.float64)

    # Vector field sanity check at a known point.
    rhs = lorenz_rhs(state, params)
    assert rhs.shape == (3,)
    assert rhs[0] == pytest.approx(0.0)
    assert rhs[1] == pytest.approx(5.0 * (28.0 - 25.0) - 5.0)
    assert rhs[2] == pytest.approx(25.0 - (8.0 / 3.0) * 25.0)

    # rk4_step rejects dt <= 0 and non-finite dt.
    for bad_dt in (-0.01, -1e-6, 0.0, float("nan"), float("-inf")):
        with pytest.raises(ValueError):
            rk4_step(state, bad_dt, params)

    # integrate_forward rejects dt <= 0 and steps < 0.
    for bad_dt in (-0.01, 0.0):
        with pytest.raises(ValueError):
            integrate_forward(state, steps=10, dt=bad_dt, params=params)
    for bad_steps in (-1, -100):
        with pytest.raises(ValueError):
            integrate_forward(state, steps=bad_steps, dt=params.dt, params=params)
    with pytest.raises(ValueError):
        integrate_forward(state, steps=True, dt=params.dt, params=params)  # type: ignore[arg-type]


def test_natural_three_regime_distribution_and_determinism() -> None:
    """R5-5 (3): Deterministic natural invariant-measure sampling with symmetric wings."""
    world = LorenzWorld()
    assert world.world_id == "lorenz_attractor_v1"

    anchors_a = world.sample_anchors(n=200, seed=0)
    anchors_b = world.sample_anchors(n=200, seed=0)
    anchors_c = world.sample_anchors(n=200, seed=1)

    # Bitwise determinism for identical seed.
    assert anchors_a.n_anchors == 200
    assert np.array_equal(anchors_a.anchor_ids, anchors_b.anchor_ids)
    assert np.array_equal(anchors_a.metadata["xyz"], anchors_b.metadata["xyz"])
    assert np.array_equal(anchors_a.metadata["window_xyz"], anchors_b.metadata["window_xyz"])
    assert np.array_equal(anchors_a.metadata["regime"], anchors_b.metadata["regime"])

    # Different seed produces independent anchor states.
    assert not np.array_equal(anchors_a.metadata["xyz"], anchors_c.metadata["xyz"])
    assert float(np.mean(np.abs(anchors_a.metadata["xyz"] - anchors_c.metadata["xyz"]))) > 1.0

    # All sampled states and windows remain strictly within standard attractor bounds.
    assert is_within_standard_bounds(anchors_a.metadata["xyz"])
    assert is_within_standard_bounds(anchors_a.metadata["window_xyz"])

    # Natural invariant measure covers all 3 regimes with roughly symmetric left/right wings.
    regimes = anchors_a.metadata["regime"]
    counts = {
        label: int(np.count_nonzero(regimes == label))
        for label in ("left_wing", "transition", "right_wing")
    }
    assert sum(counts.values()) == 200
    assert counts["left_wing"] > 0
    assert counts["right_wing"] > 0
    assert counts["transition"] > 0

    # Wing symmetry check under natural invariant measure (x -> -x symmetry of Lorenz ODE).
    wing_total = counts["left_wing"] + counts["right_wing"]
    imbalance = abs(counts["left_wing"] - counts["right_wing"]) / wing_total
    assert imbalance < 0.35, f"Unexpected wing asymmetry: {counts}"

    # Scalar regime classification sanity check.
    assert classify_regime(-5.0) == "left_wing"
    assert classify_regime(0.0) == "transition"
    assert classify_regime(3.0) == "transition"
    assert classify_regime(5.0) == "right_wing"


def test_observation_views_alignment_non_leakage_and_targets() -> None:
    """R5-5 (4): View alignment, image range/motion/y-invariance, sequence x-only, and targets."""
    world = LorenzWorld(image_size=32, sequence_length=16, trail_length=8)
    anchors = world.sample_anchors(n=40, seed=7)
    views = world.render_views(anchors)

    assert set(views.keys()) == {"numeric", "image", "sequence"}
    assert_anchor_alignment(anchors, views["numeric"], views["image"], views["sequence"])

    # ObservationView has no metadata leakage channel.
    for view in views.values():
        assert not hasattr(view, "metadata")

    # 1. Numeric view checks
    num = views["numeric"]
    assert num.modality == "numeric"
    assert num.data.shape == (40, 3)
    np.testing.assert_allclose(num.data, normalize_state(anchors.metadata["xyz"]), atol=1e-12)

    # 2. Image view checks: shape (N, 2, 32, 32), float32, [0, 1], non-zero inter-frame motion.
    img = views["image"]
    assert img.modality == "image"
    assert img.data.shape == (40, 2, 32, 32)
    assert img.data.dtype == np.float32
    assert float(np.min(img.data)) >= 0.0
    assert float(np.max(img.data)) <= 1.0

    frame_diffs = np.max(np.abs(img.data[:, 1] - img.data[:, 0]), axis=(1, 2))
    assert bool(np.all(frame_diffs > 1e-3)), "Every trajectory must show motion between frames."

    # Verify anti-aliasing (intermediate gray values strictly between 0.05 and 0.95).
    mid_gray_count = int(np.count_nonzero((img.data[0, 1] > 0.05) & (img.data[0, 1] < 0.95)))
    assert mid_gray_count >= 10

    # Renderer rejects 3D (x, y, z) input directly.
    with pytest.raises(ValueError):
        render_lorenz_xz_frame(np.zeros((8, 3), dtype=np.float64), size=32)

    # Direct proof of zero y-leakage: perturb y drastically while keeping (x, z) identical.
    mod_xyz = np.array(anchors.metadata["xyz"], copy=True)
    mod_window = np.array(anchors.metadata["window_xyz"], copy=True)
    mod_xyz[:, 1] = -mod_xyz[:, 1] + 25.0
    mod_window[:, :, 1] = -mod_window[:, :, 1] + 25.0

    anchors_y_perturbed = AnchorSet(
        world_id=world.world_id,
        anchor_ids=anchors.anchor_ids,
        metadata={
            "xyz": mod_xyz,
            "regime": anchors.metadata["regime"],
            "window_xyz": mod_window,
            "anchor_step": anchors.metadata["anchor_step"],
            "obs_dt": anchors.metadata["obs_dt"],
            "params": anchors.metadata["params"],
        },
    )
    views_y_perturbed = world.render_views(anchors_y_perturbed)

    # Image and sequence views must be bit-for-bit invariant to y changes; numeric must change.
    assert np.array_equal(views["image"].data, views_y_perturbed["image"].data)
    assert np.array_equal(views["sequence"].data, views_y_perturbed["sequence"].data)
    assert not np.array_equal(views["numeric"].data, views_y_perturbed["numeric"].data)

    # Standalone two-frame renderer check with dummy identical (x, z) trails.
    dummy_prev = anchors.metadata["window_xyz"][0, 0:8, :][:, [0, 2]]
    dummy_curr = anchors.metadata["window_xyz"][0, 1:9, :][:, [0, 2]]
    two_frame = render_two_frame_xz_image(dummy_prev, dummy_curr, size=32)
    assert two_frame.shape == (2, 32, 32)
    assert two_frame.dtype == np.float32

    # 3. Sequence view checks: (N, H, 1), final value matches current scaled x(t).
    seq = views["sequence"]
    assert seq.modality == "sequence"
    assert seq.data.shape == (40, 16, 1)
    np.testing.assert_allclose(seq.data[:, -1, 0], num.data[:, 0], atol=1e-12)

    # 4. Targets check: horizon within precomputed window and horizon beyond max_horizon.
    targets_5 = world.render_targets(anchors, horizon_steps=5)
    assert set(targets_5.keys()) == {"next_state"}
    assert targets_5["next_state"].shape == (40, 3)

    # Verify target equals exact forward RK4 from current anchor state.
    expected_fwd = integrate_forward(
        anchors.metadata["xyz"],
        steps=5,
        dt=world.obs_dt,
        params=world.params,
        substeps=world.params.substeps * world.obs_stride,
        include_initial=False,
    )[:, -1, :]
    np.testing.assert_allclose(
        targets_5["next_state"], normalize_state(expected_fwd), atol=1e-12
    )

    targets_15 = world.render_targets(anchors, horizon_steps=15)
    assert targets_15["next_state"].shape == (40, 3)
    assert bool(np.all(np.isfinite(targets_15["next_state"])))


def test_m1_core_integration_numeric_vs_ground_truth_calibration() -> None:
    """R5-5 (5): Numeric view LocalChart vs ground_truth_chart passes permutation calibration."""
    world = LorenzWorld()
    anchors = world.sample_anchors(n=120, seed=0)
    views = world.render_views(anchors)

    numeric_bundle = EmbeddingBundle(
        body_id="oracle_numeric_view",
        layer_name="raw_numeric",
        anchor_ids=views["numeric"].anchor_ids,
        embeddings=views["numeric"].data,
    )
    numeric_chart = build_local_chart(numeric_bundle, k=10, metric="euclidean")
    gt_chart = world.ground_truth_chart(anchors, k=10)

    calib = calibrate_pair(numeric_chart, gt_chart, n_permutations=200, seed=0, mode="jaccard")
    assert calib.calibrated_score > 0.90, (
        f"Expected calibrated_score > 0.90, got {calib.calibrated_score:.4f}"
    )
    assert calib.p_value < 0.02, f"Expected p_value < 0.02, got {calib.p_value:.4f}"
