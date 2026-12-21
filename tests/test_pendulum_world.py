"""Physics invariants, non-leakage, and M1 integration tests for PendulumWorld (M2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ghost.core import (
    AnchorSet,
    EmbeddingBundle,
    assert_anchor_alignment,
    build_local_chart,
    calibrate_pair,
)
from ghost.worlds import BaseWorld, PendulumParams, PendulumWorld
from ghost.worlds.pendulum import (
    classify_regime,
    integrate_trajectory,
    mechanical_energy,
    render_pendulum_frame,
    render_two_frame_image,
    rk4_step,
    wrap_angle,
)


def _angular_diff(a: float, b: float) -> float:
    return abs(wrap_angle(a - b))


def test_params_validation_and_public_exports() -> None:
    params = PendulumParams()
    assert params.gravity == pytest.approx(9.81)
    assert params.length == pytest.approx(1.0)
    assert params.dt == pytest.approx(0.05)
    assert issubclass(PendulumWorld, BaseWorld)

    with pytest.raises(ValueError):
        PendulumParams(gravity=0.0)
    with pytest.raises(ValueError):
        PendulumParams(length=-1.0)
    with pytest.raises(ValueError):
        PendulumParams(dt=0.0)
    with pytest.raises(ValueError):
        PendulumParams(substeps=0)
    with pytest.raises(ValueError):
        PendulumParams(separatrix_tol=1.0)


def test_wrap_angle_canonical_interval() -> None:
    angles = np.array([-3.0 * math.pi, -math.pi, 0.0, math.pi, 3.0 * math.pi, 2.0 * math.pi])
    wrapped = wrap_angle(angles)
    assert np.all(wrapped >= -math.pi)
    assert np.all(wrapped < math.pi)
    assert wrap_angle(math.pi) == pytest.approx(-math.pi)
    assert wrap_angle(-math.pi) == pytest.approx(-math.pi)


def test_energy_conservation_and_nonlinearity_across_three_regimes() -> None:
    """R2-5 (1): 200-step (10s) RK4 energy conservation < 1e-4 & genuine nonlinear period."""
    params = PendulumParams(gravity=9.81, length=1.0, dt=0.05)
    omega_sep = 2.0 * math.sqrt(params.gravity / params.length)

    cases = {
        "libration": (2.2, 0.0),
        "separatrix": (0.0, omega_sep * 0.999),
        "rotation": (0.0, omega_sep * 1.35),
    }

    for expected_regime, (th0, om0) in cases.items():
        assert classify_regime(th0, om0, params) == expected_regime
        thetas, omegas = integrate_trajectory(th0, om0, steps=200, dt=params.dt, params=params)
        assert thetas.shape == (201,)
        assert omegas.shape == (201,)
        assert np.all(thetas >= -math.pi)
        assert np.all(thetas < math.pi)

        energies = mechanical_energy(thetas, omegas, params)
        max_err = float(np.max(np.abs(energies - energies[0])))
        assert max_err < 1e-4, f"{expected_regime} energy drift too large: {max_err}"

    # Nonlinearity check: large-amplitude libration period must be significantly longer
    # than the small-angle linear period T_0 = 2 * pi * sqrt(L / g).
    th0_large = 2.2
    thetas_nl, _ = integrate_trajectory(th0_large, 0.0, steps=200, dt=params.dt, params=params)
    # First zero crossing from positive to negative corresponds to a quarter period (T / 4).
    cross_idx = int(np.where((thetas_nl[:-1] > 0.0) & (thetas_nl[1:] <= 0.0))[0][0])
    # Linear interpolation of crossing time for accurate period estimate.
    frac = thetas_nl[cross_idx] / (thetas_nl[cross_idx] - thetas_nl[cross_idx + 1])
    t_quarter = (cross_idx + frac) * params.dt
    t_measured = 4.0 * t_quarter
    t_linear = 2.0 * math.pi * math.sqrt(params.length / params.gravity)
    assert t_measured > 1.3 * t_linear


def test_time_reversibility_forward_then_backward() -> None:
    """R2-5 (2): Forward H steps then backward H steps recovers initial state within 1e-5."""
    params = PendulumParams(gravity=9.81, length=1.0, dt=0.05)
    omega_sep = 2.0 * math.sqrt(params.gravity / params.length)
    steps = 20

    initial_states = [
        (1.4, -0.8),
        (0.2, omega_sep * 0.995),
        (-2.5, omega_sep * 1.3),
    ]

    for th0, om0 in initial_states:
        th_fwd, om_fwd = integrate_trajectory(th0, om0, steps=steps, dt=params.dt, params=params)
        th_end, om_end = float(th_fwd[-1]), float(om_fwd[-1])

        th_bwd, om_bwd = integrate_trajectory(
            th_end, om_end, steps=steps, dt=-params.dt, params=params
        )
        th_rec, om_rec = float(th_bwd[-1]), float(om_bwd[-1])

        assert _angular_diff(th_rec, th0) < 1e-5
        assert abs(om_rec - om0) < 1e-5


def test_stratified_sampling_covers_all_three_regimes_deterministically() -> None:
    """R2-5 (3): sample_anchors(120, seed=0) covers all three regimes and is deterministic."""
    world = PendulumWorld()
    anchors_a = world.sample_anchors(n=120, seed=0)
    anchors_b = world.sample_anchors(n=120, seed=0)

    assert anchors_a.n_anchors == 120
    assert np.array_equal(anchors_a.anchor_ids, anchors_b.anchor_ids)
    assert np.array_equal(anchors_a.metadata["theta"], anchors_b.metadata["theta"])
    assert np.array_equal(anchors_a.metadata["omega"], anchors_b.metadata["omega"])

    regimes = anchors_a.metadata["regime"]
    counts = {
        label: int(np.count_nonzero(regimes == label))
        for label in ("libration", "separatrix", "rotation")
    }
    assert counts["libration"] >= 30
    assert counts["separatrix"] >= 30
    assert counts["rotation"] >= 30
    assert sum(counts.values()) == 120


def test_cylindrical_topology_continuity_across_plus_minus_pi() -> None:
    """R2-5 (4): theta = +pi - 0.02 and theta = -pi + 0.02 (same omega) are mutual 1-NNs."""
    world = PendulumWorld()
    base = world.sample_anchors(n=40, seed=7)

    # Inject a boundary-straddling pair at indices 0 and 1 with identical omega.
    theta = np.array(base.metadata["theta"], copy=True)
    omega = np.array(base.metadata["omega"], copy=True)
    # Ensure no other point sits arbitrarily close to (+-pi, 4.5).
    theta = np.where(np.abs(np.abs(theta) - math.pi) < 0.3, 0.0, theta)
    theta[0] = math.pi - 0.02
    omega[0] = 4.5
    theta[1] = -math.pi + 0.02
    omega[1] = 4.5

    anchors = AnchorSet(
        world_id=world.world_id,
        anchor_ids=base.anchor_ids,
        metadata={
            "theta": theta,
            "omega": omega,
            "energy": mechanical_energy(theta, omega, world.params),
            "regime": classify_regime(theta, omega, world.params),
            "params": world.params,
        },
    )

    chart = world.ground_truth_chart(anchors, k=5)
    assert int(chart.neighbors[0, 0]) == 1
    assert int(chart.neighbors[1, 0]) == 0


def test_observation_views_alignment_non_leakage_and_targets() -> None:
    """R2-5 (5): Alignment, image range/motion/angle contrast, sequence non-leakage, targets."""
    world = PendulumWorld(sequence_length=8, image_size=32)
    anchors = world.sample_anchors(n=60, seed=42)
    views = world.render_views(anchors)

    assert set(views.keys()) == {"numeric", "image", "sequence"}
    assert_anchor_alignment(anchors, views["numeric"], views["image"], views["sequence"])

    # ObservationView has no metadata leakage channel.
    for view in views.values():
        assert not hasattr(view, "metadata")

    # Numeric view checks
    num = views["numeric"]
    assert num.modality == "numeric"
    assert num.data.shape == (60, 3)
    np.testing.assert_allclose(
        num.data[:, 0] ** 2 + num.data[:, 1] ** 2, np.ones(60), atol=1e-12
    )

    # Image view checks
    img = views["image"]
    assert img.modality == "image"
    assert img.data.shape == (60, 2, 32, 32)
    assert img.data.dtype == np.float32
    assert float(np.min(img.data)) >= 0.0
    assert float(np.max(img.data)) <= 1.0

    # Non-zero velocity states must produce distinct t - dt and t frames.
    omegas = anchors.metadata["omega"]
    moving_indices = np.where(np.abs(omegas) > 0.25)[0]
    assert moving_indices.size > 0
    for idx in moving_indices[:10]:
        frame_diff = float(np.max(np.abs(img.data[idx, 1] - img.data[idx, 0])))
        assert frame_diff > 1e-3

    # Angles differing by pi must render clearly different images with anti-aliased pixels.
    frame_down = render_pendulum_frame(0.0, size=32)
    frame_up = render_pendulum_frame(math.pi, size=32)
    assert float(np.mean(np.abs(frame_down - frame_up))) > 0.05
    # Verify anti-aliasing (intermediate gray values strictly between 0 and 1, not binary dot).
    mid_gray_count = int(np.count_nonzero((frame_down > 0.05) & (frame_down < 0.95)))
    assert mid_gray_count >= 10
    two_frame = render_two_frame_image(0.0, 0.3, size=32)
    assert two_frame.shape == (2, 32, 32)
    assert two_frame.dtype == np.float32

    # Sequence view checks: shape (N, H, 2), unit circle at every step, no omega leakage.
    seq = views["sequence"]
    assert seq.modality == "sequence"
    assert seq.data.shape == (60, 8, 2)
    unit_norm_sq = seq.data[:, :, 0] ** 2 + seq.data[:, :, 1] ** 2
    np.testing.assert_allclose(unit_norm_sq, np.ones((60, 8)), atol=1e-12)
    # Final step in sequence matches current [sin(theta), cos(theta)].
    np.testing.assert_allclose(seq.data[:, -1, :], num.data[:, :2], atol=1e-12)
    # Second-to-last step matches exact backward RK4 step.
    th_prev, _ = rk4_step(
        anchors.metadata["theta"], omegas, -world.params.dt, world.params
    )
    np.testing.assert_allclose(
        seq.data[:, -2, :], np.stack([np.sin(th_prev), np.cos(th_prev)], axis=1), atol=1e-12
    )

    # Targets checks: future state and energy conservation.
    targets = world.render_targets(anchors, horizon_steps=5)
    assert set(targets.keys()) == {"next_state", "energy"}
    assert targets["next_state"].shape == (60, 3)
    assert targets["energy"].shape == (60,)
    np.testing.assert_allclose(
        targets["next_state"][:, 0] ** 2 + targets["next_state"][:, 1] ** 2,
        np.ones(60),
        atol=1e-12,
    )
    e0 = anchors.metadata["energy"]
    assert float(np.max(np.abs(targets["energy"] - e0))) < 1e-4


def test_m1_core_integration_numeric_vs_ground_truth_calibration() -> None:
    """R2-5 (6): Numeric view LocalChart vs ground_truth_chart passes permutation calibration."""
    world = PendulumWorld()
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
    assert calib.calibrated_score > 0.7, (
        f"Expected calibrated_score > 0.7, got {calib.calibrated_score:.4f}"
    )
    assert calib.p_value < 0.02, f"Expected p_value < 0.02, got {calib.p_value:.4f}"
