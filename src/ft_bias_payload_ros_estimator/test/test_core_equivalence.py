"""The streaming core and the node's estimator against the stored synthetic run.

Per entry at every sample: |delta| <= 1e-9 max(|ref|, sd_ref) for the 32 states and their
standard deviations, and for the joint filter's q, dq, ddq (scaled by the filter's own sd); the
motion gate and grasp state identical. The expected outputs were computed on another machine,
and numpy builds round differently (BLAS, LAPACK, SIMD): a stock ROS image differed by 3e-11 on
dq, where the machine that made the fixture reproduces it exactly.
"""

import numpy as np

import harness as H
from ft_bias_payload_ros_estimator import core

TOL = 1e-9

def assert_equivalent(actual, ref, setup):
    assert np.array_equal(actual["t"], ref["t"]), "different wrench samples kept"
    assert np.array_equal(actual["gamma"], ref["gamma"]), "grasp state differs"
    assert np.array_equal(actual["moving"], ref["moving"]), "motion gate differs"
    assert H.per_entry_error(actual["x"], ref["x"], ref["sd"]) <= TOL
    assert H.per_entry_error(actual["sd"], ref["sd"], ref["sd"]) <= TOL
    for key, scale in zip(("q", "dq", "ddq"), H.joint_scales(setup, actual["tj"])):
        assert H.per_entry_error(actual[key], ref[key], scale) <= TOL, key


def fixture():
    data = np.load(H.FIXTURE)
    inputs = {k: data[k] for k in ("joints", "wrench_axia", "holding")}
    ref = {k: data["ref_" + k] for k in ("t", "x", "sd", "moving", "gamma", "q", "dq", "ddq")}
    return inputs, H.fixture_setup(data), ref


def test_synthetic_run_matches_stored_reference():
    inputs, setup, ref = fixture()
    actual = H.run_streaming(inputs, setup)
    # The fixture exercises what it is meant to: dropped samples, gate edges, a grasp.
    assert len(ref["t"]) == len(inputs["wrench_axia"]) - 2
    assert ref["gamma"].any() and not ref["gamma"].all()
    assert np.count_nonzero(np.diff(ref["moving"].astype(int))) >= 3
    assert_equivalent(actual, ref, setup)


# Pieces not covered by the replays ---------------------------------------------------------

def test_drift_process_noise_matches_paper_config():
    # payload_axia.yaml: r = 0.15 N/min, 0.006 N m/min, tau = 600 s.
    Qb, r2 = core.drift_process_noise(0.15, 0.006, 600.0)
    np.testing.assert_allclose(Qb, [1.0416666666666667e-08] * 3 + [1.6666666666666667e-11] * 3,
                               rtol=1e-15)
    np.testing.assert_allclose(r2, [6.25e-06] * 3 + [1.0e-08] * 3, rtol=1e-15)


def test_update_noise_override_is_one_shot():
    rng = np.random.default_rng(0)
    args = dict(theta0=np.zeros(10), x0=np.zeros(32), P0=np.ones(32), Qb=np.ones(6) * 1e-8,
                s=np.full(6, 0.09), V=np.full((6, 10), 1e-3),
                object_prior_mean=np.zeros(10), object_prior_cov=np.ones(10))
    D, w = rng.normal(size=(6, 10)), rng.normal(size=6)
    a = core.BiasPayloadKF(**args)
    a.update(w, D, 0, s=np.full(6, 0.01))
    b = core.BiasPayloadKF(**{**args, "s": np.full(6, 0.01)})
    b.update(w, D, 0)
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_array_equal(a.P, b.P)
    np.testing.assert_array_equal(a.s, args["s"])


def test_motion_gate_matches_moving_mask_with_unsorted_slow_times():
    # moving_mask takes a running maximum of the slow times; equal for monotonic stamps, and
    # the gate keeps the maximum too.
    gate = core.MotionGate(linear=1.0, angular=1.0, min_time=0.3)
    still, fast = np.zeros(3), np.array([2.0, 0.0, 0.0])
    assert gate.step(0.0, fast, still)            # fast from the start: last slow is -inf
    assert not gate.step(1.0, still, still)
    assert not gate.step(0.5, still, still)       # an older slow sample does not move it back
    assert not gate.step(1.2, fast, still)
    assert gate.step(1.3, still, fast)


def test_payload_covariance_matches_eq14():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(32, 32))
    kf = core.BiasPayloadKF(np.zeros(10), rng.normal(size=32), A @ A.T, np.ones(6), np.ones(6),
                            np.ones((6, 10)), np.zeros(10), np.ones(10))
    J = np.zeros((10, 32))
    J[:, 0:10] = J[:, 10:20] = np.eye(10)
    np.testing.assert_allclose(kf.theta_payload_cov(1), J @ kf.P @ J.T, rtol=1e-12)
    np.testing.assert_array_equal(kf.theta_payload_cov(0), kf.P[0:10, 0:10])
    np.testing.assert_allclose(kf.theta_payload(1), kf.x[0:10] + kf.x[10:20])


def test_estimator_without_calibration_matches_stored_reference():
    """The node's estimator (calibration.duration 0, noise values configured as in the reference)
    on the same fixture: wrench sign, stamp handling and phases add nothing to the core."""
    from ft_bias_payload_ros_estimator.config import Config, resolve_priors
    from ft_bias_payload_ros_estimator.estimator import Estimator
    from ft_bias_payload_ros_estimator.urdf_chain import Chain, RobotModel
    import synthetic as S

    inputs, setup, ref = fixture()
    assert setup["sign"] == -1 and not setup["x_init"].any() and not setup["theta0"].any()
    config = Config.from_params({
        "calibration.duration": 0.0,
        "gravity": setup["gravity"].tolist(),
        "joint_filter.jerk_psd": setup["jerk_psd"].tolist(),
        "joint_filter.position_sd": setup["meas_sd"][:, 0].tolist(),
        "joint_filter.velocity_sd": setup["meas_sd"][:, 1].tolist(),
        "sensor.noise_variance": setup["covSigmaw"].tolist(),
    })
    n = setup["screws"].shape[0]
    chain = Chain("base", "axia", tuple(f"j{i}" for i in range(n)), setup["screws"], setup["M"])
    model = RobotModel(S.fr3_axia_urdf())
    estimator = Estimator(config, chain, resolve_priors(config, model, "axia"),
                          type("Log", (), {"info": print, "warning": print})())

    joints, wrenches, holding = inputs["joints"], inputs["wrench_axia"], inputs["holding"]
    items = [(t, 0, row) for t, row in zip(joints[:, 0], joints)]
    items += [(t, 1, held) for t, held in holding]
    items += [(t, 2, row) for t, row in zip(wrenches[:, 0], wrenches)]
    items.sort(key=lambda item: (item[0], item[1]))
    x, sd, t_out, moving, gamma = [], [], [], [], []
    for t, kind, row in items:
        if kind == 0:
            estimator.joint_state(t, row[1:1 + n], row[1 + n:1 + 2 * n])
        elif kind == 1:
            estimator.grasp(row)
        else:
            out = estimator.wrench(t, row[1:7])
            if out is not None and t <= joints[-1, 0]:
                t_out.append(t)
                x.append(estimator.kf.x.copy())
                sd.append(estimator.kf.sd)
                moving.append(out.moving)
                gamma.append(out.held)
    assert np.array_equal(t_out, ref["t"])
    assert np.array_equal(gamma, ref["gamma"]) and np.array_equal(moving, ref["moving"])
    assert H.per_entry_error(np.array(x), ref["x"], ref["sd"]) <= TOL
    assert H.per_entry_error(np.array(sd), ref["sd"], ref["sd"]) <= TOL


def test_single_sample_kinematics_matches_batched():
    import synthetic as S
    chain = S.fr3_axia_chain()
    rng = np.random.default_rng(0)
    for _ in range(200):
        q, dq, ddq = rng.uniform(-3, 3, 7), rng.uniform(-2, 2, 7), rng.uniform(-10, 10, 7)
        batched = core.sensor_kinematics(chain.screws, chain.M, q[None], dq[None], ddq[None],
                                         S.GRAVITY)
        single = core.sensor_kinematics_single(chain.screws, chain.M, q, dq, ddq, S.GRAVITY)
        for a, b in zip(single, batched):
            np.testing.assert_allclose(a, b[0], rtol=1e-12, atol=1e-12)
