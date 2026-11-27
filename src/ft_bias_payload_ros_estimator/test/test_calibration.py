"""estimator: calibration, initialisation update, dropped samples, recalibration (no ROS)."""

import numpy as np
import pytest

import synthetic as S
from ft_bias_payload_ros_estimator import core
from ft_bias_payload_ros_estimator.config import Config, resolve_priors
from ft_bias_payload_ros_estimator.estimator import CALIBRATING, RUNNING, Estimator
from ft_bias_payload_ros_estimator.urdf_chain import RobotModel

RATE = 200.0
KNOWN_GRIPPER = {"gripper.mass": 1.3, "gripper.com": [0.0, 0.0, 0.05], "gripper.sd.mass": 0.01,
                 "gripper.sd.first_moment": 0.001, "gripper.sd.inertia": 0.005}


class Log:
    def __init__(self):
        self.info_lines, self.warnings = [], []

    def info(self, message):
        self.info_lines.append(message)

    def warning(self, message):
        self.warnings.append(message)


@pytest.fixture(scope="module")
def model():
    return RobotModel(S.fr3_axia_urdf())


def make(model, **params):
    config = Config.from_params({"calibration.duration": 2.0, **params})
    log = Log()
    estimator = Estimator(config, model.chain("axia"), resolve_priors(config, model, "axia"), log)
    return estimator, log


def feed(estimator, run, until=np.inf):
    outputs = []
    for t, kind, payload in S.messages(run):
        if t > until:
            break
        if kind == 0:
            estimator.joint_state(t, *payload)
        elif kind == 1:
            estimator.grasp(payload)
        else:
            out = estimator.wrench(t, payload)
            if out is not None:
                outputs.append((t, out))
    return outputs


def rest_D(model, q):
    chain = model.chain("axia")
    zero = np.zeros((1, 7))
    _, _, g, _, a, omega, alpha = core.sensor_kinematics(chain.screws, chain.M,
                                                         q.mean(axis=0)[None], zero, zero,
                                                         S.GRAVITY)
    return core.data_matrices(g, a, omega, alpha)[0]


def test_measured_noise_within_sampling_error(model):
    # Without drift, which would add to the variance over such a long window.
    run = S.simulate(np.random.default_rng(1), rest=20.0, motion=0.0, rate=RATE,
                     bias_rate=np.zeros(6))
    estimator, log = make(model, **{"calibration.duration": 19.0,
                                    "calibration.estimate_noise": True})
    feed(estimator, run)
    assert estimator.phase == RUNNING
    N = int(19.0 * RATE) + 1
    tolerance = 5 * np.sqrt(2 / (N - 1))         # relative sd of a sample variance, 5 sigma
    np.testing.assert_allclose(estimator.noise_variance, S.NOISE_VARIANCE, rtol=tolerance)
    np.testing.assert_allclose(estimator.position_sd**2, S.JOINT_SD[0] ** 2, rtol=tolerance)
    np.testing.assert_allclose(estimator.velocity_sd**2, S.JOINT_SD[1] ** 2, rtol=tolerance)
    assert any(line.startswith("RUNNING after calibrating on") for line in log.info_lines)
    assert not log.warnings


def test_noise_is_not_measured_by_default(model):
    run = S.simulate(np.random.default_rng(2), rest=3.0, motion=0.0, rate=RATE)
    estimator, log = make(model, **{"joint_filter.position_sd": 1e-4})
    feed(estimator, run)
    assert estimator.phase == RUNNING
    np.testing.assert_array_equal(estimator.position_sd, np.full(7, 1e-4))
    np.testing.assert_array_equal(estimator.velocity_sd, np.full(7, 2.5e-3))
    np.testing.assert_array_equal(estimator.kf.s, [0.09] * 3 + [9e-4] * 3)
    assert not any("measured" in line for line in log.info_lines)


def calibrated(model, seed, **params):
    run = S.simulate(np.random.default_rng(seed), rest=3.0, motion=0.0, rate=RATE)
    estimator, _ = make(model, **params)
    end = run.tw[0] + 2.0          # the window spans 2 s of wrench stamps
    feed(estimator, run, until=end)
    assert estimator.phase == RUNNING
    used = run.tw <= end
    return estimator, run, run.wrench[used], run.q[run.tj <= end]


def test_initialisation_reproduces_the_mean_wrench(model):
    estimator, run, W, q = calibrated(model, 3)
    kf = estimator.kf
    D = rest_D(model, q)
    mean = -W.mean(axis=0)                      # filter convention
    fitted = kf.bias + D @ kf.theta_gripper
    # The update leaves a residual of R S^-1 y, small since the priors are wide.
    np.testing.assert_allclose(fitted, mean, atol=0.05)
    # Unknown gripper: the split between b and delta is uncertain, so they are correlated.
    correlation = kf.P[20:26, 0:10] / np.outer(kf.sd[20:26], kf.sd[0:10])
    assert np.abs(correlation).max() > 0.9
    # phi untouched until a grasp.
    assert np.all(kf.x[10:20] == 0) and np.all(kf.P[10:20] == 0)


def test_initialisation_with_a_known_gripper_recovers_the_bias(model):
    estimator, run, W, q = calibrated(model, 4, **KNOWN_GRIPPER)
    bias_truth = run.bias[run.tw <= run.tw[0] + 2.0].mean(axis=0)
    error = estimator.kf.bias - bias_truth
    # Noise of the mean, plus the remaining prior uncertainty of the gripper (0.01 kg, 1 mm).
    np.testing.assert_allclose(error[:3], 0, atol=0.15)
    np.testing.assert_allclose(error[3:], 0, atol=0.01)


def test_a_moving_joint_restarts_the_window(model):
    run = S.simulate(np.random.default_rng(5), rest=5.0, motion=0.0, rate=RATE)
    k = int(1.0 * RATE)
    run.dq[k, 3] = 0.05                         # 1 s in, joint 4 jumps above max_joint_speed
    estimator, log = make(model)
    feed(estimator, run, until=run.tj[0] + 2.5)
    assert estimator.phase == CALIBRATING
    assert log.warnings == [
        "joint 'fr3_joint4' moves at 0.05 rad/s during calibration: restarting it"]
    feed_from = run.tj[0] + 2.5
    for t, kind, payload in S.messages(run):
        if t <= feed_from:
            continue
        if kind == 0:
            estimator.joint_state(t, *payload)
        elif kind == 2:
            estimator.wrench(t, payload)
        if estimator.phase == RUNNING:
            break
    # The window restarts at the first wrench after the fast sample, 1 s + half a period.
    assert t == pytest.approx(run.tw[k] + 2.0, abs=1e-9)


def test_samples_with_non_increasing_stamps_are_dropped(model):
    run = S.simulate(np.random.default_rng(6), rest=3.0, motion=2.0, rate=RATE)
    estimator, log = make(model)
    feed(estimator, run, until=run.tj[0] + 4.0)
    assert estimator.phase == RUNNING
    t_joint, t_wrench = estimator._last_tj, estimator._last_tw
    x_joint, x, P = estimator.jkf.x.copy(), estimator.kf.x.copy(), estimator.kf.P.copy()
    assert not estimator.joint_state(t_joint, np.ones(7), np.ones(7))
    assert not estimator.joint_state(t_joint - 1.0, np.ones(7), np.ones(7))
    assert estimator.wrench(t_wrench, np.full(6, 100.0)) is None
    np.testing.assert_array_equal(estimator.jkf.x, x_joint)
    np.testing.assert_array_equal(estimator.kf.x, x)
    np.testing.assert_array_equal(estimator.kf.P, P)
    assert estimator._last_tj == t_joint and estimator._last_tw == t_wrench
    # Warnings are throttled: one per stream.
    assert len(log.warnings) == 2 and all("dropped 1" in w for w in log.warnings)


def test_outputs_and_object_only_when_expected(model):
    run = S.simulate(np.random.default_rng(7), rest=3.0, motion=8.0, rate=RATE,
                     grasp=(5.0, 9.0))
    estimator, _ = make(model)
    outputs = feed(estimator, run)
    stamps = np.array([t for t, _ in outputs])
    # No output during calibration (2 s of wrench stamps from the first one).
    assert stamps[0] == pytest.approx(run.tw[0] + 2.0 + 1 / RATE, abs=1e-9)
    held = np.array([out.held for _, out in outputs])
    expected = (stamps >= run.grasps[0][0]) & (stamps < run.grasps[1][0])
    np.testing.assert_array_equal(held, expected)
    # Convergence: gripper and object mass, bias, and a near-zero external wrench.
    t, last = outputs[-1]
    assert last.gripper[0] == pytest.approx(1.3, abs=0.02)
    last_held = [out for _, out in outputs if out.held][-1]
    assert last_held.object[0] == pytest.approx(0.4, abs=0.02)
    i = np.searchsorted(run.tw, t)
    bias = -(run.wrench[i] - last.unbiased)
    np.testing.assert_allclose(bias[:3], run.bias[i, :3], atol=0.2)
    np.testing.assert_allclose(bias[3:], run.bias[i, 3:], atol=0.02)
    assert np.abs(last.external[:3]).max() < 0.5
    # The bias output is the measured wrench minus the unbiased one, with its covariance.
    np.testing.assert_allclose(last.bias, run.wrench[i] - last.unbiased, atol=1e-12)
    np.testing.assert_array_equal(last.bias, estimator.sign * estimator.kf.bias)
    np.testing.assert_array_equal(last.drift, estimator.sign * estimator.kf.drift)
    np.testing.assert_array_equal(last.bias_drift_cov, estimator.kf.P[20:32, 20:32])


def test_recalibrate_starts_over(model):
    run = S.simulate(np.random.default_rng(8), rest=3.0, motion=3.0, rate=RATE)
    estimator, log = make(model, **{"calibration.estimate_noise": True})
    feed(estimator, run)
    assert estimator.phase == RUNNING
    assert not np.allclose(estimator.noise_variance, [0.09] * 3 + [9e-4] * 3)
    estimator.reset()
    assert estimator.phase == CALIBRATING and estimator.kf is None and estimator.jkf is None
    np.testing.assert_array_equal(estimator.noise_variance, [0.09] * 3 + [9e-4] * 3)
    np.testing.assert_array_equal(estimator.position_sd, np.full(7, 2.5e-5))
    assert log.info_lines[-1].startswith("CALIBRATING for 2 s")


def test_object_held_at_the_end_of_calibration_is_reported(model):
    run = S.simulate(np.random.default_rng(9), rest=3.0, motion=0.0, rate=RATE)
    estimator, log = make(model)
    estimator.grasp(True)
    feed(estimator, run)
    assert log.warnings == ["an object is held at the end of calibration: its weight was "
                            "attributed to the gripper and the bias"]
