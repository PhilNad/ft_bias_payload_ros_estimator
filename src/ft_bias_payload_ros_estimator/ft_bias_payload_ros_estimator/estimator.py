"""
`Estimator` is fed time-stamped samples in arrival order (`joint_state`, `wrench`, `grasp`) and returns the outputs of each wrench sample once running.

Calibration phase (optional): the robot is assumed still, with nothing held and no contact. Samples are gathered for `calibration.duration` seconds of wrench stamps; the window restarts if a joint moves faster than `calibration.max_joint_speed`. At the end, the bias filter is initialised with one update on the mean wrench, which splits it between the bias and the gripper parameters according to their priors. With `calibration.estimate_noise`, the joint and wrench noise levels are also measured on the window and replace the configured ones.
"""

from dataclasses import dataclass

import numpy as np

from . import core
from .config import initial_covariance

CALIBRATING = "CALIBRATING"
RUNNING = "RUNNING"

DROP_WARNING_PERIOD = 5.0   # s of stamps between two warnings about dropped samples


@dataclass(frozen=True)
class Output:
    """The estimates after a wrench sample. Wrenches use the convention of the input wrench."""

    unbiased: np.ndarray        # (6,) measured wrench minus the bias
    external: np.ndarray        # (6,) minus the payload's wrench as well
    held: bool                  # an object is held
    gripper: np.ndarray         # (10,) theta of the gripper, sensor frame
    gripper_cov: np.ndarray     # (10, 10)
    object: np.ndarray          # (10,) theta of the object (meaningful while held)
    object_cov: np.ndarray      # (10, 10)
    bias: np.ndarray            # (6,) measured wrench minus the unbiased one
    drift: np.ndarray           # (6,) rate of change of the bias, per second
    bias_drift_cov: np.ndarray  # (12, 12) covariance of [bias, drift]
    moving: bool                # the filter was corrected with this sample


class Estimator:
    """Calibration and filtering for one robot chain.

    `config` is a `config.Config`, `chain` a `urdf_chain.Chain`, `priors` a `config.Priors` in
    the chain's sensor frame. `logger` has `info(str)` and `warning(str)` methods (an rclpy
    logger, or a stand-in in tests).
    """

    def __init__(self, config, chain, priors, logger):
        self.config, self.chain, self.priors, self._log = config, chain, priors, logger
        self.n = len(chain.joint_names)
        self.jerk_psd = config.jerk_psd_per_joint(self.n)
        self.Qb, _ = config.drift()
        self.V = config.data_error_matrix()
        self.P0 = initial_covariance(config, priors)
        self.sign = config.wrench_sign
        self.gamma = False          # latest grasp state received
        self._last_warning = {}
        self.reset()

    # Inputs ----------------------------------------------------------------------------------

    def reset(self):
        """Restart from calibration (or, without calibration, from the configured state)."""
        self.jkf = self.kf = self.gate = None
        self.held = False
        self._last_tj = self._last_tw = None
        self._dropped = {"joint": 0, "wrench": 0}
        self.position_sd, self.velocity_sd = self.config.joint_sd(self.n)
        self.noise_variance = self.config.noise_variance
        if self.config.calibration_duration > 0:
            self._restart_window()
            self.phase = CALIBRATING
            self._log.info(f"CALIBRATING for {self.config.calibration_duration:g} s: keep the "
                           "robot still, with nothing held and no contact on the sensor")
        else:
            self.kf = self._bias_filter(self.noise_variance)
            self.gate = core.MotionGate(*self.config.motion_gate)
            self.phase = RUNNING
            self._log.info("RUNNING (no calibration)")

    def grasp(self, held):
        """The grasp state; a rising edge starts a new object at the next wrench sample."""
        self.gamma = bool(held)

    def joint_state(self, t, q, dq):
        """A joint sample, in chain order. Returns False if it was dropped (stamp not after the
        previous one)."""
        if self._last_tj is not None and t <= self._last_tj:
            self._drop("joint", t)
            return False
        dt = None if self._last_tj is None else t - self._last_tj
        self._last_tj = t
        q, dq = np.asarray(q, dtype=float), np.asarray(dq, dtype=float)
        if self.phase == CALIBRATING:
            fastest = int(np.argmax(np.abs(dq)))
            if abs(dq[fastest]) > self.config.max_joint_speed:
                if self._window_w or self._window_q:
                    self._log.warning(
                        f"joint '{self.chain.joint_names[fastest]}' moves at "
                        f"{abs(dq[fastest]):.3g} rad/s during calibration: restarting it")
                self._restart_window()
                return True
            self._window_q.append(q)
            self._window_dq.append(dq)
        elif self.jkf is None:
            sd = np.column_stack([self.position_sd, self.velocity_sd])
            self.jkf = core.JointKF(q, dq, self.jerk_psd, sd)
        else:
            self.jkf.step(dt, q, dq)
        return True

    def wrench(self, t, wrench):
        """A wrench sample [force, torque] as published. Returns an `Output` once running and a
        joint estimate exists, else None."""
        if self._last_tw is not None and t <= self._last_tw:
            self._drop("wrench", t)
            return None
        w = self.sign * np.asarray(wrench, dtype=float)
        if self.phase == CALIBRATING:
            self._last_tw = t
            if self._window_start is None:
                self._window_start = t
            self._window_w.append(w)
            if (t - self._window_start >= self.config.calibration_duration
                    and len(self._window_w) >= 2 and len(self._window_q) >= 2):
                self._finish_calibration(t)
            return None
        if self.jkf is None:
            return None

        q, dq, ddq = self.jkf.estimate
        _, _, g, v, a, omega, alpha = core.sensor_kinematics_single(
            self.chain.screws, self.chain.M, q, dq, ddq, self.config.gravity)
        D = core.data_matrices(g[None], a[None], omega[None], alpha[None])[0]
        kf = self.kf
        if self._last_tw is not None:
            kf.predict(t - self._last_tw)
        self._last_tw = t
        if self.gamma and not self.held:
            kf.on_grasp()
        self.held = self.gamma
        moving = self.gate.step(t, v, omega)
        if moving:
            kf.update(w, D, self.held)
        return Output(
            unbiased=self.sign * kf.unbiased_wrench(w),
            external=self.sign * kf.external_wrench(w, D, self.held),
            held=self.held,
            gripper=kf.theta_gripper, gripper_cov=kf.theta_gripper_cov,
            object=kf.theta_object, object_cov=kf.theta_object_cov,
            bias=self.sign * kf.bias, drift=self.sign * kf.drift,
            bias_drift_cov=kf.bias_drift_cov,
            moving=moving)

    # Internals -------------------------------------------------------------------------------

    def _bias_filter(self, noise_variance):
        p = self.priors
        return core.BiasPayloadKF(p.theta0, np.zeros(32), self.P0, self.Qb, noise_variance,
                                  self.V, p.object_mean, p.object_variance)

    def _restart_window(self):
        self._window_start = None
        self._window_q, self._window_dq, self._window_w = [], [], []

    def _finish_calibration(self, t):
        q, dq = np.array(self._window_q), np.array(self._window_dq)
        W = np.array(self._window_w)
        N = len(W)
        measured = ""
        if self.config.estimate_noise:
            variance = np.maximum(q.var(axis=0, ddof=1), self.config.min_position_variance)
            self.position_sd = np.sqrt(variance)
            self.velocity_sd = dq.std(axis=0, ddof=1)
            self.noise_variance = W.var(axis=0, ddof=1)
            measured = (f"; measured joint position sd {_short(self.position_sd)} rad, joint "
                        f"velocity sd {_short(self.velocity_sd)} rad/s, sensor noise variance "
                        f"{_short(self.noise_variance)}")

        sd = np.column_stack([self.position_sd, self.velocity_sd])
        self.jkf = core.JointKF(q[-1], dq[-1], self.jerk_psd, sd)
        self.kf = self._bias_filter(self.noise_variance)
        # One update with the mean of the N resting samples (noise variance s / N), at the mean
        # resting configuration.
        rest = q.mean(axis=0)[None]
        zero = np.zeros_like(rest)
        _, _, g, _, a, omega, alpha = core.sensor_kinematics(
            self.chain.screws, self.chain.M, rest, zero, zero, self.config.gravity)
        D = core.data_matrices(g, a, omega, alpha)[0]
        self.kf.update(W.mean(axis=0), D, 0, s=self.noise_variance / N)
        self.gate = core.MotionGate(*self.config.motion_gate)
        self._last_tw = None
        self.held = False
        self.phase = RUNNING
        self._log.info(
            f"RUNNING after calibrating on {N} wrench and {len(q)} joint samples over "
            f"{t - self._window_start:.2f} s"
            + measured
            + f"; initial bias {_short(self.sign * self.kf.bias)} (input convention)")
        if self.gamma:
            self._log.warning("an object is held at the end of calibration: its weight was "
                              "attributed to the gripper and the bias")

    def _drop(self, stream, t):
        self._dropped[stream] += 1
        last = self._last_warning.get(stream)
        if last is None or not last - DROP_WARNING_PERIOD < t < last + DROP_WARNING_PERIOD:
            self._last_warning[stream] = t
            self._log.warning(f"dropped {self._dropped[stream]} {stream} sample(s) whose stamp "
                              "is not after the previous one")
            self._dropped[stream] = 0


def _short(values):
    return np.array2string(np.asarray(values), precision=3, separator=", ",
                           max_line_width=1000)
