"""Synthetic runs with a known payload and a drifting bias, on an FR3 with an Axia80 link."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ft_bias_payload_ros_estimator import core
from ft_bias_payload_ros_estimator.urdf_chain import RobotModel

DATA = Path(__file__).resolve().parent / "data"

# The Axia80 mounted on the FR3 flange: 46.4 mm along the flange z axis, rotated by pi/2 about it.
AXIA_JOINT = """
  <link name="axia"/>
  <joint name="fr3_flange_to_axia" type="fixed">
    <parent link="fr3_link8"/><child link="axia"/>
    <origin xyz="0 0 0.0464" rpy="0 0 1.5707963267948966"/>
  </joint>
</robot>"""

GRAVITY = np.array([0.0, 0.0, -9.81])
Q_HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
GRIPPER = core.point_mass(1.3, [0.0, 0.0, 0.05])
OBJECT = core.point_mass(0.4, [0.01, -0.02, 0.15])
BIAS0 = np.array([-11.3, 0.2, 47.5, 0.05, -0.07, -0.08])
BIAS_RATE = np.array([0.6, -0.4, 0.5, 0.02, -0.01, 0.015]) / 60.0          # per s
NOISE_VARIANCE = np.array([2e-3, 2e-3, 3e-3, 1e-5, 1e-5, 1e-5])             # N², N²m²
JOINT_SD = (2e-5, 1e-3)                                                     # rad, rad/s
AMPLITUDE = np.array([0.4, 0.3, 0.4, 0.4, 0.8, 0.6, 1.0])                  # rad
FREQUENCY = np.array([0.11, 0.13, 0.17, 0.19, 0.23, 0.29, 0.31])            # Hz


def fr3_axia_urdf():
    return (DATA / "fr3.urdf").read_text().replace("</robot>", AXIA_JOINT)


def fr3_axia_chain():
    return RobotModel(fr3_axia_urdf()).chain("axia")


@dataclass
class Run:
    tj: np.ndarray          # joint stamps
    q: np.ndarray           # measured
    dq: np.ndarray
    tw: np.ndarray          # wrench stamps
    wrench: np.ndarray      # as published by an Axia80 (inverted_wrench: false)
    bias: np.ndarray        # true bias at tw, filter convention
    grasps: list            # (stamp, held)
    rest: float             # end of the initial rest


def simulate(rng, rest=2.0, motion=10.0, rate=200.0, grasp=None, t0=1000.0, bias_rate=BIAS_RATE):
    """`rest` s still, then `motion` s of smooth multi-joint motion. `grasp` = (start, end) in
    seconds from the beginning, or None."""
    chain = fr3_axia_chain()
    duration = rest + motion
    tj = np.arange(int(duration * rate)) / rate
    tw = tj + 0.5 / rate

    def truth(t):
        # Phase s advances at unit rate after `rest`, with a 1 s cosine ramp.
        u = np.clip(t - rest, 0.0, None)
        ramp = np.clip(u, 0.0, 1.0)
        ds = (1 - np.cos(np.pi * ramp)) / 2
        dds = np.where((u > 0) & (u < 1), np.pi / 2 * np.sin(np.pi * ramp), 0.0)
        s = np.where(u < 1, u / 2 - np.sin(np.pi * ramp) / (2 * np.pi), u - 0.5)
        w = 2 * np.pi * FREQUENCY
        arg = w * s[:, None]
        q = Q_HOME + AMPLITUDE * (1 - np.cos(arg))
        dq = AMPLITUDE * w * np.sin(arg) * ds[:, None]
        ddq = AMPLITUDE * (w**2 * np.cos(arg) * ds[:, None] ** 2
                           + w * np.sin(arg) * dds[:, None])
        return q, dq, ddq

    q, dq, _ = truth(tj)
    q_meas = q + rng.normal(0.0, JOINT_SD[0], q.shape)
    dq_meas = dq + rng.normal(0.0, JOINT_SD[1], dq.shape)

    qw, dqw, ddqw = truth(tw)
    _, _, g, _, a, omega, alpha = core.sensor_kinematics(chain.screws, chain.M, qw, dqw, ddqw,
                                                         GRAVITY)
    D = core.data_matrices(g, a, omega, alpha)
    held = np.zeros(tw.size, bool) if grasp is None else (tw >= grasp[0]) & (tw < grasp[1])
    theta = GRIPPER + held[:, None] * OBJECT
    bias = BIAS0 + bias_rate * tw[:, None]
    noise = rng.normal(0.0, 1.0, (tw.size, 6)) * np.sqrt(NOISE_VARIANCE)
    wrench = -(np.einsum("nij,nj->ni", D, theta) + bias + noise)
    grasps = [] if grasp is None else [(t0 + grasp[0], True), (t0 + grasp[1], False)]
    return Run(t0 + tj, q_meas, dq_meas, t0 + tw, wrench, bias, grasps, t0 + rest)


def messages(run):
    """(stamp, kind, payload) in stamp order; grasp events and joints before wrenches on ties."""
    items = [(t, 1, held) for t, held in run.grasps]
    items += [(t, 0, (q, dq)) for t, q, dq in zip(run.tj, run.q, run.dq)]
    items += [(t, 2, w) for t, w in zip(run.tw, run.wrench)]
    items.sort(key=lambda item: (item[0], item[1] != 1, item[1]))
    return items
