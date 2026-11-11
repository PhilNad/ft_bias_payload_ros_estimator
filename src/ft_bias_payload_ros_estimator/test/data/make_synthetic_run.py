#!/usr/bin/env python3
"""Generate synthetic_run.npz: a short synthetic run and estimate.py's outputs on it.

The fixture lets test_core_equivalence.py check the streaming core against the paper's
reference implementation without the paper repository (in CI). It holds:

  joints, wrench_axia, holding    inputs, with the keys and conventions of a recorded inputs.npz
  setup_*                         the reference's configuration (description_axia.yaml and
                                  cuboid/payload_axia.yaml with --gripper-prior unknown)
  ref_*                           estimate.py's outputs: x, sd, moving, gamma, t at the wrench
                                  samples; q, dq, ddq at the joint samples

The run (3 s, joints and wrench at about 250 Hz with jitter) covers: a wrench sample before the
first joint sample and one after the last (both dropped), stamp ties between wrench and joint
samples, rest (gate closed), motion (gate opening after 0.3 s), a pause (gate closing), a
grasp while moving and a release. The wrench is D theta + b with a drifting bias and noise,
from the exact kinematics; values only need to be plausible, since the test checks equivalence,
not accuracy.

Regenerate (needs the paper code, see harness.PAPER_CODE) from the package directory:
    pixi run python test/data/make_synthetic_run.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent), str(HERE.parent)]

import harness as H  # noqa: E402
from ft_bias_payload_ros_estimator import core  # noqa: E402

RATE = 250.0                                    # Hz, nominal joint and wrench rates
DURATION = 3.0                                  # s
T0 = 1.8e9                                      # s, host-time-like stamps as the recorded runs
Q_HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
AMPLITUDE = np.array([0.08, 0.06, 0.06, 0.08, 0.1, 0.08, 0.1])      # rad
FREQUENCY = np.array([0.4, 0.5, 0.45, 0.55, 0.6, 0.5, 0.65])        # Hz
MOTION = [(0.3, 1.3), (1.8, 3.0)]                # s, segments in which the arm moves
GRASP, RELEASE = 0.9, 2.6                       # s
GRIPPER = core.point_mass(1.3, [0.0, 0.0, 0.05])
OBJECT = core.point_mass(0.4, [0.01, -0.02, 0.15])
BIAS0 = np.array([-11.3, 0.2, 47.5, 0.05, -0.07, -0.08])
BIAS_RATE = np.array([0.6, -0.4, 0.5, 0.02, -0.01, 0.015]) / 60.0  # per s


def motion_phase(t):
    """Phase that advances at unit rate inside MOTION, with 0.2 s ramps; and its rates."""
    fine = np.linspace(0.0, DURATION, 200001)
    rate = np.zeros_like(fine)
    for a, b in MOTION:
        rate = np.maximum(rate, np.clip(np.minimum(fine - a, b - fine) / 0.2, 0.0, 1.0))
    phase = np.concatenate([[0.0], np.cumsum((rate[1:] + rate[:-1]) / 2 * np.diff(fine))])
    drate = np.gradient(rate, fine)
    return np.interp(t, fine, phase), np.interp(t, fine, rate), np.interp(t, fine, drate)


def joint_truth(t):
    s, ds, dds = motion_phase(t)
    w = 2 * np.pi * FREQUENCY
    arg = w * s[:, None]
    q = Q_HOME + AMPLITUDE * (1 - np.cos(arg))
    dq = AMPLITUDE * w * np.sin(arg) * ds[:, None]
    ddq = AMPLITUDE * (w**2 * np.cos(arg) * ds[:, None] ** 2 + w * np.sin(arg) * dds[:, None])
    return q, dq, ddq


def main():
    E = H.load_estimate()
    if E is None:
        sys.exit(f"estimate.py not found under {H.PAPER_CODE} (set FT_BIAS_PAPER_CODE)")
    setup = H.paper_setup(E)
    rng = np.random.default_rng(20261111)
    n = 7

    # Joint stamps: nominal period with jitter; wrench stamps likewise, some copied from the
    # joint stamps (ties), one before the first joint sample and one after the last.
    k = np.arange(int(DURATION * RATE))
    tj = k / RATE + rng.uniform(-2e-4, 2e-4, k.size)
    tj[0] = 0.0
    tw = (k + 0.5) / RATE + rng.uniform(-4e-4, 4e-4, k.size)
    ties = rng.choice(np.arange(5, k.size - 5), 40, replace=False)
    tw[ties] = tj[ties]
    tw = np.sort(np.r_[-1e-3, tw[tw < tj[-1]], tj[-1] + 1e-3])

    q, dq, _ = joint_truth(tj)
    q_meas = q + rng.normal(0.0, 1.0, q.shape) * setup["meas_sd"][:, 0]
    dq_meas = dq + rng.normal(0.0, 1.0, dq.shape) * setup["meas_sd"][:, 1]

    qw, dqw, ddqw = joint_truth(np.clip(tw, 0.0, DURATION))
    _, _, g, _, a, omega, alpha = core.sensor_kinematics(setup["screws"], setup["M"], qw, dqw,
                                                         ddqw, setup["gravity"])
    D = core.data_matrices(g, a, omega, alpha)
    held = (tw >= GRASP) & (tw < RELEASE)
    theta = GRIPPER + held[:, None] * OBJECT
    bias = BIAS0 + BIAS_RATE * (tw - tw[0])[:, None]
    noise = rng.normal(0.0, 1.0, (tw.size, 6)) * np.sqrt(setup["covSigmaw"])
    wrench = np.einsum("nij,nj->ni", D, theta) + bias + noise

    inputs = dict(
        joints=np.column_stack([T0 + tj, q_meas, dq_meas]),
        wrench_axia=np.column_stack([T0 + tw, wrench / setup["sign"]]),
        holding=np.array([[T0 + GRASP, 1.0], [T0 + RELEASE, 0.0]]),
    )
    with tempfile.TemporaryDirectory() as tmp:
        inputs_path = Path(tmp) / "inputs.npz"
        np.savez(inputs_path, **inputs)
        ref = H.run_reference(E, inputs_path, Path(tmp) / "ref.npz")

    np.savez_compressed(
        H.FIXTURE, **inputs,
        **{"setup_" + key: setup[key] for key in H.SETUP_KEYS},
        **{"ref_" + key: ref[key] for key in ("t", "x", "sd", "moving", "gamma", "q", "dq", "ddq")})
    print(f"wrote {H.FIXTURE} ({H.FIXTURE.stat().st_size / 1024:.0f} KiB): {len(tj)} joint, "
          f"{len(tw)} wrench samples ({len(ref['t'])} kept), {int(ref['moving'].sum())} moving, "
          f"{int(ref['gamma'].sum())} held")


if __name__ == "__main__":
    main()
