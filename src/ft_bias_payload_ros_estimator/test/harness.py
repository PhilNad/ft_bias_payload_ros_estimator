"""Shared by the tests that replay the stored synthetic run (data/synthetic_run.npz).

The fixture holds a short synthetic run (joints, wrench_axia, holding, in the layout of a
recorded inputs.npz), the configuration it was estimated with (setup_*), and the expected
outputs (ref_*): the 32 states and their sd, the motion gate and grasp state at the wrench
samples, and the joint filter's q, dq, ddq at the joint samples. The expected outputs were
computed with the offline implementation of the method; the fixture is frozen, so a change in
the filters' numbers shows up as a failure.

`run_streaming` feeds the core classes one message at a time in timestamp order, joints and
grasp events before wrenches on ties, as the node does.
"""

from pathlib import Path

import numpy as np

from ft_bias_payload_ros_estimator import core

FIXTURE = Path(__file__).resolve().parent / "data" / "synthetic_run.npz"

SETUP_KEYS = ["screws", "M", "jerk_psd", "meas_sd", "gravity", "sign", "theta0", "x_init",
              "P_init", "covQ", "covSigmaw", "covSigmad", "object_prior_mean", "object_prior_cov"]


def fixture_setup(data):
    return {k: data["setup_" + k] for k in SETUP_KEYS}


def run_streaming(inputs, setup):
    """The core classes fed message by message.

    Returns a dict: t, x, sd, moving, gamma (at the wrench samples kept) and tj, q, dq, ddq (at
    the joint samples).
    """
    joints, wrenches, holding = inputs["joints"], inputs["wrench_axia"], inputs["holding"]
    tj = joints[:, 0]
    n = setup["screws"].shape[0]

    # Messages in timestamp order; on ties, joints (0) and grasp events (1) before wrenches (2).
    times = np.concatenate([tj, holding[:, 0], wrenches[:, 0]])
    kinds = np.concatenate([np.zeros(len(tj)), np.ones(len(holding)), np.full(len(wrenches), 2)])
    index = np.concatenate([np.arange(len(tj)), np.arange(len(holding)), np.arange(len(wrenches))])
    order = np.lexsort((kinds, times))

    jkf = None
    prev_tj = None
    joint_out = np.empty((len(tj), 3, n))
    gamma = 0
    kf = core.BiasPayloadKF(
        setup["theta0"], np.r_[np.zeros(20), setup["x_init"]], setup["P_init"], setup["covQ"],
        setup["covSigmaw"], core.data_error_variances(setup["covSigmad"]),
        setup["object_prior_mean"], setup["object_prior_cov"])
    gate = core.MotionGate()
    held = 0
    prev_tw = None
    t_out, x_out, sd_out, moving_out, gamma_out = [], [], [], [], []

    for k in order:
        t, kind, i = times[k], kinds[k], index[k]
        if kind == 0:
            q_i, dq_i = joints[i, 1:1 + n], joints[i, 1 + n:1 + 2 * n]
            if jkf is None:
                jkf = core.JointKF(q_i, dq_i, setup["jerk_psd"], setup["meas_sd"])
                est = jkf.estimate
            else:
                est = jkf.step(t - prev_tj, q_i, dq_i)
            prev_tj = t
            joint_out[i] = np.stack(est)
        elif kind == 1:
            gamma = int(holding[i, 1])
        else:
            # Only the wrench samples within the span of the joint samples are kept.
            if jkf is None or t > tj[-1]:
                continue
            w = setup["sign"] * wrenches[i, 1:7]
            q_e, dq_e, ddq_e = jkf.estimate
            _, _, g, v, a, omega, alpha = core.sensor_kinematics(
                setup["screws"], setup["M"], q_e[None], dq_e[None], ddq_e[None],
                setup["gravity"])
            D = core.data_matrices(g, a, omega, alpha)[0]
            if prev_tw is not None:
                kf.predict(t - prev_tw)
            prev_tw = t
            if gamma and not held:
                kf.on_grasp()
            held = gamma
            moving = gate.step(t, v[0], omega[0])
            if moving:
                kf.update(w, D, held)
            t_out.append(t)
            x_out.append(kf.x.copy())
            sd_out.append(kf.sd)
            moving_out.append(moving)
            gamma_out.append(held)

    return dict(t=np.array(t_out), x=np.array(x_out), sd=np.array(sd_out),
                moving=np.array(moving_out), gamma=np.array(gamma_out),
                tj=tj, q=joint_out[:, 0], dq=joint_out[:, 1], ddq=joint_out[:, 2])


def per_entry_error(actual, ref, scale):
    """max over entries of |actual - ref| / max(|ref|, scale); 0/0 counts as 0."""
    bound = np.maximum(np.abs(ref), scale)
    diff = np.abs(actual - ref)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(diff == 0, 0.0, diff / bound)
    return float(np.max(ratio)) if ratio.size else 0.0


def joint_scales(setup, tj):
    """Per-entry scales for the joint outputs: the joint filter's own sd at each sample.

    P depends only on the sample times, so it is recomputed here by stepping the filter with
    zero measurements.
    """
    n = setup["screws"].shape[0]
    jkf = core.JointKF(np.zeros(n), np.zeros(n), setup["jerk_psd"], setup["meas_sd"])
    sd = np.empty((len(tj), 3, n))
    sd[0] = np.sqrt(np.diagonal(jkf.P, axis1=1, axis2=2)).T
    for i in range(1, len(tj)):
        jkf.step(tj[i] - tj[i - 1], np.zeros(n), np.zeros(n))
        sd[i] = np.sqrt(np.diagonal(jkf.P, axis1=1, axis2=2)).T
    return sd[:, 0], sd[:, 1], sd[:, 2]

