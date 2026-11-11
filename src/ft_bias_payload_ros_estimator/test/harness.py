"""Shared by test_core_equivalence.py and data/make_synthetic_run.py.

Two sides of the equivalence:

* the reference: the paper's `estimate.py`, run as a script (its `main()`, so the comparison
  covers its whole pipeline: span filter, sign, gripper prior, searchsorted pairing, events_at,
  moving_mask) plus its `filter_joints` for the joint outputs, which `main()` does not save;
* the streaming replay: the classes of `core.py` fed one message at a time in timestamp order,
  joints and grasp events before wrenches on ties, as the node will.

The "setup" dict holds every value both sides need (the paper's description_axia.yaml and
cuboid/payload_axia.yaml with --gripper-prior unknown), so the synthetic fixture can carry it
and the test runs without the paper repository.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from ft_bias_payload_ros_estimator import core

PAPER_CODE = Path(os.environ.get(
    "FT_BIAS_PAPER_CODE", "/home/Philippe/2024-nadeau-ft-bias-techreport/rap/code"))
RECORDED_RUN = Path(os.environ.get(
    "FT_BIAS_RUN",
    "/home/Philippe/ETS/Recherche/FT_Bias_Estimation/results-franka-axia/results/franka+axia/"
    "cuboid/cuboid_full_20261029-012633/inputs.npz"))
FIXTURE = Path(__file__).resolve().parent / "data" / "synthetic_run.npz"

SOURCE, OBJECT, GRIPPER_PRIOR = "axia", "cuboid", "unknown"
SETUP_KEYS = ["screws", "M", "jerk_psd", "meas_sd", "gravity", "sign", "theta0", "x_init",
              "P_init", "covQ", "covSigmaw", "covSigmad", "object_prior_mean", "object_prior_cov"]


def load_estimate():
    """The paper's estimate.py as a module, or None if the paper code is absent."""
    path = PAPER_CODE / "estimate.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("estimate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def paper_setup(E):
    """The setup estimate.py uses for --source axia, cuboid, --gripper-prior unknown."""
    src = E.SOURCES[SOURCE]
    screws, M, jerk_psd, meas_sd = E.load_description(E.CONFIG_DIR / src["description"])
    cfg = yaml.safe_load((E.CONFIG_DIR / OBJECT / src["payload"]).read_text())
    E.set_gripper_prior(cfg, GRIPPER_PRIOR, SOURCE)
    return dict(
        screws=screws, M=M, jerk_psd=jerk_psd, meas_sd=meas_sd,
        gravity=np.array(cfg["gravity"], dtype=float), sign=np.float64(src["sign"]),
        theta0=np.array(cfg["inertialParams"], dtype=float),
        x_init=np.array(cfg["xInit"], dtype=float),
        P_init=np.array(cfg["payloadCovInit"], dtype=float),
        covQ=np.array(cfg["covQ"], dtype=float),
        covSigmaw=np.array(cfg["covSigmaw"], dtype=float),
        covSigmad=np.array(cfg["covSigmad"], dtype=float),
        object_prior_mean=np.array(cfg["objectPriorMean"], dtype=float),
        object_prior_cov=np.array(cfg["objectPriorCov"], dtype=float),
    )


def fixture_setup(data):
    return {k: data["setup_" + k] for k in SETUP_KEYS}


def run_reference(E, inputs_path, out_path):
    """estimate.py's outputs for a run, and its joint filter's.

    Returns a dict: t, x, sd, moving, gamma (at the wrench samples) and tj, q, dq, ddq (at the
    joint samples).
    """
    subprocess.run(
        [sys.executable, str(Path(E.__file__)), str(inputs_path), "--source", SOURCE,
         "--object", OBJECT, "--gripper-prior", GRIPPER_PRIOR, "--out", str(out_path)],
        check=True, stdout=subprocess.DEVNULL)
    out = np.load(out_path, allow_pickle=True)
    inputs = np.load(inputs_path)
    setup = paper_setup(E)
    joints = inputs["joints"]
    n = setup["screws"].shape[0]
    q, dq, ddq = E.filter_joints(joints[:, 0], joints[:, 1:1 + n], joints[:, 1 + n:1 + 2 * n],
                                 setup["jerk_psd"], setup["meas_sd"])
    return dict(t=out["t"], x=out["x"], sd=out["x_sd"], moving=out["moving"],
                gamma=out["holding"], tj=joints[:, 0], q=q, dq=dq, ddq=ddq)


def run_streaming(inputs, setup):
    """The core classes fed message by message. Returns the same keys as run_reference."""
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
            # estimate.py keeps the wrench samples within the span of the joint samples.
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

    filter_joints returns no covariance, and P depends only on the sample times, so it is
    recomputed here by stepping the filter's covariance alone.
    """
    n = setup["screws"].shape[0]
    jkf = core.JointKF(np.zeros(n), np.zeros(n), setup["jerk_psd"], setup["meas_sd"])
    sd = np.empty((len(tj), 3, n))
    sd[0] = np.sqrt(np.diagonal(jkf.P, axis1=1, axis2=2)).T
    for i in range(1, len(tj)):
        jkf.step(tj[i] - tj[i - 1], np.zeros(n), np.zeros(n))
        sd[i] = np.sqrt(np.diagonal(jkf.P, axis1=1, axis2=2)).T
    return sd[:, 0], sd[:, 1], sd[:, 2]
