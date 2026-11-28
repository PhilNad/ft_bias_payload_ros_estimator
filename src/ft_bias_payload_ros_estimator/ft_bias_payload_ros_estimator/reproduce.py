#!/usr/bin/env python3
"""Reproduce Table I of the paper from the rosbags of its recorded runs.

    python3 src/ft_bias_payload_ros_estimator/ft_bias_payload_ros_estimator/reproduce.py [BAGS]
        [--jobs N] [--csv FILE]

`BAGS` is the folder holding the six bags (default: data/bags). Every row of Table I but the
simulated one is computed: each bag is read once, and its messages are fed, in the order of
their time in the bag, to the estimator of the node (`estimator.Estimator`, what the node's
callbacks call) with the parameter file of the experiment (config/experiments/*.yaml). No
message is dropped and nothing depends on timing, so the numbers are the same on every run.

Rows (parameter file, wrench topic):

    ATI Axia80-M8     Known theta_0   axia_known.yaml     /axia/wrench
                      Normal          axia_normal.yaml    /axia/wrench
                      No D-hat        axia_normal.yaml    /axia/wrench, without the joint filter
    Robotiq FT 300-S  Normal          ft300.yaml          /ft300/wrench
    FR3 Estimate      Normal          fr3_estimate.yaml   /fr3/wrench (in the axia80 bags)

Columns, each the mean over the three blocks +- the sample sd across them:

    Gripper, Object   e_m and e_c: errors of the mass and of the centre of mass (relative to the
                      bounding box) at the last sample with the block held.
    Constant and      The bag is replayed twice more with a known bias drift added to the
    exponential       measured wrench. e_b: relative RMS error of the response of the bias
    drift             estimate (injected replay minus plain replay) against the injected bias;
                      e_b': relative RMS error of the drift-rate estimate against the injected
                      rate plus the sensor's own drift. Both over the samples with the block
                      held.

"No D-hat" is an ablation of the paper, not a setting of the node: the joint positions and
velocities are used as measured, with accelerations from one backward difference (`RawJoints`).

The script needs the ROS 2 Python packages to read the bags (rosbag2_py, rclpy and the message
packages); the estimator is imported from this repository's sources.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")   # the filters are small: one thread per replay is fastest

import argparse
import csv
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]   # src/ft_bias_payload_ros_estimator
REPO = PACKAGE.parents[1]
sys.path.insert(0, str(PACKAGE))

from ft_bias_payload_ros_estimator import core  # noqa: E402
from ft_bias_payload_ros_estimator.config import (  # noqa: E402
    Config, load_param_file, resolve_priors)
from ft_bias_payload_ros_estimator.estimator import Estimator  # noqa: E402
from ft_bias_payload_ros_estimator.urdf_chain import RobotModel  # noqa: E402

CONFIG = PACKAGE / "config" / "experiments"
FLANGE = "fr3_link8"
BLOCKS = ["cuboid", "l_block", "tee_block"]

# The rows of Table I: label, experiment, bags, parameter file, kinematics, injected-drift columns,
# and the references the errors are taken against.
ROWS = [
    dict(key="axia_known", sensor="ATI Axia80-M8", experiment="Known theta_0", bags="axia80",
         config="axia_known.yaml", kinematics="filter", inject=True, reference="axia"),
    dict(key="axia_normal", sensor="", experiment="Normal", bags="axia80",
         config="axia_normal.yaml", kinematics="filter", inject=True, reference="axia"),
    dict(key="axia_raw", sensor="", experiment="No D-hat", bags="axia80",
         config="axia_normal.yaml", kinematics="raw", inject=True, reference="axia"),
    dict(key="ft300_normal", sensor="Robotiq FT 300-S", experiment="Normal", bags="ft300",
         config="ft300.yaml", kinematics="filter", inject=True, reference="ft300"),
    dict(key="fr3_normal", sensor="FR3 Estimate", experiment="Normal", bags="axia80",
         config="fr3_estimate.yaml", kinematics="filter", inject=False, reference="fr3"),
]
INJECTIONS = ["constant", "exponential"]

# References, from the paper's results.py -------------------------------------------------------
# Gripper: mass (kg), CoM in the flange frame (m), bounding box in flange axes (m). The Axia and
# the FT 300-S see the 2F-85 and its coupling (a different one on the FT 300-S); the FR3's
# estimate sees the Axia as well.
GRIPPER = {"axia": (1.300, (0.0, 0.0, 0.0972), (0.075, 0.075, 0.160)),
           "ft300": (0.925, (0.0, 0.0, 0.092), (0.075, 0.075, 0.160)),
           "fr3": (1.688, (0.0, 0.0, 0.0784), (0.080, 0.080, 0.160 + 0.0464))}
# Blocks: measured mass (kg), mesh axes in flange axes before the grasp yaw, bounding box of the
# mesh (m).
OBJECTS = {"cuboid": (0.1623, [[1, 0, 0], [0, 0, 1], [0, -1, 0]], (0.0508, 0.1524, 0.0508)),
           "l_block": (0.2471, [[-1, 0, 0], [0, 1, 0], [0, 0, -1]], (0.0508, 0.1016, 0.1524)),
           "tee_block": (0.1871, [[0, 1, 0], [1, 0, 0], [0, 0, -1]], (0.1016, 0.0508, 0.1016))}
GRASP_YAW = np.radians(-46.5)   # of the blocks about the flange z axis
# Measured CoM of each block in the flange frame (m); the two sensors differ in length.
OBJECT_COM = {
    "axia": {"cuboid": (0.0, 0.0, 0.2636), "l_block": (-0.009, -0.009, 0.276),
             "tee_block": (0.0, 0.0, 0.2385)},
    "ft300": {"cuboid": (0.0, 0.0, 0.2408), "l_block": (-0.0092, -0.0088, 0.2535),
              "tee_block": (0.0, 0.0, 0.2167)},
}
OBJECT_COM["fr3"] = OBJECT_COM["axia"]
# The sensors' own drift while the arm moves (N/min, N m/min), measured on separate runs: the
# truth under the injected drift.
NATIVE_DRIFT = {"axia": (0.0, 0.0, -0.149, 0.0, 0.0, 0.0),
                "ft300": (0.0085, 0.0004, -0.0114, -7.8e-5, -1.3e-4, -8.3e-5)}

# Injected drift, as in the paper's estimate.py: initial rate (N/min, N m/min), its sign and share
# per axis, and the time constant of the exponential profile (s).
INJECT_RATE = (0.6, 0.024)
INJECT_PATTERN = ((1.0, -0.75, 1.0), (1.0, -0.75, 0.5))
INJECT_TAU = 120.0
JOINT_PERIOD = 1e-3   # s, the FR3's joint sampling period (for "No D-hat")

# Table I as printed in the paper, to compare with.
PAPER = {
    "axia_known": ["2.0 ± 0.1", "2.0 ± 0.5", "5.7 ± 1.2", "8.2 ± 6.8",
                   "0.4 ± 0.1", "66.5 ± 8.9", "1.2 ± 0.3", "169.5 ± 11.2"],
    "axia_normal": ["2.0 ± 0.1", "2.0 ± 0.5", "5.7 ± 1.2", "8.1 ± 6.8",
                    "0.4 ± 0.1", "66.9 ± 8.9", "1.1 ± 0.3", "170.5 ± 10.9"],
    "axia_raw": ["17.4 ± 0.4", "5.6 ± 0.1", "32.3 ± 3.2", "29.7 ± 11.0",
                 "0.3 ± 0.1", "210.7 ± 4.6", "1.2 ± 0.3", "537.8 ± 115.6"],
    "ft300_normal": ["13.8 ± 0.3", "8.2 ± 0.2", "56.0 ± 1.8", "32.6 ± 0.7",
                     "9.3 ± 1.0", "138.2 ± 22.4", "5.8 ± 0.9", "311.0 ± 39.5"],
    "fr3_normal": ["18.6 ± 1.2", "3.5 ± 0.7", "71.9 ± 25.7", "78.7 ± 24.1",
                   "--", "--", "--", "--"],
}
COLUMNS = ["gripper_e_m", "gripper_e_c", "object_e_m", "object_e_c",
           "constant_e_b", "constant_e_bdot", "exponential_e_b", "exponential_e_bdot"]


# Bags ----------------------------------------------------------------------------------------

def seconds(ns):
    """Nanoseconds as the node reads a stamp: sec + 1e-9 nanosec."""
    return ns // 1_000_000_000 + (ns % 1_000_000_000) * 1e-9


def read_bag(path):
    """The messages of a bag as arrays.

    Returns a dict: `urdf`; `joint_names`, `tj`, `q`, `dq` (joint states, header stamps);
    `wrench`, a dict topic -> (stamps, wrenches (N, 6), frame_id); `grasp`, a dict topic ->
    (N, 2) of [time in the bag, value].
    """
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path)), rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {topic.name: topic.type for topic in reader.get_all_topics_and_types()}
    classes = {name: get_message(kind) for name, kind in types.items()}
    raw = {name: [] for name in types}
    read_next = getattr(reader, "read_next_ext", reader.read_next)   # read_next: older distros
    while reader.has_next():
        topic, data, t = read_next()[:3]
        raw[topic].append((t, deserialize_message(data, classes[topic])))

    stamp = lambda msg: seconds(msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec)
    bag = dict(wrench={}, grasp={})
    for topic, messages in raw.items():
        kind = types[topic]
        if kind == "std_msgs/msg/String":
            bag["urdf"] = messages[-1][1].data
        elif kind == "sensor_msgs/msg/JointState":
            names = list(messages[0][1].name)
            if any(list(msg.name) != names for _, msg in messages):
                raise SystemExit(f"{path}: the joint names of {topic} change between messages")
            bag["joint_names"] = names
            bag["tj"] = np.array([stamp(msg) for _, msg in messages])
            bag["q"] = np.array([msg.position for _, msg in messages])
            bag["dq"] = np.array([msg.velocity for _, msg in messages])
        elif kind == "geometry_msgs/msg/WrenchStamped":
            values = np.array([[m.wrench.force.x, m.wrench.force.y, m.wrench.force.z,
                                m.wrench.torque.x, m.wrench.torque.y, m.wrench.torque.z]
                               for _, m in messages])
            bag["wrench"][topic] = (np.array([stamp(m) for _, m in messages]), values,
                                    messages[0][1].header.frame_id)
        elif kind == "std_msgs/msg/Bool":
            bag["grasp"][topic] = np.array([[seconds(t), float(m.data)] for t, m in messages])
    return bag


_BAGS = {}   # read once in the parent process; the workers inherit it (fork) or read their own


def bag_of(path):
    if path not in _BAGS:
        _BAGS[path] = read_bag(path)
    return _BAGS[path]


# Replays -------------------------------------------------------------------------------------

class Log:
    """The estimator's logger: warnings are kept, to report dropped samples."""

    def __init__(self):
        self.warnings = []

    def info(self, message):
        pass

    def warning(self, message):
        self.warnings.append(message)


class RawJoints:
    """Stand-in for the joint filter in the "No D-hat" ablation.

    The measured q and dq as they are, and ddq from one backward difference of dq over the
    sample period (the stamp difference rounded to a whole number of JOINT_PERIOD).
    """

    def __init__(self):
        self.estimate = None

    def step(self, dt, q, dq):
        if self.estimate is None:
            ddq = np.zeros_like(dq)
        else:
            ddq = (dq - self.estimate[1]) / (max(1, round(dt / JOINT_PERIOD)) * JOINT_PERIOD)
        self.estimate = (q, dq, ddq)
        return self.estimate


def injected_bias(profile, t):
    """Injected bias b(t) and its rate, (N, 6), at the times t since the first wrench sample.

    constant: b = r t. exponential: b = r tau (1 - exp(-t / tau)), whose rate r exp(-t / tau)
    starts at r.
    """
    r = np.r_[INJECT_RATE[0] * np.array(INJECT_PATTERN[0]),
              INJECT_RATE[1] * np.array(INJECT_PATTERN[1])] / 60.0
    t = np.asarray(t, dtype=float)[:, None]
    if profile == "constant":
        return r * t, np.broadcast_to(r, (len(t), 6)).copy()
    decay = np.exp(-t / INJECT_TAU)
    return r * INJECT_TAU * (1.0 - decay), r * decay


def replay(bag_path, config_path, kinematics="filter", inject=None):
    """One bag through the estimator, as the node would run it.

    Returns the estimates needed for the table, with the bias and its rate in the convention
    of the paper (wrench = payload wrench + bias, after the sign of `inverted_wrench`):
    `gripper`, `object` (theta at the last sample with the block held), `flange_T_sensor`, and
    over the samples with the block held `t`, `bias`, `drift`, `bias_injected`,
    `drift_injected`.
    """
    bag = bag_of(bag_path)
    config = Config.from_params(load_param_file(config_path))
    model = RobotModel(bag["urdf"])
    tw, wrench, frame_id = bag["wrench"][config.topics["wrench"]]
    sensor_frame = config.sensor_frame or frame_id
    chain = model.chain(sensor_frame, config.base_frame or None)
    log = Log()
    estimator = Estimator(config, chain, resolve_priors(config, model, sensor_frame), log)
    if kinematics == "raw":
        estimator.jkf = RawJoints()
    sign = config.wrench_sign

    order = [bag["joint_names"].index(name) for name in chain.joint_names]
    tj, q, dq = bag["tj"], bag["q"][:, order], bag["dq"][:, order]
    grasp = bag["grasp"][config.topics["grasped"]]
    # As in the paper, only the wrench samples within the span of the joint samples.
    keep = (tw >= tj[0]) & (tw <= tj[-1])
    tw, wrench = tw[keep], wrench[keep]
    if inject:
        # The paper adds the bias to the wrench after its sign; the node applies the sign itself.
        bias_injected, drift_injected = injected_bias(inject, tw - tw[0])
        wrench = wrench + sign * bias_injected
    else:
        bias_injected = drift_injected = np.zeros_like(wrench)

    # Messages in time order; at equal times, joint states and grasp events before wrenches.
    times = np.concatenate([tj, grasp[:, 0], tw])
    kinds = np.concatenate([np.zeros(len(tj)), np.ones(len(grasp)), np.full(len(tw), 2)])
    index = np.concatenate([np.arange(len(tj)), np.arange(len(grasp)), np.arange(len(tw))])
    held = np.zeros(len(tw), dtype=bool)
    bias, drift = np.full((len(tw), 6), np.nan), np.full((len(tw), 6), np.nan)
    last = None
    for k in np.lexsort((kinds, times)):
        t, kind, i = times[k], kinds[k], index[k]
        if kind == 0:
            estimator.joint_state(t, q[i], dq[i])
        elif kind == 1:
            estimator.grasp(bool(grasp[i, 1]))
        else:
            out = estimator.wrench(t, wrench[i])
            if out is None:
                continue
            bias[i], drift[i] = sign * out.bias, sign * out.drift
            held[i] = out.held
            if out.held:
                last = out
    if log.warnings:
        raise SystemExit(f"{bag_path}: {log.warnings[0]}")
    if last is None:
        raise SystemExit(f"{bag_path}: the block is never held")
    window = slice(np.flatnonzero(held)[0], np.flatnonzero(held)[-1] + 1)
    return dict(gripper=last.gripper, object=last.object,
                flange_T_sensor=model.fixed_transform(FLANGE, sensor_frame),
                t=tw[window], bias=bias[window], drift=drift[window],
                bias_injected=bias_injected[window], drift_injected=drift_injected[window])


def run_case(case):
    key, block, injection, bag_path, config_path, kinematics = case
    start = time.monotonic()
    result = replay(bag_path, config_path, kinematics, injection)
    return key, block, injection, result, time.monotonic() - start


# Errors --------------------------------------------------------------------------------------

def mass_com_flange(theta, flange_T_sensor):
    mass, com, _ = (x[0] for x in core.mass_com_inertia(np.asarray(theta)[None]))
    return mass, flange_T_sensor[:3, :3] @ com + flange_T_sensor[:3, 3]


def payload_errors(row, block, result):
    """e_m and e_c (%) of the gripper and the block at the last sample with the block held."""
    T = result["flange_T_sensor"]
    mass, com = mass_com_flange(result["gripper"], T)
    ref_mass, ref_com, box = GRIPPER[row["reference"]]
    errors = dict(gripper_mass_g=1e3 * mass,
                  gripper_e_m=abs(mass - ref_mass) / ref_mass * 100,
                  gripper_e_c=float(np.mean(np.abs(com - ref_com) / box) * 100))
    mass, com = mass_com_flange(result["object"], T)
    ref_mass, axes, box = OBJECTS[block]
    c, s = np.cos(GRASP_YAW), np.sin(GRASP_YAW)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array(axes, dtype=float)
    ref_com = np.array(OBJECT_COM[row["reference"]][block])
    errors.update(object_mass_g=1e3 * mass,
                  object_e_m=abs(mass - ref_mass) / ref_mass * 100,
                  object_e_c=float(np.mean(np.abs(R.T @ (com - ref_com)) / box) * 100))
    return errors


def relative_rms(error, truth):
    """Relative RMS error over time (%), the force and torque parts averaged."""
    rms = lambda x: np.sqrt(np.mean(np.sum(np.square(x), axis=1)))
    return 50.0 * sum(rms(error[:, part]) / rms(truth[:, part])
                      for part in (slice(0, 3), slice(3, 6)))


def drift_errors(row, plain, injected):
    """e_b and e_b' (%) of an injected replay, over the samples with the block held."""
    if not np.array_equal(plain["t"], injected["t"]):
        raise SystemExit("the injected replay's samples differ from the plain replay's")
    response = injected["bias"] - plain["bias"]
    rate = injected["drift_injected"] + np.array(NATIVE_DRIFT[row["reference"]]) / 60.0
    return (relative_rms(response - injected["bias_injected"], injected["bias_injected"]),
            relative_rms(injected["drift"] - rate, rate))


# Table ---------------------------------------------------------------------------------------

def table(scores):
    """Table I: per row, the mean over the blocks +- the sample sd, beside the paper's."""
    width = 14
    head = ["Gripper e_m", "e_c", "Object e_m", "e_c", "Const. e_b", "e_b'", "Expon. e_b", "e_b'"]
    lines = [f"{'FT sensor':17s} {'Experiment':14s} {'':6s}"
             + "".join(f"{h:>{width}s}" for h in head)]
    differences = []
    for row in ROWS:
        cells = []
        for column in COLUMNS:
            values = [scores[row["key"], block].get(column) for block in BLOCKS]
            cells.append("--" if values[0] is None
                         else f"{np.mean(values):.1f} ± {np.std(values, ddof=1):.1f}")
        paper = PAPER[row["key"]]
        lines.append(f"{row['sensor']:17s} {row['experiment']:14s} {'bags':6s}"
                     + "".join(f"{c:>{width}s}" for c in cells))
        lines.append(f"{'':17s} {'':14s} {'paper':6s}" + "".join(f"{c:>{width}s}" for c in paper))
        differences += [(row, head[i]) for i in range(len(cells)) if cells[i] != paper[i]]
    lines.append("")
    if differences:
        lines.append("Cells that differ from the paper: " + ", ".join(
            f"{(row['sensor'] or 'ATI Axia80-M8')} / {row['experiment']} / {name}"
            for row, name in differences))
    else:
        lines.append("Every cell equals the paper's Table I.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("bags", type=Path, nargs="?",
                        default=REPO / "data" / "bags",
                        help="folder holding the six bags (default: data/bags)")
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 16),
                        help="replays run in parallel (default: the CPU count, at most 16)")
    parser.add_argument("--csv", type=Path, help="also write the errors of every block here")
    args = parser.parse_args()

    cases = []
    for row in ROWS:
        for block in BLOCKS:
            bag = args.bags / f"{row['bags']}_{block}"
            if not bag.is_dir():
                raise SystemExit(f"missing bag {bag}")
            for injection in [None] + (INJECTIONS if row["inject"] else []):
                cases.append((row["key"], block, injection, str(bag),
                              str(CONFIG / row["config"]), row["kinematics"]))

    start = time.monotonic()
    paths = sorted({case[3] for case in cases})
    print(f"reading {len(paths)} bags ...", flush=True)
    for path in paths:
        bag_of(path)
    print(f"running {len(cases)} replays on {args.jobs} processes ...", flush=True)
    results = {}
    methods = multiprocessing.get_all_start_methods()
    context = multiprocessing.get_context("fork" if "fork" in methods else None)
    with ProcessPoolExecutor(args.jobs, mp_context=context) as pool:
        for n, (key, block, injection, result, duration) in enumerate(pool.map(run_case, cases)):
            results[key, block, injection] = result
            print(f"  {n + 1:2d}/{len(cases)}  {key:13s} {block:10s} {injection or 'plain':12s}"
                  f" {duration:5.0f} s", flush=True)

    rows_by_key = {row["key"]: row for row in ROWS}
    scores = {}
    for (key, block, injection), result in results.items():
        row = rows_by_key[key]
        score = scores.setdefault((key, block), {})
        if injection is None:
            score.update(payload_errors(row, block, result))
        else:
            e_b, e_bdot = drift_errors(row, results[key, block, None], result)
            score[f"{injection}_e_b"], score[f"{injection}_e_bdot"] = e_b, e_bdot

    print(f"\nTable I from the bags ({time.monotonic() - start:.0f} s), all errors in %:\n")
    print(table(scores))
    if args.csv:
        fields = ["row", "block", "gripper_mass_g", "object_mass_g"] + COLUMNS
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for (key, block), score in scores.items():
                writer.writerow(dict(row=key, block=block, **score))
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
