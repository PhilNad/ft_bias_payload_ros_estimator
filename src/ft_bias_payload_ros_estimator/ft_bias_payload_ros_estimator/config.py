"""Configuration: defaults, validation, and conversion of the priors to filter quantities.

Parameters use their ROS names (dotted, e.g. `calibration.duration`). `DEFAULTS` holds every
parameter with its default and is mirrored, with comments, by `config/defaults.yaml`. A user file
in the standard ROS 2 parameter format only needs the values that differ.

`Config.from_params` validates a flat {name: value} dict (from the node's parameters or from
`load_param_file`) independently of the robot. What needs the URDF and the number of joints is
resolved afterwards: `Config.joint_sd`, `resolve_priors` and `initial_covariance`.
"""

from dataclasses import dataclass
from numbers import Real

import numpy as np
import yaml

from . import core

# Data-matrix error variances v_ij (36 values, column-stacked over the non-zero entries of the
# 6x10 data matrix), characterised on a Franka FR3 with the joint filter's default tuning.
DEFAULT_DATA_ERROR_VARIANCE = [
    0.005569276, 0.007248486, 0.009229564, 5.608261e-06, 0.5941487, 0.2273187,
    0.009229564, 0.007248486, 0.594047, 6.33324e-06, 0.2005265, 0.009229564,
    0.005569276, 0.2273743, 0.2004102, 2.931778e-06, 0.007248486, 0.005569276,
    0.2004673, 1.25152e-06, 6.787897e-07, 0.2273187, 0.2005265, 2.948973e-06,
    0.5941487, 4.952109e-06, 0.2004102, 9.944455e-07, 0.2273452, 6.787897e-07,
    5.422537e-06, 0.594047, 0.2273743, 9.944455e-07, 1.25152e-06, 0.5940972,
]

_UNKNOWN_PRIOR = {
    "frame": "",
    "mass": 0.0,
    "com": [0.0, 0.0, 0.0],
    "inertia": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "sd": {"mass": 2.0, "first_moment": 0.2, "inertia": 0.05},
}

DEFAULTS = {
    "base_frame": "",
    "sensor_frame": "",
    "gravity": [0.0, 0.0, -9.81],
    "topics": {
        "robot_description": "/robot_description",
        "joint_states": "/joint_states",
        "wrench": "/ft_sensor/wrench",
        "grasped": "/gripper/grasped",
        "wrench_unbiased": "~/wrench_unbiased",
        "wrench_external": "~/wrench_external",
        "gripper_inertia": "~/gripper_inertia",
        "object_inertia": "~/object_inertia",
        "gripper_params": "~/gripper_params",
        "object_params": "~/object_params",
    },
    "inverted_wrench": False,
    "calibration": {
        "duration": 5.0,
        "max_joint_speed": 0.01,
        "min_position_variance": 1.0e-12,
    },
    "joint_filter": {
        "jerk_psd": 2.5e-5,
        "position_sd": [],
        "velocity_sd": [],
    },
    "sensor": {
        "noise_variance": [],
        "drift_rate_bound": [0.15, 0.006],
        "drift_tau": 600.0,
        "initial_bias_variance": [25.0, 1.0],
    },
    "data_error_variance": DEFAULT_DATA_ERROR_VARIANCE,
    "gripper": _UNKNOWN_PRIOR,
    "object": _UNKNOWN_PRIOR,
    "motion_gate": {"linear": 0.005, "angular": 0.02, "min_time": 0.3},
}


class ConfigError(ValueError):
    """A parameter is missing, unknown, or has an invalid value."""


def flatten(nested, prefix=""):
    """{"a": {"b": 1}} -> {"a.b": 1}."""
    flat = {}
    for key, value in nested.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, name + "."))
        else:
            flat[name] = value
    return flat


FLAT_DEFAULTS = flatten(DEFAULTS)


def load_param_file(path):
    """The parameters of a ROS 2 parameter file, flattened (all node sections merged)."""
    with open(path) as stream:
        document = yaml.safe_load(stream) or {}
    flat = {}
    for node, section in document.items():
        if not isinstance(section, dict) or "ros__parameters" not in section:
            raise ConfigError(f"{path}: section '{node}' has no 'ros__parameters'")
        flat.update(flatten(section["ros__parameters"] or {}))
    return flat


# Validation helpers ------------------------------------------------------------------------

def _number(name, value, low=None, low_inclusive=True):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ConfigError(f"{name}: expected a number, got {value!r}")
    if low is not None and (value < low or (value == low and not low_inclusive)):
        relation = ">=" if low_inclusive else ">"
        raise ConfigError(f"{name}: must be {relation} {low}, got {value}")
    return float(value)


def _vector(name, value, size=None, low=None, low_inclusive=True, allow_empty=False,
            allow_scalar=False):
    """A float array; None for an allowed empty list."""
    if allow_scalar and isinstance(value, Real) and not isinstance(value, bool):
        value = [value]
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ConfigError(f"{name}: expected a list of numbers, got {value!r}")
    if len(value) == 0 and allow_empty:
        return None
    if size is not None and len(value) != size:
        raise ConfigError(f"{name}: expected {size} values, got {len(value)}")
    return np.array([_number(f"{name}[{i}]", v, low, low_inclusive) for i, v in enumerate(value)])


def _string(name, value, allow_empty=True):
    if not isinstance(value, str) or (not allow_empty and not value):
        raise ConfigError(f"{name}: expected a{'' if allow_empty else ' non-empty'} string, "
                          f"got {value!r}")
    return value


# Configuration -----------------------------------------------------------------------------

@dataclass(frozen=True)
class InertialPrior:
    """A rigid body's prior: mass, CoM and inertia about the CoM in `frame`, and the standard
    deviations of the filter's parameters (mass, first moment m c, inertia about the sensor
    origin)."""

    frame: str
    mass: float
    com: np.ndarray        # (3,), m, in `frame`
    inertia: np.ndarray    # (6,) Ixx Ixy Ixz Iyy Iyz Izz about the CoM, axes of `frame`
    sd_mass: float
    sd_first_moment: float
    sd_inertia: float

    def theta(self, sensor_T_frame=np.eye(4)):
        """theta = [m, m c, h] in the sensor frame, h the inertia about the sensor origin."""
        R, p = sensor_T_frame[:3, :3], sensor_T_frame[:3, 3]
        c = R @ self.com + p
        I_com = np.zeros((3, 3))
        for j, (r, s) in enumerate(core.H_INDEX):
            I_com[r, s] = I_com[s, r] = self.inertia[j]
        I = R @ I_com @ R.T + self.mass * (c @ c * np.eye(3) - np.outer(c, c))
        return np.r_[self.mass, self.mass * c, [I[r, s] for r, s in core.H_INDEX]]

    def variance(self):
        """Prior variances of theta's 10 entries."""
        return np.r_[self.sd_mass**2, [self.sd_first_moment**2] * 3, [self.sd_inertia**2] * 6]


@dataclass(frozen=True)
class Config:
    base_frame: str
    sensor_frame: str
    gravity: np.ndarray
    topics: dict
    inverted_wrench: bool
    calibration_duration: float
    max_joint_speed: float
    min_position_variance: float
    jerk_psd: np.ndarray              # (1,) or (n,)
    position_sd: object               # None (from calibration), (1,) or (n,)
    velocity_sd: object
    noise_variance: object            # None (from calibration) or (6,)
    drift_rate_bound: np.ndarray      # (2,) N/min, N m/min
    drift_tau: float
    initial_bias_variance: np.ndarray  # (2,) forces, torques
    data_error_variance: np.ndarray   # (36,)
    gripper: InertialPrior
    object: InertialPrior
    motion_gate: tuple                # (linear, angular, min_time)

    @classmethod
    def from_params(cls, params):
        """Validate a flat {name: value} dict; missing names take their default."""
        unknown = sorted(set(params) - set(FLAT_DEFAULTS))
        if unknown:
            raise ConfigError(f"unknown parameter(s): {', '.join(unknown)}")
        p = {**FLAT_DEFAULTS, **params}

        def prior(name):
            return InertialPrior(
                frame=_string(f"{name}.frame", p[f"{name}.frame"]),
                mass=_number(f"{name}.mass", p[f"{name}.mass"], 0.0),
                com=_vector(f"{name}.com", p[f"{name}.com"], 3),
                inertia=_vector(f"{name}.inertia", p[f"{name}.inertia"], 6),
                sd_mass=_number(f"{name}.sd.mass", p[f"{name}.sd.mass"], 0.0),
                sd_first_moment=_number(f"{name}.sd.first_moment",
                                        p[f"{name}.sd.first_moment"], 0.0),
                sd_inertia=_number(f"{name}.sd.inertia", p[f"{name}.sd.inertia"], 0.0),
            )

        topics = {key[len("topics."):]: _string(key, value, allow_empty=False)
                  for key, value in p.items() if key.startswith("topics.")}
        if not isinstance(p["inverted_wrench"], bool):
            raise ConfigError(f"inverted_wrench: expected true or false, "
                              f"got {p['inverted_wrench']!r}")

        config = cls(
            base_frame=_string("base_frame", p["base_frame"]),
            sensor_frame=_string("sensor_frame", p["sensor_frame"]),
            gravity=_vector("gravity", p["gravity"], 3),
            topics=topics,
            inverted_wrench=p["inverted_wrench"],
            calibration_duration=_number("calibration.duration", p["calibration.duration"], 0.0),
            max_joint_speed=_number("calibration.max_joint_speed",
                                    p["calibration.max_joint_speed"], 0.0, low_inclusive=False),
            min_position_variance=_number("calibration.min_position_variance",
                                          p["calibration.min_position_variance"], 0.0),
            jerk_psd=_vector("joint_filter.jerk_psd", p["joint_filter.jerk_psd"], low=0.0,
                             low_inclusive=False, allow_scalar=True),
            position_sd=_vector("joint_filter.position_sd", p["joint_filter.position_sd"],
                                low=0.0, low_inclusive=False, allow_empty=True,
                                allow_scalar=True),
            velocity_sd=_vector("joint_filter.velocity_sd", p["joint_filter.velocity_sd"],
                                low=0.0, low_inclusive=False, allow_empty=True,
                                allow_scalar=True),
            noise_variance=_vector("sensor.noise_variance", p["sensor.noise_variance"], 6,
                                   low=0.0, low_inclusive=False, allow_empty=True),
            drift_rate_bound=_vector("sensor.drift_rate_bound", p["sensor.drift_rate_bound"], 2,
                                     low=0.0),
            drift_tau=_number("sensor.drift_tau", p["sensor.drift_tau"], 0.0,
                              low_inclusive=False),
            initial_bias_variance=_vector("sensor.initial_bias_variance",
                                          p["sensor.initial_bias_variance"], 2, low=0.0,
                                          low_inclusive=False),
            data_error_variance=_vector("data_error_variance", p["data_error_variance"], 36,
                                        low=0.0),
            gripper=prior("gripper"),
            object=prior("object"),
            motion_gate=(
                _number("motion_gate.linear", p["motion_gate.linear"], 0.0),
                _number("motion_gate.angular", p["motion_gate.angular"], 0.0),
                _number("motion_gate.min_time", p["motion_gate.min_time"], 0.0),
            ),
        )
        if config.calibration_duration == 0:
            missing = [name for name, value in (
                ("joint_filter.position_sd", config.position_sd),
                ("joint_filter.velocity_sd", config.velocity_sd),
                ("sensor.noise_variance", config.noise_variance)) if value is None]
            if missing:
                raise ConfigError(
                    "calibration.duration is 0 (no calibration), so these must be set: "
                    + ", ".join(missing))
        return config

    # Robot-dependent resolution --------------------------------------------------------------

    def jerk_psd_per_joint(self, n):
        return _per_joint("joint_filter.jerk_psd", self.jerk_psd, n)

    def joint_sd(self, n):
        """Standard deviations of the measured q and of the measured dq, each (n,), or None for
        a value that comes from calibration."""
        return tuple(None if values is None else _per_joint(name, values, n)
                     for name, values in (("joint_filter.position_sd", self.position_sd),
                                          ("joint_filter.velocity_sd", self.velocity_sd)))

    def drift(self):
        """(Q_b, initial drift variance), each (6,)."""
        return core.drift_process_noise(*self.drift_rate_bound, self.drift_tau)

    def data_error_matrix(self):
        """V (6, 10) from data_error_variance."""
        return core.data_error_variances(self.data_error_variance)

    @property
    def wrench_sign(self):
        """Factor from the published wrench to the filter's: the filter models the wrench the
        sensor exerts on its load, the opposite of a wrench that points along gravity at rest."""
        return 1.0 if self.inverted_wrench else -1.0

    def describe(self):
        """The resolved values, one per line, for the log."""
        lines = []
        for name, value in sorted(vars(self).items()):
            if isinstance(value, InertialPrior):
                lines += [f"{name}.{k}: {_format(v)}" for k, v in vars(value).items()]
            elif isinstance(value, dict):
                lines += [f"{name}.{k}: {v}" for k, v in sorted(value.items())]
            else:
                lines.append(f"{name}: {_format(value)}")
        return "\n".join(lines)


def _per_joint(name, values, n):
    if len(values) == 1:
        return np.full(n, values[0])
    if len(values) != n:
        raise ConfigError(f"{name}: expected one value or {n} (one per joint), got {len(values)}")
    return np.asarray(values, dtype=float)


def _format(value):
    if value is None:
        return "from calibration"
    if isinstance(value, np.ndarray):
        return np.array2string(value, separator=", ", max_line_width=200)
    return str(value)


# Priors ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Priors:
    theta0: np.ndarray          # (10,) gripper parameters, sensor frame
    gripper_variance: np.ndarray  # (10,) prior variance of the correction delta
    object_mean: np.ndarray     # (10,) prior mean of phi, sensor frame
    object_variance: np.ndarray  # (10,)


def resolve_priors(config, model, sensor_frame):
    """The gripper and object priors in the sensor frame.

    `model` is the `urdf_chain.RobotModel`; a prior's `frame` ("" = the sensor frame) must be
    connected to the sensor frame through fixed joints only.
    """
    def in_sensor_frame(name, prior):
        frame = prior.frame or sensor_frame
        try:
            T = model.fixed_transform(sensor_frame, frame)
        except ValueError as error:
            raise ConfigError(f"{name}.frame: {error}") from error
        return prior.theta(T)

    return Priors(
        theta0=in_sensor_frame("gripper", config.gripper),
        gripper_variance=config.gripper.variance(),
        object_mean=in_sensor_frame("object", config.object),
        object_variance=config.object.variance(),
    )


def initial_covariance(config, priors):
    """Diagonal of the bias filter's initial P: [delta, phi, b, b_dot].

    phi has zero variance until the first grasp sets it to the object prior.
    """
    _, drift_variance = config.drift()
    force, torque = config.initial_bias_variance
    return np.r_[priors.gripper_variance, np.zeros(10), [force] * 3, [torque] * 3,
                 drift_variance]
