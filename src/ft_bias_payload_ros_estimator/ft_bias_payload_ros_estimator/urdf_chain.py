"""Serial-chain kinematics from a URDF.

`RobotModel` parses a URDF once and provides:

* `chain(sensor_frame, base_frame)`: the movable joints from `base_frame` down to
  `sensor_frame`, as space-frame screws S_i = (omega_i, v_i) and the pose M of `sensor_frame`
  at zero configuration, both expressed in `base_frame`. With these, the product of
  exponentials T(q) = exp([S_1] q_1) ... exp([S_n] q_n) M gives the sensor pose (see
  `core.sensor_kinematics`).
* `fixed_transform(a, b)`: the constant pose a_T_b of link `b` in link `a`, for links connected
  through fixed joints only.

Supported joint types on the chain are fixed, revolute, continuous and prismatic. Joint axes are
normalised (URDF does not require unit axes). Mimic, floating and planar joints on the chain are
rejected; elsewhere in the tree (e.g. gripper fingers) they are ignored.
"""

from dataclasses import dataclass

import numpy as np
from urdf_parser_py import urdf as _urdf
from urdf_parser_py.xml_reflection import core as _xml_core

MOVABLE = ("revolute", "continuous", "prismatic")


class UrdfChainError(ValueError):
    """The URDF, or the requested frames, cannot be used."""


@dataclass(frozen=True)
class Chain:
    """Movable joints from `base_frame` to `sensor_frame`, in base-to-sensor order."""

    base_frame: str
    sensor_frame: str
    joint_names: tuple
    screws: np.ndarray      # (n, 6): (omega, v) of each joint, base frame, zero configuration
    M: np.ndarray           # (4, 4): pose of sensor_frame in base_frame at zero configuration


class RobotModel:
    """A URDF's kinematic tree."""

    def __init__(self, urdf_xml):
        # urdf_parser_py reports every tag or attribute it does not model (ros2_control,
        # vendor extensions) on stderr; none of them matter for the kinematics.
        saved, _xml_core.on_error = _xml_core.on_error, lambda message: None
        try:
            robot = _urdf.URDF.from_xml_string(urdf_xml)
        except Exception as error:   # malformed XML or URDF: the parser raises various types
            raise UrdfChainError(f"cannot parse the URDF: {error}") from error
        finally:
            _xml_core.on_error = saved

        self.name = robot.name
        self.links = frozenset(link.name for link in robot.links)
        self._parent_joint = {}
        for joint in robot.joints:
            if joint.child in self._parent_joint:
                raise UrdfChainError(f"link '{joint.child}' has more than one parent joint")
            self._parent_joint[joint.child] = joint
        roots = sorted(self.links - set(self._parent_joint))
        if len(roots) != 1:
            raise UrdfChainError(f"the URDF must have exactly one root link, found {roots}")
        self.root = roots[0]

    def chain(self, sensor_frame, base_frame=None):
        """The `Chain` from `base_frame` (default: the root link) to `sensor_frame`."""
        base_frame = base_frame or self.root
        self._check_link(base_frame, "base_frame")
        self._check_link(sensor_frame, "sensor_frame")
        joints = self._joints_up_to(sensor_frame, base_frame)
        if joints is None:
            raise UrdfChainError(
                f"sensor_frame '{sensor_frame}' is not below base_frame '{base_frame}' in the "
                f"URDF; links below '{base_frame}': {', '.join(sorted(self._below(base_frame)))}")

        T = np.eye(4)
        names, screws = [], []
        for joint in reversed(joints):          # base to sensor
            if joint.type not in ("fixed",) + MOVABLE:
                raise UrdfChainError(
                    f"joint '{joint.name}' between '{base_frame}' and '{sensor_frame}' is "
                    f"{joint.type}; only fixed, revolute, continuous and prismatic joints are "
                    f"supported")
            if joint.mimic is not None:
                raise UrdfChainError(
                    f"joint '{joint.name}' between '{base_frame}' and '{sensor_frame}' is a "
                    f"mimic joint, which is not supported")
            T = T @ _origin(joint)
            if joint.type == "fixed":
                continue
            axis = T[:3, :3] @ _unit_axis(joint)
            if joint.type == "prismatic":
                screws.append(np.r_[np.zeros(3), axis])
            else:
                screws.append(np.r_[axis, -np.cross(axis, T[:3, 3])])
            names.append(joint.name)
        if not names:
            raise UrdfChainError(
                f"no movable joint between base_frame '{base_frame}' and sensor_frame "
                f"'{sensor_frame}'")
        return Chain(base_frame, sensor_frame, tuple(names), np.array(screws), T)

    def fixed_transform(self, a, b):
        """The constant pose a_T_b (4x4) of link `b` in link `a`.

        `a` and `b` must be connected through fixed joints only; either may be the ancestor.
        """
        self._check_link(a, "frame")
        self._check_link(b, "frame")
        up_a, up_b = self._ancestors(a), self._ancestors(b)
        common = next(link for link in up_a if link in set(up_b))
        T_ca = self._fixed_down(common, a, (a, b))
        T_cb = self._fixed_down(common, b, (a, b))
        return np.linalg.solve(T_ca, T_cb)

    # -----------------------------------------------------------------------------------------

    def _check_link(self, link, role):
        if link not in self.links:
            raise UrdfChainError(
                f"{role} '{link}' is not a link of the URDF '{self.name}'; links: "
                f"{', '.join(sorted(self.links))}")

    def _joints_up_to(self, link, ancestor):
        """Joints from `link` up to `ancestor` (child first), or None if it is not above."""
        joints = []
        while link != ancestor:
            joint = self._parent_joint.get(link)
            if joint is None:
                return None
            joints.append(joint)
            link = joint.parent
        return joints

    def _ancestors(self, link):
        """`link` and the links above it, up to the root."""
        links = [link]
        while link in self._parent_joint:
            link = self._parent_joint[link].parent
            links.append(link)
        return links

    def _below(self, link):
        return {other for other in self.links if self._joints_up_to(other, link) is not None}

    def _fixed_down(self, ancestor, link, pair):
        """ancestor_T_link through fixed joints only."""
        T = np.eye(4)
        for joint in reversed(self._joints_up_to(link, ancestor)):
            if joint.type != "fixed":
                raise UrdfChainError(
                    f"'{pair[0]}' and '{pair[1]}' are not rigidly connected: joint "
                    f"'{joint.name}' ({joint.type}) lies between them")
            T = T @ _origin(joint)
        return T


def _origin(joint):
    """Pose of the joint frame in its parent link (URDF <origin>, rpy as fixed-axis X-Y-Z)."""
    T = np.eye(4)
    if joint.origin is not None:
        xyz = joint.origin.xyz if joint.origin.xyz is not None else [0.0, 0.0, 0.0]
        rpy = joint.origin.rpy if joint.origin.rpy is not None else [0.0, 0.0, 0.0]
        T[:3, :3] = _rpy_matrix(*rpy)
        T[:3, 3] = xyz
    return T


def _rpy_matrix(roll, pitch, yaw):
    """R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = (np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch),
                              np.cos(yaw), np.sin(yaw))
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _unit_axis(joint):
    """The joint axis in its own frame, normalised (URDF default: x)."""
    axis = np.array(joint.axis if joint.axis is not None else [1.0, 0.0, 0.0], dtype=float)
    norm = np.linalg.norm(axis)
    if not norm > 1e-12:
        raise UrdfChainError(f"joint '{joint.name}' has a zero axis")
    return axis / norm
