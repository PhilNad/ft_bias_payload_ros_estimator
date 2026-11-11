"""urdf_chain: screws and zero pose from a URDF, fixed transforms, and the errors it raises.

* FR3 (test/data/fr3.urdf): screws and M equal the FR3 description used for the recorded runs.
* UR5e (ur_description, through xacro): forward kinematics equal Universal Robots' DH model.
* A synthetic 7-joint URDF with fixed, prismatic and continuous joints, non-unit axes and side
  branches: the pose from the screws equals the URDF's own forward kinematics, and the
  sensor-frame velocities and accelerations of core.sensor_kinematics equal finite differences
  of it.
"""

from pathlib import Path

import numpy as np
import pytest

from ft_bias_payload_ros_estimator import core
from ft_bias_payload_ros_estimator.urdf_chain import RobotModel, UrdfChainError, _rpy_matrix

DATA = Path(__file__).resolve().parent / "data"
GRAVITY = np.array([0.0, 0.0, -9.81])


def pose(chain, q):
    """Sensor pose from the chain's screws (product of exponentials)."""
    q = np.atleast_2d(q)
    zeros = np.zeros_like(q)
    R, p, *_ = core.sensor_kinematics(chain.screws, chain.M, q, zeros, zeros, GRAVITY)
    T = np.tile(np.eye(4), (len(q), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = R, p
    return T


# FR3 ----------------------------------------------------------------------------------------

# The FR3 flange (fr3_link8) description of the recorded runs: screws (omega, v) and the zero
# pose, position (0.088, 0, 0.926) and quaternion (w, x, y, z) = (0, 1, 0, 0).
FR3_SCREWS = np.array([
    [0, 0, 1, 0, 0, 0],
    [0, 1, 0, -0.333, 0, 0],
    [0, 0, 1, 0, 0, 0],
    [0, -1, 0, 0.649, 0, -0.0825],
    [0, 0, 1, 0, 0, 0],
    [0, -1, 0, 1.033, 0, 0],
    [0, 0, -1, 0, 0.088, 0],
], dtype=float)
FR3_M = np.array([[1, 0, 0, 0.088], [0, -1, 0, 0], [0, 0, -1, 0.926], [0, 0, 0, 1]], dtype=float)


@pytest.fixture(scope="module")
def fr3():
    return RobotModel((DATA / "fr3.urdf").read_text())


def test_fr3_matches_reference_description(fr3):
    chain = fr3.chain("fr3_link8")
    assert chain.base_frame == "base"
    assert chain.joint_names == tuple(f"fr3_joint{i}" for i in range(1, 8))
    np.testing.assert_allclose(chain.screws, FR3_SCREWS, rtol=0, atol=1e-9)
    np.testing.assert_allclose(chain.M, FR3_M, rtol=0, atol=1e-9)


def test_fr3_flange_offset(fr3):
    T = fr3.fixed_transform("fr3_link7", "fr3_link8")
    np.testing.assert_allclose(T, np.r_[np.c_[np.eye(3), [0, 0, 0.107]], [[0, 0, 0, 1]]],
                               atol=1e-15)


def test_parser_warnings_are_silenced(capfd):
    # The FR3 URDF has many tags urdf_parser_py does not model; it would print one line each.
    RobotModel((DATA / "fr3.urdf").read_text())
    assert capfd.readouterr().err == ""


# UR5e ---------------------------------------------------------------------------------------

# Universal Robots' DH parameters of the UR5e (standard DH: Rz(theta) Tz(d) Tx(a) Rx(alpha)),
# from the "base" frame to the tool flange ("tool0" in ur_description).
UR5E_D = [0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996]
UR5E_A = [0.0, -0.425, -0.3922, 0.0, 0.0, 0.0]
UR5E_ALPHA = [np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0]


def dh_pose(q):
    T = np.eye(4)
    for theta, d, a, alpha in zip(q, UR5E_D, UR5E_A, UR5E_ALPHA):
        ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
        T = T @ np.array([[ct, -st * ca, st * sa, a * ct],
                          [st, ct * ca, -ct * sa, a * st],
                          [0, sa, ca, d],
                          [0, 0, 0, 1]])
    return T


@pytest.fixture(scope="module")
def ur5e():
    ament_index = pytest.importorskip("ament_index_python.packages")
    xacro = pytest.importorskip("xacro")
    try:
        share = Path(ament_index.get_package_share_directory("ur_description"))
    except ament_index.PackageNotFoundError:
        pytest.skip("ur_description is not installed")
    doc = xacro.process_file(str(share / "urdf" / "ur.urdf.xacro"),
                             mappings={"ur_type": "ur5e", "name": "ur"})
    return RobotModel(doc.toxml())


def test_ur5e_matches_dh_model(ur5e):
    chain = ur5e.chain("tool0", "base_link")
    assert chain.joint_names == ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                                 "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
    # The DH base frame is ur_description's "base", a fixed sibling of the arm below base_link.
    base_T_base_link = ur5e.fixed_transform("base", "base_link")
    q = np.random.default_rng(5).uniform(-np.pi, np.pi, (50, 6))
    for qi, T in zip(q, pose(chain, q)):
        np.testing.assert_allclose(base_T_base_link @ T, dh_pose(qi), rtol=0, atol=1e-9)


# Synthetic URDF -----------------------------------------------------------------------------

# Parent, child, type, axis (deliberately not unit length) of each joint; origins are random.
# Side branches: a gripper finger with a mimic joint and a floating object, both off the chain,
# and a fixed tool frame below the sensor.
SYNTHETIC_JOINTS = [
    ("world", "base", "fixed", None),
    ("base", "l1", "revolute", (0.0, 0.0, 2.0)),
    ("l1", "l1b", "fixed", None),
    ("l1b", "l2", "revolute", (0.3, -1.0, 0.2)),
    ("l2", "l3", "prismatic", (0.0, 0.5, 0.5)),
    ("l3", "l4", "continuous", (1.0, 1.0, 0.0)),
    ("l4", "l5", "revolute", (0.0, 3.0, -1.0)),
    ("l5", "l6", "prismatic", (2.0, 0.0, 0.0)),
    ("l6", "flange", "revolute", (0.2, 0.1, 1.0)),
    ("flange", "sensor", "fixed", None),
    ("sensor", "tool", "fixed", None),
    ("flange", "finger_a", "prismatic", (0.0, 1.0, 0.0)),
    ("flange", "finger_b", "prismatic-mimic", (0.0, -1.0, 0.0)),
    ("world", "object", "floating", None),
]


def synthetic_urdf(rng, joints=SYNTHETIC_JOINTS):
    origins = {}
    links = sorted({j[0] for j in joints} | {j[1] for j in joints})
    xml = ['<robot name="synthetic">'] + [f'  <link name="{name}"/>' for name in links]
    for parent, child, kind, axis in joints:
        xyz, rpy = rng.uniform(-0.3, 0.3, 3), rng.uniform(-np.pi, np.pi, 3)
        origins[child] = (xyz, rpy)
        jtype = "prismatic" if kind == "prismatic-mimic" else kind
        lines = [f'  <joint name="j_{child}" type="{jtype}">',
                 f'    <parent link="{parent}"/><child link="{child}"/>',
                 '    <origin xyz="{} {} {}" rpy="{} {} {}"/>'.format(*xyz, *rpy)]
        if axis is not None:
            lines.append('    <axis xyz="{} {} {}"/>'.format(*axis))
        if jtype in ("revolute", "prismatic"):
            lines.append('    <limit lower="-3" upper="3" effort="1" velocity="1"/>')
        if kind == "prismatic-mimic":
            lines.append('    <mimic joint="j_finger_a" multiplier="1"/>')
        lines.append("  </joint>")
        xml += lines
    xml.append("</robot>")
    return "\n".join(xml), origins


def direct_fk(joints, origins, q_by_joint, tip):
    """Pose of `tip` in the root by composing URDF origins and joint motions (independent of
    urdf_chain): T = prod(origin_i @ motion_i(q_i))."""
    parent_of = {child: (parent, kind, axis) for parent, child, kind, axis in joints}
    path = []
    link = tip
    while link in parent_of:
        path.append(link)
        link = parent_of[link][0]
    T = np.eye(4)
    for child in reversed(path):
        _, kind, axis = parent_of[child]
        xyz, rpy = origins[child]
        origin = np.eye(4)
        origin[:3, :3], origin[:3, 3] = _rpy_matrix(*rpy), xyz
        motion = np.eye(4)
        if kind in ("revolute", "continuous"):
            u = np.array(axis) / np.linalg.norm(axis)
            K = core.skew(u)
            th = q_by_joint[f"j_{child}"]
            motion[:3, :3] = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
        elif kind == "prismatic":
            motion[:3, 3] = np.array(axis) / np.linalg.norm(axis) * q_by_joint[f"j_{child}"]
        T = T @ origin @ motion
    return T


@pytest.fixture(scope="module")
def synthetic():
    xml, origins = synthetic_urdf(np.random.default_rng(11))
    return RobotModel(xml), origins


def test_synthetic_pose_matches_urdf_forward_kinematics(synthetic):
    model, origins = synthetic
    chain = model.chain("sensor", "world")
    assert chain.joint_names == ("j_l1", "j_l2", "j_l3", "j_l4", "j_l5", "j_l6", "j_flange")
    np.testing.assert_allclose(np.linalg.norm(chain.screws[:, :3], axis=1),
                               [1, 1, 0, 1, 1, 0, 1], atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(chain.screws[[2, 5], 3:], axis=1), 1, atol=1e-12)
    rng = np.random.default_rng(12)
    for q in rng.uniform(-2.0, 2.0, (50, 7)):
        expected = direct_fk(SYNTHETIC_JOINTS, origins, dict(zip(chain.joint_names, q)), "sensor")
        np.testing.assert_allclose(pose(chain, q)[0], expected, rtol=0, atol=1e-9)


def test_synthetic_kinematics_match_finite_differences(synthetic):
    """v, a, omega, alpha and g in the sensor frame against differences of the URDF's pose."""
    model, origins = synthetic
    chain = model.chain("sensor", "world")
    rng = np.random.default_rng(13)
    h = 1e-3
    for _ in range(20):
        q0, dq, ddq = rng.uniform(-2, 2, 7), rng.uniform(-1, 1, 7), rng.uniform(-1, 1, 7)
        T = {k: direct_fk(SYNTHETIC_JOINTS, origins,
                          dict(zip(chain.joint_names, q0 + dq * k * h + ddq * (k * h) ** 2 / 2)),
                          "sensor") for k in (-2, -1, 0, 1, 2)}
        d1 = (-T[2] + 8 * T[1] - 8 * T[-1] + T[-2]) / (12 * h)                  # 4th order
        d2 = (-T[2] + 16 * T[1] - 30 * T[0] + 16 * T[-1] - T[-2]) / (12 * h * h)
        R = T[0][:3, :3]
        W_s = d1[:3, :3] @ R.T                                   # [omega_s]
        dW_s = d2[:3, :3] @ R.T - W_s @ W_s                      # [d omega_s / dt]
        omega_s = np.array([W_s[2, 1], W_s[0, 2], W_s[1, 0]])
        alpha_s = np.array([dW_s[2, 1], dW_s[0, 2], dW_s[1, 0]])

        _, p, g, v, a, omega, alpha = core.sensor_kinematics(
            chain.screws, chain.M, q0[None], dq[None], ddq[None], GRAVITY)
        np.testing.assert_allclose(p[0], T[0][:3, 3], atol=1e-9)
        np.testing.assert_allclose(v[0], R.T @ d1[:3, 3], atol=1e-6)
        np.testing.assert_allclose(a[0], R.T @ d2[:3, 3], atol=1e-6)
        np.testing.assert_allclose(omega[0], R.T @ omega_s, atol=1e-6)
        np.testing.assert_allclose(alpha[0], R.T @ alpha_s, atol=1e-6)
        np.testing.assert_allclose(g[0], R.T @ GRAVITY, atol=1e-12)


def test_fixed_transform_above_and_below_the_sensor(synthetic):
    model, origins = synthetic
    zero = {f"j_{child}": 0.0 for _, child, _, _ in SYNTHETIC_JOINTS}

    def at_zero(link):
        return direct_fk(SYNTHETIC_JOINTS, origins, zero, link)

    for a, b in [("sensor", "tool"), ("sensor", "flange"), ("tool", "flange"), ("l1", "l1b"),
                 ("sensor", "sensor")]:
        expected = np.linalg.solve(at_zero(a), at_zero(b))
        np.testing.assert_allclose(model.fixed_transform(a, b), expected, atol=1e-12)


def test_fixed_transform_rejects_a_movable_joint(synthetic):
    model, _ = synthetic
    with pytest.raises(UrdfChainError, match="'j_flange' \\(revolute\\)"):
        model.fixed_transform("sensor", "l6")
    with pytest.raises(UrdfChainError, match="'j_finger_a' \\(prismatic\\)"):
        model.fixed_transform("finger_a", "sensor")


# Errors -------------------------------------------------------------------------------------

def test_unknown_frame_lists_the_links(synthetic):
    model, _ = synthetic
    with pytest.raises(UrdfChainError, match="sensor_frame 'ft' is not a link.*links: base, "):
        model.chain("ft")
    with pytest.raises(UrdfChainError, match="base_frame 'nowhere'"):
        model.chain("sensor", "nowhere")


def test_sensor_not_below_base(synthetic):
    model, _ = synthetic
    with pytest.raises(UrdfChainError, match="'sensor' is not below base_frame 'object'"):
        model.chain("sensor", "object")


def test_no_movable_joint(synthetic):
    model, _ = synthetic
    with pytest.raises(UrdfChainError, match="no movable joint"):
        model.chain("tool", "flange")


@pytest.mark.parametrize("sensor, message", [
    ("finger_b", "'j_finger_b' .* is a mimic joint"),
    ("object", "'j_object' .* is floating"),
])
def test_unsupported_joint_on_the_chain(synthetic, sensor, message):
    model, _ = synthetic
    with pytest.raises(UrdfChainError, match=message):
        model.chain(sensor, "world")


def test_planar_and_zero_axis_joints_are_rejected():
    rng = np.random.default_rng(0)
    planar, _ = synthetic_urdf(rng, [("a", "b", "planar", (0.0, 0.0, 1.0))])
    with pytest.raises(UrdfChainError, match="'j_b' .* is planar"):
        RobotModel(planar).chain("b")
    zero, _ = synthetic_urdf(rng, [("a", "b", "revolute", (0.0, 0.0, 0.0))])
    with pytest.raises(UrdfChainError, match="'j_b' has a zero axis"):
        RobotModel(zero).chain("b")


def test_malformed_urdf():
    with pytest.raises(UrdfChainError, match="cannot parse the URDF"):
        RobotModel("<robot name='x'><link name='a'/>")
