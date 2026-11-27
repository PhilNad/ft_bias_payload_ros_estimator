"""ROS 2 node: force-torque sensor bias and payload estimation.

Waits for the robot description, joint states and wrenches, calibrates while the robot is still, then publishes the unbiased and external wrenches, the bias and the gripper and object inertial parameters for every wrench sample. All callbacks run in one thread; see `estimator.Estimator` for the phases.
"""

import sys

import numpy as np
import rclpy
from geometry_msgs.msg import InertiaStamped, WrenchStamped
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, MultiArrayDimension, String
from std_srvs.srv import Trigger

from . import core
from .config import FLAT_DEFAULTS, Config, ConfigError, resolve_priors
from .estimator import Estimator
from .urdf_chain import RobotModel, UrdfChainError

NODE_NAME = "ft_bias_payload_estimator"
PARAMS_COLUMNS = "m mcx mcy mcz Ixx Ixy Ixz Iyy Iyz Izz"
BIAS_COLUMNS = "fx fy fz tx ty tz dfx dfy dfz dtx dty dtz"


class FatalError(RuntimeError):
    """An error the node cannot recover from (it then exits)."""


class EstimatorNode(Node):

    def __init__(self, **kwargs):
        super().__init__(NODE_NAME, **kwargs)
        self.config = Config.from_params(self._read_parameters())
        self.get_logger().info("configuration:\n" + self.config.describe())

        self.model = None           # RobotModel, once the description arrives
        self.sensor_frame = None
        self.estimator = None       # created once the model and sensor frame are known
        self.gamma = False
        self._joint_order = {}      # JointState names -> indices of the chain joints, or None

        topics = self.config.topics
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, topics["robot_description"], self._on_description,
                                 latched)
        self.create_subscription(JointState, topics["joint_states"], self._on_joint_state,
                                 qos_profile_sensor_data)
        self.create_subscription(WrenchStamped, topics["wrench"], self._on_wrench,
                                 qos_profile_sensor_data)
        self.create_subscription(Bool, topics["grasped"], self._on_grasp, 10)
        self.pub_unbiased = self.create_publisher(WrenchStamped, topics["wrench_unbiased"], 10)
        self.pub_external = self.create_publisher(WrenchStamped, topics["wrench_external"], 10)
        self.pub_bias = self.create_publisher(Float64MultiArray, topics["bias"], 10)
        self.pub_gripper_inertia = self.create_publisher(
            InertiaStamped, topics["gripper_inertia"], 10)
        self.pub_object_inertia = self.create_publisher(
            InertiaStamped, topics["object_inertia"], 10)
        self.pub_gripper_params = self.create_publisher(
            Float64MultiArray, topics["gripper_params"], 10)
        self.pub_object_params = self.create_publisher(
            Float64MultiArray, topics["object_params"], 10)
        self.create_service(Trigger, "~/recalibrate", self._on_recalibrate)
        self.get_logger().info(
            f"WAITING for the robot description on {topics['robot_description']}, joint states "
            f"on {topics['joint_states']} and wrenches on {topics['wrench']}")

    def _read_parameters(self):
        """Declare every parameter and return their values, plus any unknown name given."""
        # Types are checked by Config: dynamic typing accepts e.g. an integer for a float, and
        # a single value or a list where both are allowed. An empty list in a parameter file
        # arrives as an unset value (None).
        descriptor = ParameterDescriptor(dynamic_typing=True)
        params = {}
        for name, default in FLAT_DEFAULTS.items():
            value = self.declare_parameter(name, default, descriptor).value
            if value is None:
                value = []
            elif isinstance(value, (list, tuple)) or hasattr(value, "tolist"):
                value = list(value)
            params[name] = value
        for name in self._parameter_overrides:
            if not self.has_parameter(name) and not name.startswith("qos_overrides."):
                params[name] = None     # rejected by Config as an unknown parameter
        return params

    # Callbacks -------------------------------------------------------------------------------

    def _on_description(self, msg):
        if self.model is not None:
            self.get_logger().warning("ignoring a new robot description (restart the node to "
                                      "use it)", once=True)
            return
        try:
            self.model = RobotModel(msg.data)
        except UrdfChainError as error:
            raise FatalError(f"robot description: {error}") from error
        self.get_logger().info(f"robot description received: '{self.model.name}'")
        self._try_start()

    def _on_wrench(self, msg):
        if self.estimator is None:
            if self.sensor_frame is None:
                self.sensor_frame = self.config.sensor_frame or msg.header.frame_id
                if not self.sensor_frame:
                    raise FatalError("sensor_frame is not set and the wrench messages have no "
                                     "header.frame_id")
            self._try_start()
            if self.estimator is None:
                return
        f, tau = msg.wrench.force, msg.wrench.torque
        out = self.estimator.wrench(_seconds(msg.header.stamp),
                                    [f.x, f.y, f.z, tau.x, tau.y, tau.z])
        if out is not None:
            self._publish(msg.header.stamp, out)

    def _on_joint_state(self, msg):
        if self.estimator is None:
            return
        names = tuple(msg.name)
        if names not in self._joint_order:
            self._joint_order[names] = self._match_joints(names)
        order = self._joint_order[names]
        if order is None:
            return
        if len(msg.velocity) == 0:
            raise FatalError(f"the joint states on {self.config.topics['joint_states']} have no "
                             "velocities; the estimator needs them")
        if len(msg.position) != len(names) or len(msg.velocity) != len(names):
            self.get_logger().warning("ignoring joint states whose position or velocity size "
                                      "differs from the number of names",
                                      throttle_duration_sec=5.0)
            return
        self.estimator.joint_state(_seconds(msg.header.stamp),
                                   np.asarray(msg.position)[order],
                                   np.asarray(msg.velocity)[order])

    def _on_grasp(self, msg):
        self.gamma = bool(msg.data)
        if self.estimator is not None:
            self.estimator.grasp(self.gamma)

    def _on_recalibrate(self, request, response):
        if self.estimator is None:
            response.success, response.message = False, "still waiting for the inputs"
        else:
            self.estimator.reset()
            response.success, response.message = True, self.estimator.phase
        return response

    # Helpers ---------------------------------------------------------------------------------

    def _try_start(self):
        if self.model is None or self.sensor_frame is None or self.estimator is not None:
            return
        try:
            chain = self.model.chain(self.sensor_frame, self.config.base_frame or None)
            priors = resolve_priors(self.config, self.model, self.sensor_frame)
            self.estimator = Estimator(self.config, chain, priors, self.get_logger())
        except (UrdfChainError, ConfigError) as error:
            raise FatalError(str(error)) from error
        self.estimator.grasp(self.gamma)
        self.get_logger().info(
            f"chain from '{chain.base_frame}' to '{chain.sensor_frame}': "
            + ", ".join(chain.joint_names))

    def _match_joints(self, names):
        index = {name: i for i, name in enumerate(names)}
        missing = [name for name in self.estimator.chain.joint_names if name not in index]
        if missing:
            self.get_logger().warning(
                f"joint states without the chain joint(s) {', '.join(missing)} are ignored")
            return None
        return np.array([index[name] for name in self.estimator.chain.joint_names])

    def _publish(self, stamp, out):
        def wrench(values):
            msg = WrenchStamped()
            msg.header.stamp, msg.header.frame_id = stamp, self.sensor_frame
            w = msg.wrench
            (w.force.x, w.force.y, w.force.z,
             w.torque.x, w.torque.y, w.torque.z) = (float(v) for v in values)
            return msg

        self.pub_unbiased.publish(wrench(out.unbiased))
        self.pub_external.publish(wrench(out.external))
        self.pub_bias.publish(
            _estimate(np.r_[out.bias, out.drift], out.bias_drift_cov, BIAS_COLUMNS))
        self.pub_gripper_params.publish(_params(out.gripper, out.gripper_cov))
        inertia = _inertia(stamp, self.sensor_frame, out.gripper)
        if inertia is not None:
            self.pub_gripper_inertia.publish(inertia)
        if out.held:
            self.pub_object_params.publish(_params(out.object, out.object_cov))
            inertia = _inertia(stamp, self.sensor_frame, out.object)
            if inertia is not None:
                self.pub_object_inertia.publish(inertia)


def _seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def _estimate(values, cov, columns):
    """n values and their covariance as an (n+1) x n Float64MultiArray (row 0: the values)."""
    n = len(values)
    msg = Float64MultiArray()
    msg.layout.dim = [
        MultiArrayDimension(label="rows: estimate, covariance", size=n + 1, stride=(n + 1) * n),
        MultiArrayDimension(label="cols: " + columns, size=n, stride=n),
    ]
    msg.data = np.vstack([values, cov]).ravel().tolist()
    return msg


def _params(theta, cov):
    """theta and its covariance as an 11x10 Float64MultiArray (row 0: theta)."""
    return _estimate(theta, cov, PARAMS_COLUMNS)


def _inertia(stamp, frame, theta):
    """theta as mass, CoM and inertia about the CoM; None if the mass is not positive."""
    if not theta[0] > 0:
        return None
    m, c, I = (x[0] for x in core.mass_com_inertia(np.asarray(theta)[None]))
    msg = InertiaStamped()
    msg.header.stamp, msg.header.frame_id = stamp, frame
    msg.inertia.m = float(m)
    msg.inertia.com.x, msg.inertia.com.y, msg.inertia.com.z = (float(v) for v in c)
    i = msg.inertia
    i.ixx, i.ixy, i.ixz, i.iyy, i.iyz, i.izz = (float(I[r, s]) for r, s in core.H_INDEX)
    return msg


def main(args=None):
    rclpy.init(args=args)
    node = None
    code = 0
    try:
        node = EstimatorNode()
        rclpy.spin(node)
    except (ConfigError, FatalError) as error:
        rclpy.logging.get_logger(NODE_NAME).fatal(str(error))
        code = 1
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
