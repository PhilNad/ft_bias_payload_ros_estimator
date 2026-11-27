"""The node end to end: phases, outputs, grasp handling, convergence, recalibration."""

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import launch
import launch.actions
import launch_testing
import launch_testing.actions
import launch_testing.asserts
import launch_testing.markers
import numpy as np
import pytest
import rclpy
import yaml
from builtin_interfaces.msg import Time
from geometry_msgs.msg import InertiaStamped, WrenchStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import Trigger

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic as S  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
NS = "/ft_launch_test"
NODE = "/ft_bias_payload_estimator"
RATE = 100.0
SPEED = 2.0             # replay speed relative to the stamps
CALIBRATION = 1.0
GRASP = (5.0, 9.0)
EXTRA_JOINTS = ["fr3_finger_joint1", "fr3_finger_joint2"]


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    params = {"/**": {"ros__parameters": {
        "calibration": {"duration": CALIBRATION},
        "topics": {"robot_description": NS + "/robot_description",
                   "joint_states": NS + "/joint_states",
                   "wrench": NS + "/wrench",
                   "grasped": NS + "/grasped"},
    }}}
    path = Path(tempfile.mkdtemp()) / "params.yaml"
    path.write_text(yaml.safe_dump(params))
    env = {"PYTHONPATH": os.pathsep.join([str(PACKAGE), os.environ.get("PYTHONPATH", "")]),
           "PYTHONUNBUFFERED": "1"}
    node = launch.actions.ExecuteProcess(
        cmd=[sys.executable, "-m", "ft_bias_payload_ros_estimator.estimator_node",
             "--ros-args", "--params-file", str(path)],
        additional_env=env, output="screen")
    return launch.LaunchDescription([node, launch_testing.actions.ReadyToTest()]), {"node": node}


def stamp(t):
    sec = int(np.floor(t))
    return Time(sec=sec, nanosec=min(int(round((t - sec) * 1e9)), 999_999_999))


def seconds(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class TestEstimatorNode(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node("ft_launch_test_driver")
        cls.executor = SingleThreadedExecutor()
        cls.executor.add_node(cls.node)
        cls.thread = threading.Thread(target=cls.executor.spin, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.executor.shutdown()
        cls.node.destroy_node()
        rclpy.shutdown()

    def subscribe(self, msg_type, topic):
        received = []
        self.node.create_subscription(msg_type, NODE + "/" + topic, received.append, 1000)
        return received

    def test_estimation(self, proc_output):
        node = self.node
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        pub_urdf = node.create_publisher(String, NS + "/robot_description", latched)
        pub_joints = node.create_publisher(JointState, NS + "/joint_states", 100)
        pub_wrench = node.create_publisher(WrenchStamped, NS + "/wrench", 100)
        pub_grasp = node.create_publisher(Bool, NS + "/grasped", 10)
        out = {name: self.subscribe(t, name) for name, t in [
            ("wrench_unbiased", WrenchStamped), ("wrench_external", WrenchStamped),
            ("gripper_inertia", InertiaStamped), ("object_inertia", InertiaStamped),
            ("gripper_params", Float64MultiArray), ("object_params", Float64MultiArray),
            ("bias", Float64MultiArray)]}

        proc_output.assertWaitFor("WAITING for the robot description", timeout=30)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not all(
                p.get_subscription_count() for p in (pub_joints, pub_wrench, pub_grasp)):
            time.sleep(0.05)
        pub_urdf.publish(String(data=S.fr3_axia_urdf()))

        run = S.simulate(np.random.default_rng(11), rest=2.0, motion=10.0, rate=RATE,
                         grasp=GRASP)
        rng = np.random.default_rng(12)
        names = list(S.fr3_axia_chain().joint_names)
        start, t0 = time.monotonic(), run.tj[0]
        for t, kind, payload in S.messages(run):
            delay = start + (t - t0) / SPEED - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            if kind == 0:
                # Joint names in a random order, with extra joints.
                order = rng.permutation(len(names) + len(EXTRA_JOINTS))
                q = np.r_[payload[0], 0.04, 0.04][order]
                dq = np.r_[payload[1], 0.0, 0.0][order]
                msg = JointState(name=[(names + EXTRA_JOINTS)[i] for i in order],
                                 position=q.tolist(), velocity=dq.tolist())
                msg.header.stamp = stamp(t)
                pub_joints.publish(msg)
            elif kind == 1:
                pub_grasp.publish(Bool(data=bool(payload)))
            else:
                msg = WrenchStamped()
                msg.header.stamp, msg.header.frame_id = stamp(t), "axia"
                w = msg.wrench
                (w.force.x, w.force.y, w.force.z,
                 w.torque.x, w.torque.y, w.torque.z) = payload.tolist()
                pub_wrench.publish(msg)
        time.sleep(1.0)

        # Phases.
        proc_output.assertWaitFor("CALIBRATING for 1 s", timeout=5)
        proc_output.assertWaitFor("RUNNING after calibrating", timeout=5)

        # Outputs only once running: the calibration spans 1 s of wrench stamps.
        unbiased = out["wrench_unbiased"]
        stamps = np.array([seconds(m) for m in unbiased])
        self.assertGreater(len(unbiased), 0.8 * RATE * (12.0 - CALIBRATION))
        self.assertGreaterEqual(stamps.min(), run.tw[0] + CALIBRATION - 1e-6)
        self.assertTrue(all(m.header.frame_id == "axia" for m in unbiased))

        # Object topics only while grasped (the grasp topic is not synchronised with the
        # wrenches: allow a few samples of latency).
        object_stamps = np.array([seconds(m) for m in out["object_inertia"]])
        self.assertGreater(len(object_stamps), 0.8 * RATE * (GRASP[1] - GRASP[0]))
        self.assertGreaterEqual(object_stamps.min(), t0 + GRASP[0])
        self.assertLessEqual(object_stamps.max(), t0 + GRASP[1] + 5 / RATE)
        self.assertLessEqual(len(out["object_params"]), len(object_stamps) + 5)

        # Parameter arrays: 11x10, estimate then covariance.
        params = out["gripper_params"][-1]
        self.assertEqual([(d.size, d.stride) for d in params.layout.dim], [(11, 110), (10, 10)])
        cov = np.array(params.data).reshape(11, 10)[1:]
        np.testing.assert_allclose(cov, cov.T)

        # Convergence.
        self.assertAlmostEqual(out["gripper_inertia"][-1].inertia.m, 1.3, delta=0.03)
        self.assertAlmostEqual(out["gripper_inertia"][-1].inertia.com.z, 0.05, delta=0.003)
        self.assertAlmostEqual(out["object_inertia"][-1].inertia.m, 0.4, delta=0.03)
        last = unbiased[-1]
        i = int(np.argmin(np.abs(run.tw - seconds(last))))
        w = last.wrench
        bias = -(run.wrench[i] - [w.force.x, w.force.y, w.force.z,
                                  w.torque.x, w.torque.y, w.torque.z])
        np.testing.assert_allclose(bias[:3], run.bias[i, :3], atol=0.3)
        np.testing.assert_allclose(bias[3:], run.bias[i, 3:], atol=0.03)

        # Bias array: 13x12, the bias and drift rate then their covariance. The measured wrench
        # minus the bias is the unbiased wrench (the array has no stamp to pair them exactly:
        # the tolerance allows a few samples between the two last messages).
        self.assertGreater(len(out["bias"]), 0.8 * len(unbiased))
        published = out["bias"][-1]
        self.assertEqual([(d.size, d.stride) for d in published.layout.dim],
                         [(13, 156), (12, 12)])
        published = np.array(published.data).reshape(13, 12)
        np.testing.assert_allclose(published[0, :6], -bias, atol=1e-2)
        np.testing.assert_allclose(published[1:], published[1:].T)
        self.assertTrue(np.all(np.diag(published[1:]) > 0))

        # Recalibration.
        client = node.create_client(Trigger, NODE + "/recalibrate")
        self.assertTrue(client.wait_for_service(timeout_sec=5))
        # call_async and a deadline, not call(timeout_sec=...), which Humble lacks.
        future = client.call_async(Trigger.Request())
        deadline = time.monotonic() + 5
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(future.done())
        result = future.result()
        self.assertTrue(result.success)
        self.assertEqual(result.message, "CALIBRATING")


@launch_testing.post_shutdown_test()
class TestExit(unittest.TestCase):

    def test_exit_code(self, proc_info, node):
        launch_testing.asserts.assertExitCodes(proc_info, process=node)
