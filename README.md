# ROS 2 Force-Torque Sensor Bias and Payload Identification

A ROS 2 node that continuously estimates the bias of a wrist force-torque sensor, and its drift, together with the inertial parameters of the gripper and of grasped objects. It works on any serial robot whose URDF is published on `/robot_description`, and publishes:

- the **unbiased wrench** (measured wrench minus the bias), and
- the **external wrench** (also minus the gravity and inertial wrench of the payload), which is zero when nothing touches the gripper or the object;
- the **bias** and its drift rate, with their covariance;
- the gripper and object **mass, centre of mass and inertia**, with their covariance.

![A Franka FR3 picks up, rocks and carries a wooden L block while the gripper and block parameters are estimated; 2x speed](docs/media/l_block_estimates_2x.gif)


Inputs, outputs and parameters of the node are detailed in the
[reference documentation](docs/README.md).

To reproduce the results of the accompanying paper, see
[Reproducing the paper's results](docs/experiments/experiments.md).

## Install

Requires ROS 2 Humble or newer (see [Tested environments](#tested-environments)). In a colcon workspace:

```bash
cd ~/ws/src && git clone <this repository>
cd ~/ws
rosdep install --from-paths src --ignore-src -y
colcon build --packages-select ft_bias_payload_ros_estimator
source install/setup.bash
```

Optionally, run the tests to check the install:

```bash
colcon test --packages-select ft_bias_payload_ros_estimator
colcon test-result --verbose
```

### Development install

For development, the repository provides a [pixi](https://pixi.sh) environment with ROS 2 Lyrical from RoboStack, so no system ROS install is needed:

```bash
git clone <this repository> && cd ft_bias_payload_ros_estimator
pixi run build        # colcon build --symlink-install
pixi run test         # colcon test, then the results
pixi run pytest       # the tests directly, without building; add -m "not slow" for the fast ones
```

The first `pixi run` creates the environment. To run the node from it, open a shell with `pixi shell` and `source install/setup.bash`.

## Quick start

1. Make sure the URDF on `/robot_description` contains a link for the sensor
   ([how to add one](docs/README.md#ft-sensor-reference-frame)).
2. Write a configuration file with what differs from the defaults: usually the topics, the sensor
   link and the gripper. See `config/examples/` ([fr3_axia.yaml](src/ft_bias_payload_ros_estimator/config/examples/fr3_axia.yaml),
   [ur5e_ft300.yaml](src/ft_bias_payload_ros_estimator/config/examples/ur5e_ft300.yaml),
   [ur_eseries_wrist.yaml](src/ft_bias_payload_ros_estimator/config/examples/ur_eseries_wrist.yaml) for the
   built-in sensor of a UR e-Series) and the [parameters](docs/README.md#parameters):

   ```yaml
   /**:
     ros__parameters:
       sensor_frame: ft_sensor
       topics:
         wrench: /my_sensor/wrench
         grasped: /my_gripper/grasped
   ```
3. With the robot **still, nothing grasped and nothing touching the sensor**, start the node:

   ```bash
   ros2 launch ft_bias_payload_ros_estimator estimator.launch.py config:=/path/to/config.yaml
   ```

The node logs its phases: `WAITING` (for the URDF, joint states and wrenches), `CALIBRATING`
(5 s by default), then `RUNNING`. Outputs start in `RUNNING`. The estimates improve as soon as the arm moves: rotations of the wrist separate the bias from the payload's weight.

The unbiased and external wrenches are published on `~/wrench_unbiased` and `~/wrench_external`; see [Outputs](docs/README.md#outputs) for the rest, and [Tuning](docs/README.md#tuning) to adapt the node to another arm or sensor.

## Tested environments

- ROS 2 Humble, Jazzy, Kilted, Lyrical and Rolling, on the official `ros:<distro>` Docker images with dependencies from rosdep only
- ROS 2 Lyrical from RoboStack (pixi, linux-64, Python 3.14)

## Performance

The node is Python, single-threaded. With 1 kHz joint states and 1 kHz wrenches on a recent
laptop CPU, it uses about 83% of one core. Most of the remaining time is rclpy's own message
handling.

## License

[MIT](LICENSE)
