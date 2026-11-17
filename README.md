# ft_bias_payload_ros_estimator

A ROS 2 node that continuously estimates the bias of a wrist force-torque sensor, and its drift, together with the inertial parameters of the gripper and of grasped objects. It works on any serial robot whose URDF is published on `/robot_description`, and publishes:

- the **unbiased wrench** (measured wrench minus the bias), and
- the **external wrench** (also minus the gravity and inertial wrench of the payload), which is zero when nothing touches the gripper or the object;
- the gripper and object **mass, centre of mass and inertia**, with their covariance.

## Install

Requires ROS 2 Lyrical (or newer). In a colcon workspace:

```bash
cd ~/ws/src && git clone <this repository>
cd ~/ws
rosdep install --from-paths src --ignore-src -y
colcon build --packages-select ft_bias_payload_ros_estimator
source install/setup.bash
```

## Quick start

1. Make sure the URDF on `/robot_description` contains a link for the sensor
   ([below](#the-sensor-link)).
2. Write a configuration file with what differs from the defaults: usually the topics, the sensor
   link and the gripper. See `config/examples/` ([fr3_axia.yaml](src/ft_bias_payload_ros_estimator/config/examples/fr3_axia.yaml),
   [ur5e_ft300.yaml](src/ft_bias_payload_ros_estimator/config/examples/ur5e_ft300.yaml),
   [ur_eseries_wrist.yaml](src/ft_bias_payload_ros_estimator/config/examples/ur_eseries_wrist.yaml) for the
   built-in sensor of a UR e-Series):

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

## Inputs

| Topic (parameter)          | Type                         | Notes                                                    |
| -------------------------- | ---------------------------- | -------------------------------------------------------- |
| `topics.robot_description` | `std_msgs/String`            | transient local, as published by `robot_state_publisher` |
| `topics.joint_states`      | `sensor_msgs/JointState`     | position **and velocity**; matched by joint name         |
| `topics.wrench`            | `geometry_msgs/WrenchStamped` | the raw sensor wrench, in the sensor frame              |
| `topics.grasped`           | `std_msgs/Bool`              | true while an object is held                             |

- **Joint states** may list joints in any order and contain extra joints (gripper fingers). They
  must contain velocities: the node exits with an error otherwise.
- **Grasping**: each rising edge of `grasped` starts a new object, estimated from the object
  prior. When `grasped` is false, the object is ignored.
- **Stamps**: both filters take their time steps from the header stamps of their own stream,
  never from arrival times. Drivers must stamp each sample with its acquisition time (regular, increasing). Samples whose stamp is not after the previous one are dropped with a warning. The joint and wrench stamps are not paired: each wrench uses the latest joint estimate received.
- **Wrench sign**: drivers differ in which wrench they report. With the robot at rest and a load on the sensor, the measured force should point **along gravity** (the load pushes on the sensor); that is the default, `inverted_wrench: false`. If it points against gravity, set `inverted_wrench: true`. To check, zero the sensor without load, then attach a known mass and see which way the force changes. The output wrenches use the same convention as the input.

### The sensor link

The sensor frame (`sensor_frame`, or the `header.frame_id` of the wrench messages if empty) must be a link of the URDF, connected to the arm. If your description has none, add it with a fixed joint, for example in your xacro:

```xml
<link name="ft_sensor"/>
<joint name="flange_to_ft_sensor" type="fixed">
  <parent link="tool0"/>
  <child link="ft_sensor"/>
  <origin xyz="0 0 0.037" rpy="0 0 0"/>   <!-- the sensor frame relative to the flange -->
</joint>
```

The node walks the URDF from `base_frame` (default: the root link) to the sensor; revolute,
continuous and prismatic joints are supported on that path. `gravity` is expressed in
`base_frame`.

## Calibration

At startup and on `~/recalibrate`, the node assumes for `calibration.duration` seconds that the robot is still, that nothing is grasped and that nothing touches the sensor. It then initialises the bias from the mean wrench, split between the bias and the gripper according to their priors.

If a joint moves faster than `calibration.max_joint_speed`, the window restarts (with a warning). `calibration.duration: 0` skips the calibration.

With `calibration.estimate_noise: true`, the calibration also measures the noise of the joint positions and velocities and of the wrench, and uses it instead of the configured values (`joint_filter.position_sd`, `joint_filter.velocity_sd`, `sensor.noise_variance`). Use it for the joints of a new arm; for the wrench it usually gives values too small (see
[Tuning](#tuning)).

At rest, the bias and the payload's weight cannot be told apart, so with an unknown gripper the initial gripper estimate can be far off, even a negative mass. It converges once the wrist rotates. An object held during the calibration ends up in the gripper and bias estimates.

## Outputs

All under the node's namespace (default node name `ft_bias_payload_estimator`), one message per wrench sample in `RUNNING`, with the wrench's stamp and the sensor frame.

| Topic               | Type                          | Content                                                        |
| ------------------- | ----------------------------- | -------------------------------------------------------------- |
| `~/wrench_unbiased` | `geometry_msgs/WrenchStamped` | measured wrench minus the bias                                 |
| `~/wrench_external` | `geometry_msgs/WrenchStamped` | also minus the payload's gravity and inertial wrench           |
| `~/gripper_inertia` | `geometry_msgs/InertiaStamped` | gripper mass, CoM, inertia about the CoM; **not published while the estimated mass is ≤ 0** |
| `~/object_inertia`  | `geometry_msgs/InertiaStamped` | the same for the held object; only while grasped and the mass is > 0 |
| `~/gripper_params`  | `std_msgs/Float64MultiArray`  | 11×10: row 0 the parameters `[m, m cx, m cy, m cz, Ixx, Ixy, Ixz, Iyy, Iyz, Izz]` (inertia about the sensor origin), rows 1–10 their covariance |
| `~/object_params`   | `std_msgs/Float64MultiArray`  | the same for the held object; only while grasped               |

Service: `~/recalibrate` (`std_srvs/Trigger`) restarts the calibration and the whole estimation.

## Parameters

Every parameter, with its default and a comment, is in
[config/defaults.yaml](src/ft_bias_payload_ros_estimator/config/defaults.yaml). A configuration file only needs what differs. Unknown names are rejected at startup, which catches typos. The ones you are most likely to set:

| Parameter                       | Default            | Meaning                                                      |
| ------------------------------- | ------------------ | ------------------------------------------------------------ |
| `sensor_frame`, `base_frame`    | `""`               | URDF links; `""` = the wrench's `frame_id`, the URDF root    |
| `topics.*`                      | see defaults       | input and output topics                                      |
| `inverted_wrench`               | `false`            | wrench sign ([Inputs](#inputs))                              |
| `calibration.duration`          | `5.0`              | s; `0` = no calibration                                      |
| `calibration.estimate_noise`    | `false`            | measure the noise below during calibration                   |
| `gripper.*`, `object.*`         | unknown, sd 2 kg   | priors ([below](#gripper-and-object-priors))                 |
| `sensor.drift_rate_bound`       | `[0.15, 0.006]`    | largest expected drift rate, N/min and N m/min               |
| `sensor.noise_variance`         | `[0.09 ×3, 9e-4 ×3]` | wrench error variances, N² and N²m²                        |
| `joint_filter.position_sd`, `velocity_sd` | `2.5e-5`, `2.5e-3` | joint measurement noise, rad and rad/s           |
| `motion_gate.*`                 | 0.005 m/s, 0.02 rad/s, 0.3 s | when the sensor counts as moving                   |

### Gripper and object priors

A prior is a mass, a CoM and an inertia about the CoM, given in `frame` (default: the sensor
frame), with standard deviations for the mass, the first moment (mass × CoM) and the inertia. `frame` can be any link rigidly attached to the sensor through fixed joints, above it (the flange) or below it (a tool frame). A frame beyond a movable joint is rejected.

- **Unknown** (default): zero mean, sd 2 kg, 0.2 kg m and 0.05 kg m². The parameters are
  identified from scratch.
- **Known**: give the values with small sd, e.g. `sd: {mass: 0.01, first_moment: 0.001,
  inertia: 0.005}`. The filter only corrects them, and the bias converges faster.

The object prior applies at every grasp.

## Tuning

- **Drift rate bound `r`** (`sensor.drift_rate_bound`) and its time scale `τ`
  (`sensor.drift_tau`): the bias is a random walk whose rate may change by about `r` over `τ`. To measure `r`, leave the sensor at rest, unloaded, for an hour or more, and take the steepest slope of the raw wrench (forces in N/min, torques in N m/min). Larger values let the bias move faster, but make the estimates noisier.
- **Data-matrix error variances `v_ij`** (`data_error_variance`): how much the estimated joint kinematics corrupt the payload's predicted wrench. The default was characterised on a Franka FR3 with the default joint filter. It is a reasonable start on other arms of similar size. Increase it if the external wrench shows motion-correlated errors.
- **Sensor noise** (`sensor.noise_variance`): despite the name, this is the variance of the
  wrench errors the payload model does not explain while the arm moves, not only the sensor's noise at rest, which is typically 30 to 1000 times smaller. The default suits an ATI Axia80 on a Franka FR3. To tune it, move the arm with nothing held and no contact and take the variance of `~/wrench_external` per axis.
- **Joint noise** (`joint_filter.position_sd`, `velocity_sd`): the encoder noise. The default suits a Franka FR3; on another arm, measure it with `calibration.estimate_noise: true` and copy the logged values into your configuration.
- **Joint filter** (`joint_filter.jerk_psd`): how fast joint accelerations may change. The
  default suits typical manipulator motions with 1 kHz joint states.

## Replaying a bag

Play the bag with its clock and run the node on simulated time:

```bash
ros2 bag play my_bag --clock
ros2 launch ft_bias_payload_ros_estimator estimator.launch.py config:=config.yaml use_sim_time:=true
```

Include `/robot_description` in the recording (or publish it separately). The estimates only
depend on the message stamps, so a replay reproduces the live run, apart from samples dropped in transport.

## Performance

The node is Python, single-threaded. With 1 kHz joint states and 1 kHz wrenches on a recent
laptop CPU, it uses about 83% of one core. Most of the remaining time is rclpy's own message
handling.

## Development

The repository uses [pixi](https://pixi.sh) with RoboStack for a development environment (the package itself only needs a standard ROS install):

```bash
pixi run build        # colcon build --symlink-install
pixi run test         # colcon test, then the results
pixi run pytest       # the tests directly, without building; add -m "not slow" for the fast ones
```

`test_core_equivalence.py` compares the filters with the offline reference implementation of
the method on a stored synthetic run, and on a recorded run when `FT_BIAS_PAPER_CODE` and
`FT_BIAS_RUN` point to the reference code and the run.

## License

MIT
