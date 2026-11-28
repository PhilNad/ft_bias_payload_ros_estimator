# Reproducing the paper's results

This page reproduces Table I of the paper *Continuous Force-Torque Sensor Bias Estimation Integrated With Payload Identification* (P. Nadeau, M. A. Rogel Garcia and J. Kelly) accompanying this package. Rosbags of the experiments ran for the paper are provided in this [link](https://drive.google.com/file/d/11qaTCQAWkcY1CadYGbBGCUTgbcwS_exZ/view?usp=sharing). Every row is reproduced except the simulated one.

- [ROS2 bags](#ros2-bags)
- [Running the node live on a bag](#running-the-node-live-on-a-bag)
- [Quick version](#quick-version)
- [How the table is computed](#how-the-table-is-computed)


## ROS2 bags
To reproduce the results, [download](https://drive.google.com/file/d/11qaTCQAWkcY1CadYGbBGCUTgbcwS_exZ/view?usp=sharing) the bags and unzip the file in `data/`: 

   ```
   data/bags/
   ├── axia80_cuboid/   axia80_l_block/   axia80_tee_block/
   └── ft300_cuboid/    ft300_l_block/    ft300_tee_block/
   ```
Each bag contains data in MCAP format recorded from each run described below . A Franka FR3 with a Robotiq 2F-85 picks up a wooden block, rocks it, carries it and puts it down. The runs were made once with an ATI Axia80-M8 under the gripper, and once with a Robotiq FT 300-S. Each message is stored at the time of its stamp.

| Bag                | Sensor     | Block (mass)        | Duration | Size  |
| ------------------ | ---------- | ------------------- | -------- | ----- |
| `axia80_cuboid`    | Axia80-M8  | cuboid (162.3 g)    | 141 s    | 31 MB |
| `axia80_l_block`   | Axia80-M8  | L block (247.1 g)   | 178 s    | 38 MB |
| `axia80_tee_block` | Axia80-M8  | tee block (187.1 g) | 148 s    | 32 MB |
| `ft300_cuboid`     | FT 300-S   | cuboid              | 172 s    | 21 MB |
| `ft300_l_block`    | FT 300-S   | L block             | 171 s    | 21 MB |
| `ft300_tee_block`  | FT 300-S   | tee block           | 173 s    | 22 MB |

| Topic                | Type                          | Content                                                              |
| -------------------- | ----------------------------- | -------------------------------------------------------------------- |
| `/robot_description` | `std_msgs/String`             | the FR3's URDF with a link for the sensor (`axia` or `ft300`); transient local |
| `/joint_states`      | `sensor_msgs/JointState`      | joint positions and velocities, 1 kHz                                |
| `/axia/wrench`       | `geometry_msgs/WrenchStamped` | the Axia80-M8, 1 kHz (`axia80_*` bags)                               |
| `/fr3/wrench`        | `geometry_msgs/WrenchStamped` | the wrench the FR3 estimates from its joint torques, at the flange, 250 Hz (`axia80_*` bags) |
| `/ft300/wrench`      | `geometry_msgs/WrenchStamped` | the FT 300-S, 100 Hz (`ft300_*` bags)                                |
| `/gripper/grasped`   | `std_msgs/Bool`               | true while the block is held      

## Running the node live on a bag

Start the node with the parameter file of the row, then play the bag (as in [Replaying a bag](../README.md#replaying-a-bag)):

```bash
# terminal 1: the node
ros2 launch ft_bias_payload_ros_estimator estimator.launch.py \
    config:=$PWD/src/ft_bias_payload_ros_estimator/config/experiments/axia_normal.yaml use_sim_time:=true

# terminal 2: the estimates
ros2 topic echo /ft_bias_payload_estimator/object_inertia --field inertia.m

# terminal 3: the bag
ros2 bag play data/bags/axia80_cuboid --clock

```
The bags publish `/joint_states` and `/robot_description`: on a network shared with a real robot, set a spare `ROS_DOMAIN_ID` in the three terminals first.

Played in real time, some messages are lost between the player and the node, so the estimates are close to the offline ones but not identical.

### Running with Pixi

With pixi, open each terminal with `pixi shell` and `source install/setup.bash` after `pixi run build`. Use `ft300.yaml` with the `ft300_*` bags, and `axia_known.yaml` or `fr3_estimate.yaml` with the `axia80_*` bags.



## Quick version

1. Clone the repository and install [pixi](https://pixi.sh) (see the [development install](../../README.md#development-install)).
2. Run:

   ```bash
   pixi run reproduce-paper
   ```

Without pixi, in a shell where ROS 2 and the package's dependencies are available, the same script is `python3 src/ft_bias_payload_ros_estimator/ft_bias_payload_ros_estimator/reproduce.py`.

The script runs 39 replays of 20 to 100 s each, in parallel: about 4 minutes on 16 cores (`--jobs N` sets the number of processes). It then prints the table, each row above the paper's:

```
FT sensor         Experiment              Gripper e_m           e_c    Object e_m           e_c    Const. e_b          e_b'    Expon. e_b          e_b'
ATI Axia80-M8     Known theta_0  bags       2.0 ± 0.1     2.0 ± 0.5     5.7 ± 1.2     8.2 ± 6.8     0.4 ± 0.1    66.5 ± 8.9     1.2 ± 0.3  169.5 ± 11.2
                                 paper      2.0 ± 0.1     2.0 ± 0.5     5.7 ± 1.2     8.2 ± 6.8     0.4 ± 0.1    66.5 ± 8.9     1.2 ± 0.3  169.5 ± 11.2
                  Normal         bags       2.0 ± 0.1     2.0 ± 0.5     5.7 ± 1.2     8.1 ± 6.8     0.4 ± 0.1    66.9 ± 8.9     1.1 ± 0.3  170.5 ± 10.9
                                 paper      2.0 ± 0.1     2.0 ± 0.5     5.7 ± 1.2     8.1 ± 6.8     0.4 ± 0.1    66.9 ± 8.9     1.1 ± 0.3  170.5 ± 10.9
                  No D-hat       bags      17.4 ± 0.4     5.6 ± 0.1    32.3 ± 3.2   29.7 ± 11.0     0.3 ± 0.1   210.7 ± 4.6     1.2 ± 0.3 537.8 ± 115.6
                                 paper     17.4 ± 0.4     5.6 ± 0.1    32.3 ± 3.2   29.7 ± 11.0     0.3 ± 0.1   210.7 ± 4.6     1.2 ± 0.3 537.8 ± 115.6
Robotiq FT 300-S  Normal         bags      13.8 ± 0.3     8.2 ± 0.2    56.0 ± 1.8    32.6 ± 0.7     9.3 ± 1.0  138.2 ± 22.4     5.8 ± 0.9  311.0 ± 39.5
                                 paper     13.8 ± 0.3     8.2 ± 0.2    56.0 ± 1.8    32.6 ± 0.7     9.3 ± 1.0  138.2 ± 22.4     5.8 ± 0.9  311.0 ± 39.5
FR3 Estimate      Normal         bags      18.6 ± 1.2     3.5 ± 0.7   71.9 ± 25.7   78.7 ± 24.1            --            --            --            --
                                 paper     18.6 ± 1.2     3.5 ± 0.7   71.9 ± 25.7   78.7 ± 24.1            --            --            --            --

Every cell equals the paper's Table I.
```

All values are errors in %, the mean over the three blocks ± the sample standard deviation across them. `--csv FILE` also writes the errors and the estimated masses of every block.

This output was obtained in the repository's pixi environment (ROS 2 Lyrical from RoboStack, linux-64). Since these replays do not depend on timing, they reproduce the results deterministically.


## How the table is computed

[reproduce.py](../../paper/reproduce.py) reads each bag and feeds its messages, in the order of their time in the bag, to the `Estimator` class that the node's callbacks call, configured from a parameter file of [config/experiments/](../../src/ft_bias_payload_ros_estimator/config/experiments/). The files hold the parameters used for the experiments: the sensor frame and topic, no calibration phase, the joint noise of the FR3, and the noise settings of each sensor.

| Row of Table I                 | Bags       | Parameter file      | Wrench topic    |
| ------------------------------ | ---------- | ------------------- | --------------- |
| Axia80-M8, Known θ₀            | `axia80_*` | `axia_known.yaml`   | `/axia/wrench`  |
| Axia80-M8, Normal              | `axia80_*` | `axia_normal.yaml`  | `/axia/wrench`  |
| Axia80-M8, No D̂                | `axia80_*` | `axia_normal.yaml`  | `/axia/wrench`  |
| FT 300-S, Normal               | `ft300_*`  | `ft300.yaml`        | `/ft300/wrench` |
| FR3 Estimate, Normal           | `axia80_*` | `fr3_estimate.yaml` | `/fr3/wrench`   |

- **No D̂** is an ablation of the paper, not a setting of the node: the script replaces the joint filter with the measured joint positions and velocities, and accelerations from one backward difference of the velocities.
- **Gripper and Object columns**: errors of the estimated mass (e_m) and centre of mass (e_c, relative to the bounding box) at the last sample with the block held, against the weighed masses and measured centres of mass.
- **Constant and Exponential drift columns**: each bag is replayed twice more with a known bias drift added to the measured wrench (0.6 N/min and 0.024 N m/min, constant or decaying with a 120 s time constant). e_b is the relative RMS error of the response of the bias estimate, the injected replay minus the plain one, against the injected bias. e_b' is the relative RMS error of the drift-rate estimate against the injected rate plus the sensor's own drift. Both are taken over the samples with the block held.

