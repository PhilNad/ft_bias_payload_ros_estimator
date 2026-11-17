"""config: defaults, validation, priors, and agreement with the configuration of the recorded runs."""

from pathlib import Path

import numpy as np
import pytest
import yaml

import harness as H
import synthetic as S
from ft_bias_payload_ros_estimator import core
from ft_bias_payload_ros_estimator.config import (
    DEFAULTS, FLAT_DEFAULTS, Config, ConfigError, initial_covariance, load_param_file,
    resolve_priors)
from ft_bias_payload_ros_estimator.urdf_chain import RobotModel

PACKAGE = Path(__file__).resolve().parents[1]
DATA = PACKAGE / "test" / "data"
DEFAULTS_YAML = PACKAGE / "config" / "defaults.yaml"
EXAMPLES = PACKAGE / "config" / "examples"

@pytest.fixture(scope="module")
def fr3_axia():
    """The FR3 with an Axia80 link on its flange (46.4 mm along z, rotated by pi/2 about z)."""
    return RobotModel(S.fr3_axia_urdf())


def write_params(tmp_path, params):
    path = tmp_path / "user.yaml"
    path.write_text(yaml.safe_dump({"/**": {"ros__parameters": params}}))
    return path


# Defaults ------------------------------------------------------------------------------------

def test_defaults_yaml_lists_every_default():
    assert load_param_file(DEFAULTS_YAML) == FLAT_DEFAULTS


def test_empty_user_file_resolves_to_the_defaults(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("/**:\n  ros__parameters: {}\n")
    config = Config.from_params(load_param_file(path))
    assert config.describe() == Config.from_params({}).describe()
    np.testing.assert_array_equal(config.noise_variance, [0.09] * 3 + [9e-4] * 3)
    position_sd, velocity_sd = config.joint_sd(7)
    np.testing.assert_array_equal(position_sd, np.full(7, 2.5e-5))
    np.testing.assert_array_equal(velocity_sd, np.full(7, 2.5e-3))
    assert config.calibration_duration == 5.0 and not config.estimate_noise
    np.testing.assert_array_equal(config.jerk_psd_per_joint(7), np.full(7, 2.5e-5))


def test_nested_and_node_specific_sections_are_read(tmp_path):
    path = tmp_path / "user.yaml"
    path.write_text(yaml.safe_dump({
        "/**": {"ros__parameters": {"sensor": {"drift_tau": 300.0}}},
        "/ft_bias": {"ros__parameters": {"gripper": {"sd": {"mass": 0.1}}}},
    }))
    assert load_param_file(path) == {"sensor.drift_tau": 300.0, "gripper.sd.mass": 0.1}


def test_defaults_match_the_recorded_runs_configuration():
    """With the defaults (unknown gripper), the filter quantities are those of the replays."""
    data = np.load(H.FIXTURE)
    setup = H.fixture_setup(data)
    config = Config.from_params({})
    Qb, _ = config.drift()
    np.testing.assert_allclose(Qb, setup["covQ"], rtol=1e-15)
    np.testing.assert_array_equal(config.data_error_variance, setup["covSigmad"])
    np.testing.assert_array_equal(config.data_error_matrix(),
                                  core.data_error_variances(setup["covSigmad"]))
    fr3 = RobotModel((DATA / "fr3.urdf").read_text())
    priors = resolve_priors(config, fr3, "fr3_link8")
    np.testing.assert_array_equal(priors.theta0, setup["theta0"])
    np.testing.assert_array_equal(priors.object_mean, setup["object_prior_mean"])
    np.testing.assert_allclose(priors.object_variance, setup["object_prior_cov"], rtol=1e-15)
    np.testing.assert_allclose(initial_covariance(config, priors), setup["P_init"], rtol=1e-15)


def test_wrench_convention():
    """The ATI Axia80 and Robotiq FT 300-S drivers of the recorded runs need no inversion; the
    FR3's own wrench estimate does."""
    assert Config.from_params({}).wrench_sign == -1.0
    assert Config.from_params({"inverted_wrench": True}).wrench_sign == 1.0
    E = H.load_estimate()
    if E is not None:
        assert E.SOURCES["axia"]["sign"] == E.SOURCES["ft300"]["sign"] == -1.0
        assert E.SOURCES["franka_tau"]["sign"] == 1.0


# Priors --------------------------------------------------------------------------------------

def test_prior_round_trips_through_mass_com_inertia():
    rng = np.random.default_rng(3)
    for _ in range(20):
        mass = rng.uniform(0.1, 3.0)
        com = rng.uniform(-0.2, 0.2, 3)
        A = rng.normal(size=(3, 3)) * 0.01
        I_com = A @ A.T + 1e-4 * np.eye(3)
        config = Config.from_params({
            "gripper.mass": mass, "gripper.com": com.tolist(),
            "gripper.inertia": [I_com[r, s] for r, s in core.H_INDEX]})
        m, c, I = core.mass_com_inertia(config.gripper.theta()[None])
        assert m[0] == pytest.approx(mass, rel=1e-15)
        np.testing.assert_allclose(c[0], com, atol=1e-15)
        np.testing.assert_allclose(I[0], I_com, atol=1e-15)


AXIA_KNOWN_GRIPPER = {
    "gripper.frame": "fr3_link8", "gripper.mass": 1.3, "gripper.com": [0.0, 0.0, 0.0972],
    "gripper.sd.mass": 0.01, "gripper.sd.first_moment": 0.001, "gripper.sd.inertia": 0.005,
}


def test_known_gripper_in_flange_frame(fr3_axia):
    """The reference gripper (1.3 kg, CoM 97.2 mm along the flange z axis) seen by the Axia."""
    priors = resolve_priors(Config.from_params(AXIA_KNOWN_GRIPPER), fr3_axia, "axia")
    np.testing.assert_allclose(priors.theta0, core.point_mass(1.3, [0.0, 0.0, 0.0972 - 0.0464]),
                               atol=1e-15)
    np.testing.assert_allclose(priors.gripper_variance,
                               [1e-4, 1e-6, 1e-6, 1e-6] + [2.5e-5] * 6, rtol=1e-12)


@pytest.mark.skipif(H.load_estimate() is None, reason=f"paper code not found: {H.PAPER_CODE}")
def test_known_gripper_matches_reference_prior(fr3_axia):
    E = H.load_estimate()
    cfg = yaml.safe_load((E.CONFIG_DIR / "cuboid" / "payload_axia.yaml").read_text())
    E.set_gripper_prior(cfg, "known", "axia")
    priors = resolve_priors(Config.from_params(AXIA_KNOWN_GRIPPER), fr3_axia, "axia")
    np.testing.assert_allclose(priors.theta0, cfg["inertialParams"], rtol=0, atol=1e-15)
    np.testing.assert_allclose(priors.gripper_variance, cfg["payloadCovInit"][0:10], rtol=1e-12)


def test_prior_in_a_rotated_frame(fr3_axia):
    """An off-axis CoM and a full inertia given in the flange frame, against the explicit
    flange-to-sensor change of frame."""
    com_f = np.array([0.01, -0.02, 0.1])
    I_f = np.array([[0.004, 0.0003, -0.0002], [0.0003, 0.005, 0.0001], [-0.0002, 0.0001, 0.002]])
    config = Config.from_params({
        "object.frame": "fr3_link8", "object.mass": 0.7, "object.com": com_f.tolist(),
        "object.inertia": [I_f[r, s] for r, s in core.H_INDEX]})
    yaw = np.pi / 2
    R_fs = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    p_fs = np.array([0.0, 0.0, 0.0464])
    c = R_fs.T @ (com_f - p_fs)
    I = R_fs.T @ I_f @ R_fs + 0.7 * (c @ c * np.eye(3) - np.outer(c, c))
    expected = np.r_[0.7, 0.7 * c, [I[r, s] for r, s in core.H_INDEX]]
    priors = resolve_priors(config, fr3_axia, "axia")
    np.testing.assert_allclose(priors.object_mean, expected, atol=1e-15)


def test_prior_frame_beyond_a_movable_joint_is_rejected(fr3_axia):
    config = Config.from_params({"gripper.frame": "fr3_link6"})
    with pytest.raises(ConfigError, match="gripper.frame: .*'fr3_joint7' \\(revolute\\)"):
        resolve_priors(config, fr3_axia, "axia")
    config = Config.from_params({"object.frame": "tcp"})
    with pytest.raises(ConfigError, match="object.frame: frame 'tcp' is not a link"):
        resolve_priors(config, fr3_axia, "axia")


# Validation ----------------------------------------------------------------------------------

@pytest.mark.parametrize("params, message", [
    ({"sensor.noise_varianc": [1.0] * 6}, "unknown parameter\\(s\\): sensor.noise_varianc"),
    ({"gravity": [0.0, -9.81]}, "gravity: expected 3 values, got 2"),
    ({"sensor.noise_variance": [0.1] * 5}, "sensor.noise_variance: expected 6 values, got 5"),
    ({"data_error_variance": [0.1] * 35}, "data_error_variance: expected 36 values, got 35"),
    ({"gripper.com": [0.0, 0.1]}, "gripper.com: expected 3 values, got 2"),
    ({"object.inertia": [0.0] * 5}, "object.inertia: expected 6 values, got 5"),
    ({"gripper.mass": -1.0}, "gripper.mass: must be >= 0.0, got -1.0"),
    ({"sensor.noise_variance": [0.1] * 5 + [0.0]}, "sensor.noise_variance\\[5\\]: must be > 0"),
    ({"joint_filter.jerk_psd": "fast"}, "joint_filter.jerk_psd: expected a list of numbers"),
    ({"calibration.duration": True}, "calibration.duration: expected a number, got True"),
    ({"inverted_wrench": 1}, "inverted_wrench: expected true or false, got 1"),
    ({"calibration.estimate_noise": "yes"},
     "calibration.estimate_noise: expected true or false, got 'yes'"),
    ({"sensor.noise_variance": []}, "sensor.noise_variance: expected 6 values, got 0"),
    ({"topics.wrench": ""}, "topics.wrench: expected a non-empty string"),
    ({"sensor.drift_tau": 0.0}, "sensor.drift_tau: must be > 0.0"),
])
def test_invalid_values_are_rejected(params, message):
    with pytest.raises(ConfigError, match=message):
        Config.from_params(params)


def test_per_joint_values():
    config = Config.from_params({"joint_filter.position_sd": 1e-5,
                                 "joint_filter.velocity_sd": [1e-3] * 7,
                                 "joint_filter.jerk_psd": [1e-5, 2e-5, 3e-5]})
    position_sd, velocity_sd = config.joint_sd(7)
    np.testing.assert_array_equal(position_sd, [1e-5] * 7)
    np.testing.assert_array_equal(velocity_sd, [1e-3] * 7)
    np.testing.assert_array_equal(config.jerk_psd_per_joint(3), [1e-5, 2e-5, 3e-5])
    with pytest.raises(ConfigError, match="jerk_psd: expected one value or 7 \\(one per joint\\)"):
        config.jerk_psd_per_joint(7)
    with pytest.raises(ConfigError, match="velocity_sd: expected one value or 6"):
        config.joint_sd(6)


def test_estimating_the_noise_requires_a_calibration():
    with pytest.raises(ConfigError, match="estimate_noise needs a calibration"):
        Config.from_params({"calibration.duration": 0.0, "calibration.estimate_noise": True})
    assert Config.from_params({"calibration.duration": 0.0}).calibration_duration == 0.0


def test_section_without_ros_parameters_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("/**:\n  gravity: [0, 0, -9.81]\n")
    with pytest.raises(ConfigError, match="section '/\\*\\*' has no 'ros__parameters'"):
        load_param_file(path)


def test_describe_lists_every_parameter():
    text = Config.from_params({}).describe()
    assert "estimate_noise: False" in text and "velocity_sd: [0.0025]" in text
    assert "gripper.sd_mass: 2.0" in text
    assert len(text.splitlines()) >= len(DEFAULTS)


# Example configurations -----------------------------------------------------------------------

@pytest.mark.parametrize("name", ["fr3_axia.yaml", "ur5e_ft300.yaml", "ur_eseries_wrist.yaml"])
def test_example_is_valid(name):
    Config.from_params(load_param_file(EXAMPLES / name))


def test_fr3_axia_example_resolves(fr3_axia):
    config = Config.from_params(load_param_file(EXAMPLES / "fr3_axia.yaml"))
    priors = resolve_priors(config, fr3_axia, config.sensor_frame)
    np.testing.assert_allclose(priors.theta0, core.point_mass(1.3, [0.0, 0.0, 0.0972 - 0.0464]),
                               atol=1e-15)


def test_ur5e_ft300_example_resolves():
    """The sensor link of the example's comment, added to the UR5e description."""
    xacro = pytest.importorskip("xacro")
    ament_index = pytest.importorskip("ament_index_python.packages")
    try:
        share = Path(ament_index.get_package_share_directory("ur_description"))
    except ament_index.PackageNotFoundError:
        pytest.skip("ur_description is not installed")
    urdf = xacro.process_file(str(share / "urdf" / "ur.urdf.xacro"),
                              mappings={"ur_type": "ur5e", "name": "ur"}).toxml()
    text = (EXAMPLES / "ur5e_ft300.yaml").read_text()
    snippet = "\n".join(line[4:] for line in text.splitlines() if line.startswith("#   "))
    model = RobotModel(urdf.replace("</robot>", snippet + "</robot>"))
    config = Config.from_params(load_param_file(EXAMPLES / "ur5e_ft300.yaml"))
    chain = model.chain(config.sensor_frame)
    assert len(chain.joint_names) == 6
    np.testing.assert_allclose(model.fixed_transform("tool0", "ft300")[:3, 3], [0, 0, 0.037])


def test_ur_eseries_wrist_example_resolves():
    """The example's sensor frame is a link of the stock UR description: no link to add."""
    xacro = pytest.importorskip("xacro")
    ament_index = pytest.importorskip("ament_index_python.packages")
    try:
        share = Path(ament_index.get_package_share_directory("ur_description"))
    except ament_index.PackageNotFoundError:
        pytest.skip("ur_description is not installed")
    urdf = xacro.process_file(str(share / "urdf" / "ur.urdf.xacro"),
                              mappings={"ur_type": "ur5e", "name": "ur"}).toxml()
    config = Config.from_params(load_param_file(EXAMPLES / "ur_eseries_wrist.yaml"))
    chain = RobotModel(urdf).chain(config.sensor_frame)
    assert len(chain.joint_names) == 6
    assert not config.inverted_wrench
