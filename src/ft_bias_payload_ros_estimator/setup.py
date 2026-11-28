from setuptools import find_packages, setup

package_name = "ft_bias_payload_ros_estimator"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", ["config/defaults.yaml"]),
        ("share/" + package_name + "/config/examples",
         ["config/examples/fr3_axia.yaml", "config/examples/ur5e_ft300.yaml",
          "config/examples/ur_eseries_wrist.yaml"]),
        ("share/" + package_name + "/config/experiments",
         ["config/experiments/axia_known.yaml", "config/experiments/axia_normal.yaml",
          "config/experiments/fr3_estimate.yaml", "config/experiments/ft300.yaml"]),
        ("share/" + package_name + "/launch", ["launch/estimator.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Philippe Nadeau",
    maintainer_email="philippe.nadeau@etsmtl.ca",
    description="Force-torque sensor bias and payload estimation",
    license="MIT",
    extras_require={"test": ["pytest"]},
    entry_points={"console_scripts": [
        "estimator_node = ft_bias_payload_ros_estimator.estimator_node:main",
    ]},
)
