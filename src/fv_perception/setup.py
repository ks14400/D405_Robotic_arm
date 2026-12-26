from glob import glob

from setuptools import find_packages, setup

package_name = "fv_perception"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages",
         ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Kshithij",
    maintainer_email="ks14400@users.noreply.github.com",
    description="SBS plate localizer: pure-CV core + dry-run ROS 2 node",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "plate_localizer_node = "
            "fv_perception.plate_localizer_node:main",
            "nest_tracker_node = "
            "fv_perception.nest_tracker_node:main",
        ],
    },
)
