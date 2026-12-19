"""Dry-run plate localizer. Publishes poses + RViz markers only.

    ros2 launch fv_perception plate_localizer.launch.py

Defaults match realsense-ros 4.x topic names (camera_namespace=camera,
camera_name=camera). Older releases drop one 'camera/' level — override
the *_topic args if `ros2 topic list` shows different names.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    args = [
        DeclareLaunchArgument(
            "color_topic", default_value="/camera/camera/color/image_raw"),
        DeclareLaunchArgument(
            "depth_topic",
            default_value="/camera/camera/aligned_depth_to_color/image_raw"),
        DeclareLaunchArgument(
            "info_topic", default_value="/camera/camera/color/camera_info"),
        DeclareLaunchArgument("depth_scale", default_value="0.001"),
        DeclareLaunchArgument("tol_mm", default_value="6.0"),
        DeclareLaunchArgument("max_hz", default_value="5.0"),
    ]
    node = Node(
        package="fv_perception",
        executable="plate_localizer_node",
        name="plate_localizer",
        output="screen",
        parameters=[{
            "color_topic": LaunchConfiguration("color_topic"),
            "depth_topic": LaunchConfiguration("depth_topic"),
            "info_topic": LaunchConfiguration("info_topic"),
            "depth_scale": LaunchConfiguration("depth_scale"),
            "tol_mm": LaunchConfiguration("tol_mm"),
            "max_hz": LaunchConfiguration("max_hz"),
        }],
    )
    return LaunchDescription(args + [node])
