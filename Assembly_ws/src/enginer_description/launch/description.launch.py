import math
from pathlib import Path
from xml.parsers.expat import ExpatError

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.logging import get_logger
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def load_mount_config(path):
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise RuntimeError(f"读取安装配置失败：{path}：{error}") from error

    if not isinstance(config, dict) or type(config.get("calibrated")) is not bool:
        raise ValueError(f"{path}：calibrated 必须为 true 或 false")

    mappings = {}
    for section, prefix in [("arm_base_to_base_link", "base"),
                            ("platform_to_camera_optical", "camera")]:
        transform = config.get(section)
        if not isinstance(transform, dict):
            raise ValueError(f"{path}：缺少位姿配置 {section} 或格式错误")
        for field in ("xyz", "rpy"):
            values = transform.get(field)
            if (not isinstance(values, list) or len(values) != 3 or
                    not all(type(v) in (int, float) and math.isfinite(v) for v in values)):
                raise ValueError(f"{path}：{section}.{field} 必须是三个有限数值")
            mappings[f"{prefix}_{field}"] = " ".join(str(v) for v in values)
    return mappings, config["calibrated"]


def start_publisher(context, model_path):
    config_path = Path(LaunchConfiguration("mount_config").perform(context))
    mappings, calibrated = load_mount_config(config_path)
    if not calibrated:
        get_logger("enginer_description").warning(f"基座与相机外参仅供联调：{config_path}")
    try:
        description = xacro.process_file(str(model_path), mappings=mappings).toxml()
    except (OSError, ExpatError, xacro.XacroException) as error:
        raise RuntimeError(f"展开机械臂模型失败：{model_path}：{error}") from error

    return [Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[{"robot_description": ParameterValue(description, value_type=str)}],
    )]


def generate_launch_description():
    share_dir = Path(get_package_share_directory("enginer_description"))
    return LaunchDescription([
        DeclareLaunchArgument("mount_config", default_value=str(share_dir / "config" / "camera_mount.yaml")),
        OpaqueFunction(function=start_publisher, args=[share_dir / "urdf" / "enginer.urdf.xacro"]),
    ])
