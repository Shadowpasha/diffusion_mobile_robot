import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('diffuser_nav')
    default_rviz = os.path.join(pkg_share, 'rviz', 'diffuser_nav.rviz')

    mode_arg = DeclareLaunchArgument('mode', default_value='infer', description='collect (Nav2 recording) or infer (Diffuser policy)')
    repo_root_arg = DeclareLaunchArgument('repo_root', default_value='/home/wheeltec/ros2_ws/src/diffusion_mobile_robot', description='Path to diffusion_mobile_robot repository root')
    backend_arg = DeclareLaunchArgument('backend', default_value='onnx', description='Inference backend: onnx or pytorch')
    ddim_steps_arg = DeclareLaunchArgument('ddim_steps', default_value='10', description='Number of DDIM denoising steps')
    control_mode_arg = DeclareLaunchArgument('control_mode', default_value='waypoints', description='actions or waypoints')
    scoring_mode_arg = DeclareLaunchArgument('scoring_mode', default_value='physics', description='Candidate scoring mode: physics or original')
    dataset_path_arg = DeclareLaunchArgument('dataset_path', default_value='data/mobile_robot_dataset.npz', description='Path to Diffuser .npz dataset')
    use_rviz_arg = DeclareLaunchArgument('use_rviz', default_value='true', description='Launch RViz2 visualization')

    mode = LaunchConfiguration('mode')
    repo_root = LaunchConfiguration('repo_root')
    backend = LaunchConfiguration('backend')
    ddim_steps = LaunchConfiguration('ddim_steps')
    control_mode = LaunchConfiguration('control_mode')
    scoring_mode = LaunchConfiguration('scoring_mode')
    dataset_path = LaunchConfiguration('dataset_path')
    use_rviz = LaunchConfiguration('use_rviz')

    collector_node = Node(
        package='diffuser_nav',
        executable='nav2_collector',
        name='nav2_data_collector',
        output='screen',
        condition=IfCondition(PythonExpression(["'", mode, "' == 'collect'"])),
        parameters=[{
            'dataset_path': dataset_path,
            'n_lidar_beams': 48,
            'lidar_max_range': 6.0,
        }],
    )

    policy_node = Node(
        package='diffuser_nav',
        executable='diffuser_policy',
        name='diffuser_policy',
        output='screen',
        condition=IfCondition(PythonExpression(["'", mode, "' == 'infer'"])),
        parameters=[{
            'repo_root': repo_root,
            'backend': backend,
            'ddim_steps': ddim_steps,
            'control_mode': control_mode,
            'scoring_mode': scoring_mode,
            'dataset_path': dataset_path,
            'n_lidar_beams': 48,
            'lidar_max_range': 6.0,
        }],
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', default_rviz],
        condition=IfCondition(use_rviz),
        output='screen',
    )

    return LaunchDescription([
        mode_arg,
        repo_root_arg,
        backend_arg,
        ddim_steps_arg,
        control_mode_arg,
        scoring_mode_arg,
        dataset_path_arg,
        use_rviz_arg,
        collector_node,
        policy_node,
        rviz_node,
    ])
