import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_diffuser = get_package_share_directory('diffuser_nav')
    pkg_slam = get_package_share_directory('slam_toolbox')
    pkg_nav2 = get_package_share_directory('nav2_bringup')
    pkg_wheeltec = get_package_share_directory('turn_on_wheeltec_robot')

    wheeltec_launch_dir = os.path.join(pkg_wheeltec, 'launch')
    default_slam_params = os.path.join(pkg_diffuser, 'config', 'slam_toolbox_params.yaml')
    default_nav2_params = os.path.join(pkg_diffuser, 'config', 'nav2_params.yaml')
    default_rviz = os.path.join(pkg_diffuser, 'rviz', 'diffuser_nav.rviz')

    dataset_path_arg = DeclareLaunchArgument(
        'dataset_path',
        default_value='/home/wheeltec/ros2_ws/src/diffusion_mobile_robot/data/mobile_robot_dataset.npz',
        description='Path to Diffuser .npz dataset to append Nav2 episodes into'
    )
    use_rviz_arg = DeclareLaunchArgument(
        'use_rviz', default_value='true',
        description='Launch RViz2 visualization'
    )

    dataset_path = LaunchConfiguration('dataset_path')
    use_rviz = LaunchConfiguration('use_rviz')

    wheeltec_robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(wheeltec_launch_dir, 'turn_on_wheeltec_robot.launch.py')),
    )

    wheeltec_lidar = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(wheeltec_launch_dir, 'wheeltec_lidar.launch.py')),
    )

    slam_mapping = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg_slam, 'launch', 'online_async_launch.py')),
        launch_arguments={
            'use_sim_time': 'false',
            'slam_params_file': default_slam_params,
        }.items(),
    )

    nav2_navigation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg_nav2, 'launch', 'navigation_launch.py')),
        launch_arguments={
            'use_sim_time': 'false',
            'params_file': default_nav2_params,
        }.items(),
    )

    collector_node = Node(
        package='diffuser_nav',
        executable='nav2_collector',
        name='nav2_data_collector',
        output='screen',
        parameters=[{
            'dataset_path': dataset_path,
            'odom_topic': '/odom_combined',
            'max_linear_vel': 0.22,
            'max_angular_vel': 0.55,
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
        dataset_path_arg,
        use_rviz_arg,
        wheeltec_robot,
        wheeltec_lidar,
        slam_mapping,
        nav2_navigation,
        collector_node,
        rviz_node,
    ])
