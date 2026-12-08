import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg_diffuser = get_package_share_directory('diffuser_nav')
    pkg_slam = get_package_share_directory('slam_toolbox')
    pkg_wheeltec = get_package_share_directory('turn_on_wheeltec_robot')
    wheeltec_launch_dir = os.path.join(pkg_wheeltec, 'launch')
    default_slam_params = os.path.join(pkg_diffuser, 'config', 'slam_toolbox_params.yaml')
    default_rviz = os.path.join(pkg_diffuser, 'rviz', 'diffuser_nav.rviz')

    use_slam_arg = DeclareLaunchArgument(
        'use_slam', default_value='true',
        description='Run slam_toolbox for drift-free map->odom_combined localization (false = odometry only)'
    )
    use_camera_arg = DeclareLaunchArgument(
        'use_camera', default_value='false',
        description='Also launch Astra RGB-D camera'
    )
    use_rviz_arg = DeclareLaunchArgument(
        'use_rviz', default_value='true',
        description='Launch RViz2 visualization'
    )
    backend_arg = DeclareLaunchArgument(
        'backend', default_value='onnx',
        description='Inference backend: onnx or pytorch'
    )
    ddim_steps_arg = DeclareLaunchArgument(
        'ddim_steps', default_value='10',
        description='Number of DDIM denoising steps'
    )
    control_mode_arg = DeclareLaunchArgument(
        'control_mode', default_value='waypoints',
        description='actions or waypoints'
    )
    scoring_mode_arg = DeclareLaunchArgument(
        'scoring_mode', default_value='physics',
        description='Candidate scoring mode: physics or original'
    )
    max_linear_vel_arg = DeclareLaunchArgument(
        'max_linear_vel', default_value='0.15',
        description='Maximum linear velocity (m/s)'
    )
    max_angular_vel_arg = DeclareLaunchArgument(
        'max_angular_vel', default_value='0.7',
        description='Maximum angular velocity (rad/s)'
    )

    use_slam = LaunchConfiguration('use_slam')
    use_camera = LaunchConfiguration('use_camera')
    use_rviz = LaunchConfiguration('use_rviz')
    backend = LaunchConfiguration('backend')
    ddim_steps = LaunchConfiguration('ddim_steps')
    control_mode = LaunchConfiguration('control_mode')
    scoring_mode = LaunchConfiguration('scoring_mode')
    max_linear_vel = LaunchConfiguration('max_linear_vel')
    max_angular_vel = LaunchConfiguration('max_angular_vel')

    global_frame = PythonExpression([
        "'map' if '", use_slam, "' == 'true' else 'odom_combined'"
    ])

    wheeltec_robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(wheeltec_launch_dir, 'turn_on_wheeltec_robot.launch.py')),
    )

    wheeltec_lidar = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(wheeltec_launch_dir, 'wheeltec_lidar.launch.py')),
    )

    wheeltec_camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(wheeltec_launch_dir, 'wheeltec_camera.launch.py')),
        condition=IfCondition(use_camera),
    )

    slam_mapping = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg_slam, 'launch', 'online_async_launch.py')),
        launch_arguments={'use_sim_time': 'false', 'slam_params_file': default_slam_params}.items(),
        condition=IfCondition(use_slam),
    )

    policy_node = Node(
        package='diffuser_nav',
        executable='diffuser_policy',
        name='diffuser_policy',
        output='screen',
        parameters=[{
            'repo_root': '/home/wheeltec/ros2_ws/src/diffusion_mobile_robot',
            'backend': backend,
            'ddim_steps': ddim_steps,
            'control_mode': control_mode,
            'scoring_mode': scoring_mode,
            'dataset_path': 'data/mobile_robot_dataset.npz',
            'global_frame': global_frame,
            'max_linear_vel': max_linear_vel,
            'max_angular_vel': max_angular_vel,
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
        use_slam_arg,
        use_camera_arg,
        use_rviz_arg,
        backend_arg,
        ddim_steps_arg,
        control_mode_arg,
        scoring_mode_arg,
        max_linear_vel_arg,
        max_angular_vel_arg,
        wheeltec_robot,
        wheeltec_lidar,
        wheeltec_camera,
        slam_mapping,
        policy_node,
        rviz_node,
    ])
