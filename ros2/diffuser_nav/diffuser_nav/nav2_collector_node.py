import math
import os
import numpy as np

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist, Point
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, TransformListener, TransformException

from .obs_utils import (
    yaw_from_quaternion,
    resample_laserscan,
    build_observation,
    twist_to_action,
    append_episodes_to_npz,
)


class Nav2DataCollectorNode(Node):
    """
    Records Nav2-driven navigation episodes into Diffuser's .npz dataset format.
    Workflow:
      1. Launch your robot / Gazebo / Nav2 stack and RViz2.
      2. Send goals normally via RViz2 '2D Goal Pose' (/goal_pose) or Nav2.
      3. This node records 59-dim observations and normalized 2D actions while Nav2
         drives, visualizes the recorded path & 48-beam LiDAR in RViz2, and appends
         successful episodes to data/mobile_robot_dataset.npz.
    """

    def __init__(self):
        super().__init__('nav2_data_collector')

        self.declare_parameter('dataset_path', 'data/mobile_robot_dataset.npz')
        self.declare_parameter('global_frame', 'map')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('goal_topic', '/goal_pose')
        self.declare_parameter('odom_topic', '/odom_combined')
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('record_hz', 10.0)
        self.declare_parameter('n_lidar_beams', 48)
        self.declare_parameter('lidar_max_range', 6.0)
        self.declare_parameter('goal_threshold', 0.45)
        self.declare_parameter('max_episode_steps', 320)
        self.declare_parameter('min_episode_steps', 8)
        self.declare_parameter('max_linear_vel', 0.25)
        self.declare_parameter('max_angular_vel', 0.6)

        self.dataset_path = os.path.abspath(self.get_parameter('dataset_path').value)
        self.global_frame = self.get_parameter('global_frame').value
        self.base_frame = self.get_parameter('base_frame').value
        self.record_hz = float(self.get_parameter('record_hz').value)
        self.n_lidar_beams = int(self.get_parameter('n_lidar_beams').value)
        self.lidar_max_range = float(self.get_parameter('lidar_max_range').value)
        self.goal_threshold = float(self.get_parameter('goal_threshold').value)
        self.max_episode_steps = int(self.get_parameter('max_episode_steps').value)
        self.min_episode_steps = int(self.get_parameter('min_episode_steps').value)
        self.max_linear_vel = float(self.get_parameter('max_linear_vel').value)
        self.max_angular_vel = float(self.get_parameter('max_angular_vel').value)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.latest_odom = None
        self.latest_scan = None
        self.latest_cmd = Twist()
        self.active_goal = None

        self._ep_obs = []
        self._ep_act = []
        self._ep_rew = []
        self._ep_term = []
        self._ep_to = []
        self._prev_dist = None
        self.completed_episodes = []

        self.create_subscription(
            PoseStamped, self.get_parameter('goal_topic').value, self._goal_cb, 10
        )
        self.create_subscription(
            Odometry, self.get_parameter('odom_topic').value, self._odom_cb, 20
        )
        self.create_subscription(
            LaserScan, self.get_parameter('scan_topic').value, self._scan_cb, 10
        )
        self.create_subscription(
            Twist, self.get_parameter('cmd_vel_topic').value, self._cmd_cb, 20
        )

        self.path_pub = self.create_publisher(Path, '/diffuser/recorded_path', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/diffuser/markers', 10)

        self.create_service(Trigger, '~/save_dataset', self._save_srv_cb)
        self.create_service(Trigger, '~/cancel_episode', self._cancel_srv_cb)

        self.timer = self.create_timer(1.0 / self.record_hz, self._record_step)
        self.get_logger().info(
            f'Nav2DataCollector ready. Listening on {self.get_parameter("goal_topic").value}, '
            f'saving to {self.dataset_path}'
        )

    def _goal_cb(self, msg: PoseStamped):
        gx = float(msg.pose.position.x)
        gy = float(msg.pose.position.y)
        self.active_goal = np.array([gx, gy], dtype=np.float32)
        self._reset_episode_buffers()
        self.get_logger().info(f'Started recording Nav2 episode toward goal ({gx:.2f}, {gy:.2f})')

    def _odom_cb(self, msg: Odometry):
        self.latest_odom = msg

    def _scan_cb(self, msg: LaserScan):
        self.latest_scan = msg

    def _cmd_cb(self, msg: Twist):
        self.latest_cmd = msg

    def _reset_episode_buffers(self):
        self._ep_obs.clear()
        self._ep_act.clear()
        self._ep_rew.clear()
        self._ep_term.clear()
        self._ep_to.clear()
        self._prev_dist = None

    def _get_robot_pose(self):
        """Get (x, y, theta) in global_frame via TF, falling back to /odom."""
        try:
            tf = self.tf_buffer.lookup_transform(
                self.global_frame, self.base_frame, rclpy.time.Time()
            )
            x = float(tf.transform.translation.x)
            y = float(tf.transform.translation.y)
            theta = yaw_from_quaternion(tf.transform.rotation)
            return x, y, theta
        except TransformException:
            if self.latest_odom is None:
                return None
            p = self.latest_odom.pose.pose.position
            q = self.latest_odom.pose.pose.orientation
            return float(p.x), float(p.y), yaw_from_quaternion(q)

    def _record_step(self):
        if self.active_goal is None or self.latest_odom is None or self.latest_scan is None:
            return

        pose = self._get_robot_pose()
        if pose is None:
            return
        x, y, theta = pose
        v_fwd = float(self.latest_odom.twist.twist.linear.x)
        omega = float(self.latest_odom.twist.twist.angular.z)

        lidar_48 = resample_laserscan(self.latest_scan, self.n_lidar_beams, self.lidar_max_range)
        obs = build_observation(
            x, y, theta, v_fwd, omega,
            self.active_goal[0], self.active_goal[1],
            lidar_48,
        )
        act = twist_to_action(
            self.latest_cmd.linear.x, self.latest_cmd.angular.z,
            self.max_linear_vel, self.max_angular_vel,
        )

        dist = float(obs[8])
        progress = (self._prev_dist - dist) if self._prev_dist is not None else 0.0
        self._prev_dist = dist

        reached = dist <= self.goal_threshold
        timed_out = (len(self._ep_obs) + 1) >= self.max_episode_steps
        reward = progress * 5.0 + (20.0 if reached else -0.02)

        self._ep_obs.append(obs)
        self._ep_act.append(act)
        self._ep_rew.append([reward])
        self._ep_term.append([reached])
        self._ep_to.append([timed_out and not reached])

        self._publish_rviz(x, y, theta, lidar_48)

        if reached:
            if len(self._ep_obs) >= self.min_episode_steps:
                self._finalize_episode()
            else:
                self.get_logger().warn('Episode reached goal too quickly (< min_episode_steps), discarding.')
            self.active_goal = None
            self._reset_episode_buffers()
        elif timed_out:
            self.get_logger().warn('Nav2 episode timed out before reaching goal, discarding.')
            self.active_goal = None
            self._reset_episode_buffers()

    def _finalize_episode(self):
        ep = {
            'observations': np.asarray(self._ep_obs, dtype=np.float32),
            'actions': np.asarray(self._ep_act, dtype=np.float32),
            'rewards': np.asarray(self._ep_rew, dtype=np.float32),
            'terminals': np.asarray(self._ep_term, dtype=bool),
            'timeouts': np.asarray(self._ep_to, dtype=bool),
        }
        self.completed_episodes.append(ep)
        added_steps = append_episodes_to_npz(self.dataset_path, [ep])
        self.get_logger().info(
            f'Saved Nav2 episode ({len(self._ep_obs)} steps, total appended this session: '
            f'{len(self.completed_episodes)} episodes / {added_steps} transitions) -> {self.dataset_path}'
        )

    def _publish_rviz(self, x, y, theta, lidar_48):
        now = self.get_clock().now().to_msg()
        path_msg = Path()
        path_msg.header.stamp = now
        path_msg.header.frame_id = self.global_frame
        for ob in self._ep_obs:
            ps = PoseStamped()
            ps.header = path_msg.header
            ps.pose.position.x = float(ob[0])
            ps.pose.position.y = float(ob[1])
            ps.pose.position.z = 0.05
            ps.pose.orientation.w = 1.0
            path_msg.poses.append(ps)
        self.path_pub.publish(path_msg)

        markers = MarkerArray()
        goal_m = Marker()
        goal_m.header = path_msg.header
        goal_m.ns = 'diffuser_goal'
        goal_m.id = 0
        goal_m.type = Marker.SPHERE
        goal_m.action = Marker.ADD
        goal_m.pose.position.x = float(self.active_goal[0])
        goal_m.pose.position.y = float(self.active_goal[1])
        goal_m.pose.position.z = 0.15
        goal_m.pose.orientation.w = 1.0
        goal_m.scale.x = goal_m.scale.y = goal_m.scale.z = 0.35
        goal_m.color.g = 1.0
        goal_m.color.a = 0.9
        markers.markers.append(goal_m)

        rays = Marker()
        rays.header = path_msg.header
        rays.ns = 'diffuser_lidar_48'
        rays.id = 1
        rays.type = Marker.LINE_LIST
        rays.action = Marker.ADD
        rays.scale.x = 0.015
        rays.color.r = 1.0
        rays.color.g = 0.6
        rays.color.a = 0.55
        angles = theta + np.linspace(0.0, 2.0 * np.pi, self.n_lidar_beams, endpoint=False)
        for d, ang in zip(lidar_48, angles):
            p0 = Point(x=float(x), y=float(y), z=0.20)
            p1 = Point(x=float(x + d * math.cos(ang)), y=float(y + d * math.sin(ang)), z=0.20)
            rays.points.append(p0)
            rays.points.append(p1)
        markers.markers.append(rays)
        self.marker_pub.publish(markers)

    def _save_srv_cb(self, request, response):
        if len(self._ep_obs) >= self.min_episode_steps:
            self._finalize_episode()
            self.active_goal = None
            self._reset_episode_buffers()
            response.success = True
            response.message = f'Saved active episode to {self.dataset_path}'
        else:
            response.success = True
            response.message = f'All {len(self.completed_episodes)} completed episodes already saved to {self.dataset_path}'
        return response

    def _cancel_srv_cb(self, request, response):
        self.active_goal = None
        self._reset_episode_buffers()
        response.success = True
        response.message = 'Cancelled active recording episode.'
        return response


def main(args=None):
    rclpy.init(args=args)
    node = Nav2DataCollectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
