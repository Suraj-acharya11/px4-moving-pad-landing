import math
import sys
import threading
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool, Float32


class PadController(Node):
    def __init__(self):
        super().__init__('pad_controller')

        # Runtime parameters (configurable via --ros-args -p ...)
        self.declare_parameter('path_type', 'road_loop')   # road_loop | road_straight | line | square | circle | custom | manual | record
        self.declare_parameter('speed', 0.30)              # m/s cap (gentle for precision landing)
        self.declare_parameter('size', 4.0)                # side length or radius (m)
        self.declare_parameter('reach_radius', 0.25)       # waypoint arrival tolerance (m)
        self.declare_parameter('loop', True)               # repeat waypoints forever
        self.declare_parameter('circle_segments', 24)      # points around circle
        self.declare_parameter('sample_dist', 0.45)        # min spacing when recording drag path (m)
        self.declare_parameter('waypoints', [0.0, 0.0, 4.0, 0.0, 4.0, 4.0])  # flat x,y list

        self.path_type = str(self.get_parameter('path_type').value).strip().lower()
        self.speed = float(self.get_parameter('speed').value)
        self.size = float(self.get_parameter('size').value)
        self.reach_radius = float(self.get_parameter('reach_radius').value)
        self.loop = bool(self.get_parameter('loop').value)
        self.circle_segments = int(self.get_parameter('circle_segments').value)
        self.sample_dist = float(self.get_parameter('sample_dist').value)
        raw_waypoints = list(self.get_parameter('waypoints').value)

        self.cmd_pub = self.create_publisher(Twist, '/model/landing_pad/cmd_vel', 10)
        self.odom_sub = self.create_subscription(
            Odometry, '/model/landing_pad/odometry', self.odom_callback, 10
        )

        self.origin_x = None
        self.origin_y = None
        self.current_x = None
        self.current_y = None

        self.recording = (self.path_type == 'record')
        self.recorded_waypoints = []
        self.record_lock = threading.Lock()
        self._input_thread = None

        if self.recording:
            self.waypoints = []
            self._start_record_listener()
        else:
            self.waypoints = self.build_waypoints(raw_waypoints)

        self.wp_index = 0
        self.finished = False
        self.paused = False

        # Live runtime control subscriptions (for pad_gui or CLI control)
        self.set_wp_sub = self.create_subscription(
            Path, '/landing_pad/set_waypoints', self.set_waypoints_callback, 10
        )
        self.set_paused_sub = self.create_subscription(
            Bool, '/landing_pad/set_paused', self.set_paused_callback, 10
        )
        self.set_speed_sub = self.create_subscription(
            Float32, '/landing_pad/set_speed', self.set_speed_callback, 10
        )
        self.set_loop_sub = self.create_subscription(
            Bool, '/landing_pad/set_loop', self.set_loop_callback, 10
        )

        self.timer = self.create_timer(0.1, self.control_loop)
        if self.recording:
            self.get_logger().info(
                'PadController in RECORD mode: no cmd_vel is being published. '
                'Drag landing_pad in Gazebo (Translate tool T) along the road, then press ENTER to loop.'
            )
        else:
            self.get_logger().info(
                f'PadController started: path_type={self.path_type}, '
                f'waypoints={len(self.waypoints)}, speed={self.speed:.2f} m/s, loop={self.loop}'
            )

    def _start_record_listener(self):
        def wait_for_finish():
            print(
                '\n=== DRAG-TO-SELECT RECORD MODE ===\n'
                '1. In Gazebo, select "landing_pad" and press T (Translate tool).\n'
                '   Tip: if VelocityControl resists dragging while playing, pause sim (Space),\n'
                '   drag the pad to the next point along the road, unpause briefly (or press "s"+Enter).\n'
                '2. Type "s" + ENTER to manually snapshot current pose (optional).\n'
                '3. Press ENTER (blank line) to lock the path and start looping smoothly.\n'
            )
            while rclpy.ok() and self.recording:
                try:
                    line = sys.stdin.readline()
                except Exception:
                    break
                if not line:
                    break
                text = line.strip().lower()
                if text == 's':
                    with self.record_lock:
                        if self.current_x is not None:
                            self.recorded_waypoints.append((self.current_x, self.current_y))
                            self.get_logger().info(
                                f'Snapshot WP {len(self.recorded_waypoints)-1}: '
                                f'({self.current_x:.2f}, {self.current_y:.2f})'
                            )
                        else:
                            self.get_logger().warn('No odometry received yet.')
                    continue

                with self.record_lock:
                    pts = list(self.recorded_waypoints)
                    if not pts and self.current_x is not None:
                        pts = [(0.0, 0.0), (self.current_x, self.current_y)]
                    if len(pts) < 2:
                        self.get_logger().warn(
                            f'Need at least 2 recorded waypoints (have {len(pts)}). '
                            'Drag the pad further along the road and press ENTER again.'
                        )
                        continue
                    self.waypoints = pts
                    self.wp_index = 0
                    self.loop = True
                    self.recording = False
                    self.get_logger().info(
                        f'Locked {len(pts)} waypoints! Starting continuous loop '
                        f'(speed={self.speed:.2f} m/s): '
                        + ', '.join(f'({x:.2f},{y:.2f})' for x, y in pts)
                    )
                    break

        self._input_thread = threading.Thread(target=wait_for_finish, daemon=True)
        self._input_thread.start()

    def prompt_manual_waypoints(self):
        print('\nChoose pad path:')
        print('  1) road_loop (matches pad_world.sdf asphalt loop)')
        print('  2) road_straight (along main south road lane)')
        print('  3) line')
        print('  4) square')
        print('  5) circle')
        print('  6) custom list (e.g. 0,0; 4,0; 4,6; -4,6)')
        print('  7) step-by-step interactive (blank line to finish)')
        choice = input('Enter 1-7: ').strip()

        try:
            if choice == '1':
                return [(0.0, 0.0), (8.0, 0.0), (8.0, 6.0), (-4.0, 6.0), (-4.0, 0.0)]
            if choice == '2':
                return [(0.0, 0.0), (8.0, 0.0), (-4.0, 0.0)]
            if choice == '3':
                s = float(input('Length (m) [4.0]: ').strip() or '4.0')
                return [(0.0, 0.0), (s, 0.0)]
            if choice == '4':
                s = float(input('Side length (m) [4.0]: ').strip() or '4.0')
                return [(0.0, 0.0), (s, 0.0), (s, s), (0.0, s)]
            if choice == '5':
                r = float(input('Radius (m) [2.5]: ').strip() or '2.5')
                n = max(6, int(input('Segments [24]: ').strip() or '24'))
                return [
                    (r * math.cos(2.0 * math.pi * i / n), r * math.sin(2.0 * math.pi * i / n))
                    for i in range(n)
                ]
            if choice == '6':
                raw = input('Waypoints: ').strip()
                pts = []
                for pair in raw.split(';'):
                    if ',' in pair:
                        x_s, y_s = pair.split(',', 1)
                        pts.append((float(x_s.strip()), float(y_s.strip())))
                return pts or [(0.0, 0.0)]
            if choice == '7':
                pts = []
                while True:
                    raw = input(f'WP {len(pts)} (x,y or blank): ').strip()
                    if not raw:
                        break
                    x_s, y_s = raw.split(',', 1)
                    pts.append((float(x_s.strip()), float(y_s.strip())))
                return pts or [(0.0, 0.0)]
        except ValueError as exc:
            self.get_logger().warn(f'Invalid manual input ({exc}); falling back to road_loop.')

        return [(0.0, 0.0), (8.0, 0.0), (8.0, 6.0), (-4.0, 6.0), (-4.0, 0.0)]

    def build_waypoints(self, raw_waypoints):
        if self.path_type == 'manual':
            return self.prompt_manual_waypoints()

        # Matches pad_world.sdf road_loop when landing_pad spawns at (4, 0, 0.25)
        if self.path_type == 'road_loop':
            return [(0.0, 0.0), (8.0, 0.0), (8.0, 6.0), (-4.0, 6.0), (-4.0, 0.0)]

        # Stays on main south road lane (y = 0, x in [0, 12] world ENU)
        if self.path_type == 'road_straight':
            return [(0.0, 0.0), (8.0, 0.0), (-4.0, 0.0)]

        if self.path_type == 'line':
            return [(0.0, 0.0), (self.size, 0.0)]

        if self.path_type == 'square':
            s = self.size
            return [(0.0, 0.0), (s, 0.0), (s, s), (0.0, s)]

        if self.path_type == 'circle':
            r = self.size
            n = max(6, self.circle_segments)
            return [
                (r * math.cos(2.0 * math.pi * i / n), r * math.sin(2.0 * math.pi * i / n))
                for i in range(n)
            ]

        if self.path_type == 'custom':
            pts = [
                (float(raw_waypoints[i]), float(raw_waypoints[i + 1]))
                for i in range(0, len(raw_waypoints) - 1, 2)
            ]
            return pts if pts else [(0.0, 0.0)]

        self.get_logger().warn(f'Unknown path_type "{self.path_type}", defaulting to road_loop.')
        return [(0.0, 0.0), (8.0, 0.0), (8.0, 6.0), (-4.0, 6.0), (-4.0, 0.0)]

    def odom_callback(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        if self.origin_x is None:
            self.origin_x = x
            self.origin_y = y
            self.get_logger().info(f'Origin locked at ({x:.2f}, {y:.2f}).')

        self.current_x = x - self.origin_x
        self.current_y = y - self.origin_y

        if self.recording:
            with self.record_lock:
                if not self.recorded_waypoints:
                    self.recorded_waypoints.append((self.current_x, self.current_y))
                    self.get_logger().info(
                        f'Recorded start WP 0: ({self.current_x:.2f}, {self.current_y:.2f})'
                    )
                else:
                    lx, ly = self.recorded_waypoints[-1]
                    if math.hypot(self.current_x - lx, self.current_y - ly) >= self.sample_dist:
                        self.recorded_waypoints.append((self.current_x, self.current_y))
                        self.get_logger().info(
                            f'Recorded WP {len(self.recorded_waypoints)-1}: '
                            f'({self.current_x:.2f}, {self.current_y:.2f})'
                        )

    def set_waypoints_callback(self, msg):
        pts = [
            (float(ps.pose.position.x), float(ps.pose.position.y))
            for ps in msg.poses
        ]
        if not pts:
            self.get_logger().warn('Ignored empty /landing_pad/set_waypoints Path.')
            return
        with self.record_lock:
            self.waypoints = pts
            self.wp_index = 0
            self.finished = False
            self.recording = False
        self.get_logger().info(
            f'Live waypoints updated ({len(pts)} pts): '
            + ', '.join(f'({x:.2f},{y:.2f})' for x, y in pts[:6])
            + (' ...' if len(pts) > 6 else '')
        )

    def set_paused_callback(self, msg):
        self.paused = bool(msg.data)
        if self.paused:
            self.stop_pad()
            self.get_logger().info('Pad PAUSED (zero cmd_vel published).')
        else:
            self.finished = False
            self.get_logger().info('Pad RESUMED.')

    def set_speed_callback(self, msg):
        new_speed = max(0.0, min(0.8, float(msg.data)))
        self.speed = new_speed
        self.get_logger().info(f'Pad speed set to {self.speed:.2f} m/s.')

    def set_loop_callback(self, msg):
        self.loop = bool(msg.data)
        if self.loop and self.finished:
            self.finished = False
            self.wp_index = 0
        self.get_logger().info(f'Pad loop set to {self.loop}.')

    def control_loop(self):
        # Never publish cmd_vel while recording drag path so VelocityControl doesn't fight the user
        if self.recording or self.current_x is None or not self.waypoints:
            return

        if self.paused:
            self.stop_pad()
            return

        if self.finished:
            return

        target_x, target_y = self.waypoints[self.wp_index]
        dx = target_x - self.current_x
        dy = target_y - self.current_y
        dist = math.hypot(dx, dy)

        cmd = Twist()

        if dist <= self.reach_radius:
            self.get_logger().info(
                f'WP {self.wp_index} ({target_x:.2f}, {target_y:.2f}) reached.'
            )
            self.wp_index += 1

            if self.wp_index >= len(self.waypoints):
                if self.loop:
                    self.wp_index = 0
                else:
                    self.cmd_pub.publish(cmd)
                    self.finished = True
                    self.get_logger().info('Path complete. Pad stopped.')
                    return

            target_x, target_y = self.waypoints[self.wp_index]
            dx = target_x - self.current_x
            dy = target_y - self.current_y
            dist = math.hypot(dx, dy)

        if dist > 1e-6:
            scale = min(self.speed, dist) / dist
            cmd.linear.x = dx * scale
            cmd.linear.y = dy * scale
            # Explicitly zero angular velocity so pad stays level and wobble-free
            cmd.angular.x = 0.0
            cmd.angular.y = 0.0
            cmd.angular.z = 0.0

        self.cmd_pub.publish(cmd)

    def stop_pad(self):
        self.cmd_pub.publish(Twist())


def main(args=None):
    rclpy.init(args=args)
    node = PadController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.stop_pad()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
