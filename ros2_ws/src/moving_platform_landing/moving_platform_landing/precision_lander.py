import math
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Int32
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleCommandAck,
    VehicleLocalPosition,
    VehicleStatus,
    VehicleLandDetected,
)


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


class PrecisionLander(Node):
    WAIT_TELEMETRY = 'WAIT_TELEMETRY'
    ARM_TAKEOFF = 'ARM_TAKEOFF'
    SEARCH_SCAN = 'SEARCH_SCAN'
    TRACK_PREDICT = 'TRACK_PREDICT'
    DESCEND_LAND = 'DESCEND_LAND'
    DISARMING = 'DISARMING'
    LANDED = 'LANDED'

    FORCE_DISARM_MAGIC = 21196.0  # Verified in PX4 Commander.cpp (allows disarm before land_detected)

    def __init__(self):
        super().__init__('precision_lander')

        # Parameters
        self.declare_parameter('search_alt', 5.5)            # m above ground (positive)
        self.declare_parameter('reacquire_alt', 3.5)         # climb target if marker lost during descent
        self.declare_parameter('pad_deck_height', 0.30)      # m ENU deck top (NED z = -0.30)
        self.declare_parameter('scan_length', 10.0)          # m sweep along road corridor
        self.declare_parameter('scan_speed', 1.2)            # m/s during search sweep
        self.declare_parameter('scan_along_east', True)      # Gazebo road runs along X (East = +Y_ned)
        self.declare_parameter('max_track_speed', 2.0)       # m/s cap during intercept/track
        self.declare_parameter('kp_xy', 0.9)                 # horizontal P gain
        self.declare_parameter('descent_rate', 0.35)         # m/s descent when aligned
        self.declare_parameter('final_descent_rate', 0.18)   # m/s below 1.0 m above deck
        self.declare_parameter('touchdown_alt', 0.22)        # m above deck top to trigger disarm
        self.declare_parameter('touchdown_xy_tol', 0.30)     # m max XY error for disarm
        self.declare_parameter('force_disarm_on_touchdown', True)  # SITL moving-pad shutoff (param2=21196)
        self.declare_parameter('coast_timeout', 1.5)         # s to coast on Kalman prediction
        self.declare_parameter('lock_detections', 4)         # consecutive visible ticks to lock
        self.declare_parameter('heading_wait_s', 6.0)        # wait gracefully for EKF heading
        self.declare_parameter('use_odom_fallback', False)   # default False: strictly vision-guided

        self.search_alt = float(self.get_parameter('search_alt').value)
        self.reacquire_alt = float(self.get_parameter('reacquire_alt').value)
        self.pad_deck_height = float(self.get_parameter('pad_deck_height').value)
        self.scan_length = float(self.get_parameter('scan_length').value)
        self.scan_speed = float(self.get_parameter('scan_speed').value)
        self.scan_along_east = bool(self.get_parameter('scan_along_east').value)
        self.max_track_speed = float(self.get_parameter('max_track_speed').value)
        self.kp_xy = float(self.get_parameter('kp_xy').value)
        self.descent_rate = float(self.get_parameter('descent_rate').value)
        self.final_descent_rate = float(self.get_parameter('final_descent_rate').value)
        self.touchdown_alt = float(self.get_parameter('touchdown_alt').value)
        self.touchdown_xy_tol = float(self.get_parameter('touchdown_xy_tol').value)
        self.force_disarm_on_touchdown = bool(self.get_parameter('force_disarm_on_touchdown').value)
        self.coast_timeout = float(self.get_parameter('coast_timeout').value)
        self.lock_detections = int(self.get_parameter('lock_detections').value)
        self.heading_wait_s = float(self.get_parameter('heading_wait_s').value)
        self.use_odom_fallback = bool(self.get_parameter('use_odom_fallback').value)

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Exact verified PX4 v1/v5/v2 DDS topics
        self.offboard_pub = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', px4_qos
        )
        self.sp_pub = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', px4_qos
        )
        self.cmd_pub = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command_v1', px4_qos
        )

        self.pos_sub = self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position_v1', self.local_pos_cb, px4_qos
        )
        self.status_sub = self.create_subscription(
            VehicleStatus, '/fmu/out/vehicle_status_v5', self.status_cb, px4_qos
        )
        self.land_sub = self.create_subscription(
            VehicleLandDetected, '/fmu/out/vehicle_land_detected', self.land_cb, px4_qos
        )
        self.ack_sub = self.create_subscription(
            VehicleCommandAck, '/fmu/out/vehicle_command_ack_v2', self.ack_cb, px4_qos
        )

        # ArUco tracker topics
        self.tgt_pose_sub = self.create_subscription(
            PoseStamped, '/landing_target/pose', self.tgt_pose_cb, 10
        )
        self.tgt_vel_sub = self.create_subscription(
            TwistStamped, '/landing_target/velocity', self.tgt_vel_cb, 10
        )
        self.tgt_vis_sub = self.create_subscription(
            Bool, '/landing_target/visible', self.tgt_vis_cb, 10
        )
        self.tgt_id_sub = self.create_subscription(
            Int32, '/landing_target/marker_id', self.tgt_id_cb, 10
        )

        if self.use_odom_fallback:
            self.pad_odom_sub = self.create_subscription(
                Odometry, '/model/landing_pad/odometry', self.pad_odom_cb, 10
            )
            self.get_logger().warn('use_odom_fallback=True: odometry fallback enabled for debug.')

        # Vehicle state
        self.local_pos = None
        self.vehicle_status = None
        self.landed_flag = False
        self.home_ned = None
        self.hold_yaw = 0.0

        # Target state (NED)
        self.tgt_pos = None        # (n, e)
        self.tgt_vel = (0.0, 0.0)  # (vn, ve)
        self.tgt_visible = False
        self.tgt_marker_id = -1
        self.last_tgt_wall = None
        self.odom_pos_ned = None
        self.odom_vel_ned = (0.0, 0.0)
        self.odom_origin_enu = None

        # State machine bookkeeping
        self.state = self.WAIT_TELEMETRY
        self.start_wall = time.monotonic()
        self.last_cmd_wall = 0.0
        self.last_log_wall = 0.0
        self.heartbeat_count = 0
        self.visible_streak = 0
        self.track_settle_ticks = 0
        self.scan_dir = 1.0
        self.scan_progress = 0.0
        self.last_tick_wall = time.monotonic()
        self.final_touchdown_info = None
        self.disarm_retries = 0

        self.timer = self.create_timer(0.05, self.control_loop)  # 20 Hz
        self.get_logger().info(
            f'PrecisionLander started: search_alt={self.search_alt:.1f} m, '
            f'scan_length={self.scan_length:.1f} m, use_odom_fallback={self.use_odom_fallback}'
        )

    def _px4_ts(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def local_pos_cb(self, msg):
        self.local_pos = msg
        if self.home_ned is None and msg.xy_valid and msg.z_valid:
            self.home_ned = (float(msg.x), float(msg.y), float(msg.z))
            self.hold_yaw = float(msg.heading)
            self.get_logger().info(
                f'Home NED locked at ({self.home_ned[0]:.2f}, {self.home_ned[1]:.2f}, {self.home_ned[2]:.2f}), '
                f'heading={math.degrees(self.hold_yaw):.1f} deg'
            )

    def status_cb(self, msg):
        self.vehicle_status = msg

    def land_cb(self, msg):
        self.landed_flag = bool(msg.landed)

    def ack_cb(self, msg):
        if msg.command in (
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
        ):
            self.get_logger().info(
                f'CMD ACK cmd={msg.command} result={msg.result} '
                f'(param1={msg.result_param1}, param2={msg.result_param2})'
            )

    def tgt_pose_cb(self, msg):
        self.tgt_pos = (float(msg.pose.position.x), float(msg.pose.position.y))
        self.last_tgt_wall = time.monotonic()

    def tgt_vel_cb(self, msg):
        self.tgt_vel = (float(msg.twist.linear.x), float(msg.twist.linear.y))

    def tgt_vis_cb(self, msg):
        self.tgt_visible = bool(msg.data)

    def tgt_id_cb(self, msg):
        self.tgt_marker_id = int(msg.data)

    def pad_odom_cb(self, msg):
        # Convert Gazebo ENU world (landing_pad starts at ~4, 0) to drone-relative NED
        ex = float(msg.pose.pose.position.x)
        ny = float(msg.pose.pose.position.y)
        vex = float(msg.twist.twist.linear.x)
        vny = float(msg.twist.twist.linear.y)
        self.odom_pos_ned = (ny, ex)
        self.odom_vel_ned = (vny, vex)

    def publish_offboard_mode(self, use_position=True, use_velocity=False):
        msg = OffboardControlMode()
        msg.timestamp = self._px4_ts()
        msg.position = bool(use_position)
        msg.velocity = bool(use_velocity)
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        self.offboard_pub.publish(msg)

    def publish_setpoint(self, pos=None, vel=None, yaw=None):
        nan = float('nan')
        msg = TrajectorySetpoint()
        msg.timestamp = self._px4_ts()
        if pos is not None:
            msg.position = [float(pos[0]), float(pos[1]), float(pos[2])]
        else:
            msg.position = [nan, nan, nan]
        if vel is not None:
            msg.velocity = [float(vel[0]), float(vel[1]), float(vel[2])]
        else:
            msg.velocity = [nan, nan, nan]
        msg.acceleration = [nan, nan, nan]
        msg.jerk = [nan, nan, nan]
        msg.yaw = float(self.hold_yaw if yaw is None else yaw)
        msg.yawspeed = nan
        self.sp_pub.publish(msg)

    def send_command(self, command, param1=0.0, param2=0.0):
        msg = VehicleCommand()
        msg.timestamp = self._px4_ts()
        msg.command = int(command)
        msg.param1 = float(param1)
        msg.param2 = float(param2)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.cmd_pub.publish(msg)

    def _get_target(self, now_wall):
        if self.tgt_pos is not None and self.last_tgt_wall is not None:
            age = now_wall - self.last_tgt_wall
            if self.tgt_visible and age <= self.coast_timeout:
                # Predict slightly forward if coasting between detections
                n = self.tgt_pos[0] + self.tgt_vel[0] * min(0.25, age)
                e = self.tgt_pos[1] + self.tgt_vel[1] * min(0.25, age)
                return (n, e), self.tgt_vel, True, age
        if self.use_odom_fallback and self.odom_pos_ned is not None:
            return self.odom_pos_ned, self.odom_vel_ned, True, 0.0
        return None, (0.0, 0.0), False, 999.0

    def _transition(self, new_state):
        if self.state != new_state:
            self.get_logger().info(f'State: {self.state} -> {new_state}')
            self.state = new_state

    def control_loop(self):
        now_wall = time.monotonic()
        dt = max(0.01, min(0.2, now_wall - self.last_tick_wall))
        self.last_tick_wall = now_wall

        armed = (
            self.vehicle_status is not None and
            self.vehicle_status.arming_state == VehicleStatus.ARMING_STATE_ARMED
        )
        in_offboard = (
            self.vehicle_status is not None and
            self.vehicle_status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
        )

        # Always check target streak
        tgt_pos, tgt_vel, tgt_ok, tgt_age = self._get_target(now_wall)
        if tgt_ok:
            self.visible_streak = min(30, self.visible_streak + 1)
        else:
            self.visible_streak = 0

        if self.state == self.WAIT_TELEMETRY:
            self.publish_offboard_mode(use_position=True, use_velocity=False)
            pos = self.home_ned if self.home_ned is not None else (0.0, 0.0, -0.5)
            self.publish_setpoint(pos=pos)
            self.heartbeat_count += 1

            if self.local_pos is not None and self.local_pos.xy_valid and self.local_pos.z_valid:
                heading_ok = bool(self.local_pos.heading_good_for_control)
                waited = now_wall - self.start_wall
                if self.heartbeat_count >= 25 and (heading_ok or waited >= self.heading_wait_s):
                    if not heading_ok:
                        self.get_logger().warn(
                            f'Proceeding after {waited:.1f}s wait (heading_good_for_control still false).'
                        )
                    self._transition(self.ARM_TAKEOFF)
            return

        if self.state == self.ARM_TAKEOFF:
            takeoff_z = -self.search_alt
            target_ned = (self.home_ned[0], self.home_ned[1], takeoff_z)
            self.publish_offboard_mode(use_position=True, use_velocity=False)
            self.publish_setpoint(pos=target_ned)

            if (now_wall - self.last_cmd_wall) >= 1.0:
                if not in_offboard:
                    self.send_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
                elif not armed:
                    self.send_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
                self.last_cmd_wall = now_wall

            if self.local_pos is not None and (-self.local_pos.z) >= (self.search_alt - 0.4):
                self.scan_progress = 0.0
                self.scan_dir = 1.0
                self._transition(self.SEARCH_SCAN)
            return

        if self.state == self.SEARCH_SCAN:
            # Sweep smoothly back and forth along road corridor at search altitude
            self.scan_progress += self.scan_dir * self.scan_speed * dt
            if self.scan_progress >= self.scan_length:
                self.scan_progress = self.scan_length
                self.scan_dir = -1.0
            elif self.scan_progress <= 0.0:
                self.scan_progress = 0.0
                self.scan_dir = 1.0

            if self.scan_along_east:
                sp = (self.home_ned[0], self.home_ned[1] + self.scan_progress, -self.search_alt)
            else:
                sp = (self.home_ned[0] + self.scan_progress, self.home_ned[1], -self.search_alt)

            self.publish_offboard_mode(use_position=True, use_velocity=False)
            self.publish_setpoint(pos=sp)

            if self.visible_streak >= self.lock_detections:
                self.track_settle_ticks = 0
                self._transition(self.TRACK_PREDICT)
            self._log_status(now_wall, tgt_pos, tgt_vel, tgt_ok, tgt_age)
            return

        if self.state == self.TRACK_PREDICT:
            if not tgt_ok or tgt_pos is None:
                self._transition(self.SEARCH_SCAN)
                return

            dn = tgt_pos[0] - float(self.local_pos.x)
            de = tgt_pos[1] - float(self.local_pos.y)
            xy_err = math.hypot(dn, de)

            # Feedforward pad velocity + proportional correction
            vn_cmd = clamp(tgt_vel[0] + self.kp_xy * dn, -self.max_track_speed, self.max_track_speed)
            ve_cmd = clamp(tgt_vel[1] + self.kp_xy * de, -self.max_track_speed, self.max_track_speed)
            dz_err = (-self.search_alt) - float(self.local_pos.z)
            vz_cmd = clamp(0.8 * dz_err, -0.8, 0.8)

            self.publish_offboard_mode(use_position=False, use_velocity=True)
            self.publish_setpoint(vel=(vn_cmd, ve_cmd, vz_cmd))

            if xy_err < 0.65:
                self.track_settle_ticks += 1
                if self.track_settle_ticks >= 10:
                    self._transition(self.DESCEND_LAND)
            else:
                self.track_settle_ticks = 0

            self._log_status(now_wall, tgt_pos, tgt_vel, tgt_ok, tgt_age)
            return

        if self.state == self.DESCEND_LAND:
            alt_above_deck = max(0.0, (-float(self.local_pos.z)) - self.pad_deck_height)

            if not tgt_ok or tgt_pos is None:
                # Lost past coast timeout -> pause descent and climb gently to re-acquire
                self.publish_offboard_mode(use_position=False, use_velocity=True)
                vz_up = -0.35 if alt_above_deck < self.reacquire_alt else 0.0
                self.publish_setpoint(vel=(0.0, 0.0, vz_up))
                if alt_above_deck >= (self.reacquire_alt - 0.15):
                    self._transition(self.SEARCH_SCAN)
                self._log_status(now_wall, tgt_pos, tgt_vel, tgt_ok, tgt_age)
                return

            dn = tgt_pos[0] - float(self.local_pos.x)
            de = tgt_pos[1] - float(self.local_pos.y)
            xy_err = math.hypot(dn, de)

            # Touchdown check -> enter DISARMING (retry until PX4 confirms DISARMED)
            if self.landed_flag or (alt_above_deck <= self.touchdown_alt and xy_err <= self.touchdown_xy_tol):
                self.final_touchdown_info = (alt_above_deck, xy_err, dn, de)
                self.disarm_retries = 0
                self.last_cmd_wall = 0.0  # send disarm immediately on next tick
                self.get_logger().info(
                    f'TOUCHDOWN! alt_above_deck={alt_above_deck:.2f} m, xy_err={xy_err:.2f} m '
                    f'(dn={dn:.2f}, de={de:.2f}). Entering DISARMING '
                    f'(force_disarm={self.force_disarm_on_touchdown}).'
                )
                self._transition(self.DISARMING)
                return

            # Velocity feedforward + clamped P tracking (kept active all the way to touchdown)
            kp = self.kp_xy if alt_above_deck > 1.5 else self.kp_xy * 1.25
            vn_cmd = clamp(tgt_vel[0] + kp * dn, -self.max_track_speed, self.max_track_speed)
            ve_cmd = clamp(tgt_vel[1] + kp * de, -self.max_track_speed, self.max_track_speed)

            # Altitude-scaled alignment tolerance (realistic for moving pad near deck)
            xy_tol = clamp(0.28 + 0.08 * alt_above_deck, 0.28, 0.65)
            if xy_err <= xy_tol:
                vz_cmd = self.descent_rate if alt_above_deck > 1.0 else self.final_descent_rate
            else:
                vz_cmd = 0.0  # hold altitude while centering over pad

            self.publish_offboard_mode(use_position=False, use_velocity=True)
            self.publish_setpoint(vel=(vn_cmd, ve_cmd, vz_cmd))
            self._log_status(now_wall, tgt_pos, tgt_vel, tgt_ok, tgt_age)
            return

        if self.state == self.DISARMING:
            if not armed:
                info = self.final_touchdown_info or (0.0, 0.0, 0.0, 0.0)
                self.get_logger().info(
                    f'DISARMED CONFIRMED (retries={self.disarm_retries})! '
                    f'Final alt_above_deck={info[0]:.2f} m, xy_err={info[1]:.2f} m. '
                    'Stopping offboard heartbeats so drone rides the moving pad.'
                )
                self._transition(self.LANDED)
                return

            # Keep matching pad velocity with gentle downward settle until motors cut off
            if tgt_ok and tgt_pos is not None:
                dn = tgt_pos[0] - float(self.local_pos.x)
                de = tgt_pos[1] - float(self.local_pos.y)
                vn_cmd = clamp(tgt_vel[0] + self.kp_xy * dn, -self.max_track_speed, self.max_track_speed)
                ve_cmd = clamp(tgt_vel[1] + self.kp_xy * de, -self.max_track_speed, self.max_track_speed)
            else:
                vn_cmd, ve_cmd = tgt_vel[0], tgt_vel[1]

            self.publish_offboard_mode(use_position=False, use_velocity=True)
            self.publish_setpoint(vel=(vn_cmd, ve_cmd, self.final_descent_rate))

            if (now_wall - self.last_cmd_wall) >= 0.4:
                p2 = self.FORCE_DISARM_MAGIC if self.force_disarm_on_touchdown else 0.0
                self.send_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=0.0, param2=p2)
                self.disarm_retries += 1
                self.last_cmd_wall = now_wall
            return

        if self.state == self.LANDED:
            # Do NOT publish OffboardControlMode or TrajectorySetpoint once disarmed
            # so PX4 keeps motors off and the drone rides with the moving pad.
            return

    def _log_status(self, now_wall, tgt_pos, tgt_vel, tgt_ok, tgt_age):
        if (now_wall - self.last_log_wall) < 1.0 or self.local_pos is None:
            return
        self.last_log_wall = now_wall
        alt_deck = (-float(self.local_pos.z)) - self.pad_deck_height
        if tgt_ok and tgt_pos is not None:
            err = math.hypot(tgt_pos[0] - self.local_pos.x, tgt_pos[1] - self.local_pos.y)
            self.get_logger().info(
                f'[{self.state}] id={self.tgt_marker_id} vis={self.tgt_visible} age={tgt_age:.2f}s | '
                f'alt_deck={alt_deck:.2f}m tgt_d={self.local_pos.z:.2f}m xy_err={err:.2f}m | '
                f'landed={self.landed_flag} pad_v=({tgt_vel[0]:.2f},{tgt_vel[1]:.2f})'
            )
        else:
            self.get_logger().info(
                f'[{self.state}] searching... drone=({self.local_pos.x:.2f},{self.local_pos.y:.2f}) '
                f'alt_deck={alt_deck:.2f}m'
            )


def main(args=None):
    rclpy.init(args=args)
    node = PrecisionLander()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
