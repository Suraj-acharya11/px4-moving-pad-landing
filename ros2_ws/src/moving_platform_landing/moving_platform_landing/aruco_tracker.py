import math
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped, TwistStamped
from std_msgs.msg import Bool, Int32, Float32
from px4_msgs.msg import VehicleLocalPosition, VehicleAttitude


def quat_to_rotmat_wxyz(q):
    """Hamilton quaternion [w, x, y, z] -> 3x3 rotation matrix (FRD body to NED world)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def yaw_to_rotmat_ned(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


# Camera optical frame (+X right, +Y down, +Z forward/downward into ground)
# -> Drone FRD body frame (+X forward, +Y right, +Z down)
# Verified for downward camera mounted with pitch = +pi/2 on FLU base_link.
R_FRD_FROM_OPT = np.array([
    [0.0, -1.0, 0.0],
    [1.0,  0.0, 0.0],
    [0.0,  0.0, 1.0],
], dtype=np.float64)


class ConstantVelocityKF2D:
    """Tiny pure-NumPy 2D constant-velocity Kalman filter: state = [n, e, vn, ve]."""

    def __init__(self, process_var=0.25, meas_var=0.06):
        self.x = np.zeros((4, 1), dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * 5.0
        self.q = float(process_var)
        self.r = float(meas_var)
        self.initialized = False
        self.last_t = None

    def predict(self, now_s):
        if not self.initialized:
            return
        if self.last_t is None:
            self.last_t = now_s
            return
        dt = max(0.0, min(0.5, now_s - self.last_t))
        self.last_t = now_s
        if dt <= 1e-6:
            return

        F = np.array([
            [1.0, 0.0, dt,  0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        Q = self.q * np.array([
            [0.25 * dt4, 0.0,        0.5 * dt3, 0.0],
            [0.0,        0.25 * dt4, 0.0,       0.5 * dt3],
            [0.5 * dt3,  0.0,        dt2,       0.0],
            [0.0,        0.5 * dt3,  0.0,       dt2],
        ], dtype=np.float64)

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, meas_n, meas_e, now_s, meas_scale=1.0):
        z = np.array([[float(meas_n)], [float(meas_e)]], dtype=np.float64)
        if not self.initialized:
            self.x = np.array([[z[0, 0]], [z[1, 0]], [0.0], [0.0]], dtype=np.float64)
            self.P = np.diag([0.5, 0.5, 2.0, 2.0])
            self.initialized = True
            self.last_t = now_s
            return

        self.predict(now_s)

        H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ], dtype=np.float64)
        R = np.eye(2, dtype=np.float64) * (self.r * meas_scale)
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(4, dtype=np.float64) - K @ H
        self.P = I_KH @ self.P

    def state(self):
        return (
            float(self.x[0, 0]),
            float(self.x[1, 0]),
            float(self.x[2, 0]),
            float(self.x[3, 0]),
        )


class ArucoTracker(Node):
    def __init__(self):
        super().__init__('aruco_tracker')

        # Marker geometry (matches textures/aruco_nested.png on 1.80 m x 1.80 m plate)
        self.declare_parameter('outer_marker_id', 0)
        self.declare_parameter('inner_marker_id', 1)
        self.declare_parameter('outer_marker_size', 1.589)   # m (452 / 512 * 1.80)
        self.declare_parameter('inner_marker_size', 0.338)   # m (96 / 512 * 1.80)
        self.declare_parameter('switch_alt', 1.8)            # prefer inner ID 1 below this AGL (m)
        self.declare_parameter('pad_deck_z_ned', -0.30)      # deck top at z = +0.30 m ENU -> -0.30 m NED
        self.declare_parameter('cam_offset_frd_z', 0.06)     # camera is 6 cm below base_link
        self.declare_parameter('coast_timeout', 1.5)         # seconds to predict without detection
        self.declare_parameter('publish_rate', 12.0)         # Hz
        self.declare_parameter('max_proc_rate', 15.0)        # cap CPU load on iGPU laptop
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera_info')
        self.declare_parameter('default_hfov', 1.22)         # matches x500_downcam/model.sdf
        self.declare_parameter('default_width', 480)
        self.declare_parameter('default_height', 360)
        self.declare_parameter('publish_annotated', True)
        self.declare_parameter('annotated_topic', '/landing_target/annotated_image')

        self.outer_id = int(self.get_parameter('outer_marker_id').value)
        self.inner_id = int(self.get_parameter('inner_marker_id').value)
        self.outer_size = float(self.get_parameter('outer_marker_size').value)
        self.inner_size = float(self.get_parameter('inner_marker_size').value)
        self.switch_alt = float(self.get_parameter('switch_alt').value)
        self.pad_deck_z_ned = float(self.get_parameter('pad_deck_z_ned').value)
        self.cam_offset_frd = np.array(
            [0.0, 0.0, float(self.get_parameter('cam_offset_frd_z').value)], dtype=np.float64
        )
        self.coast_timeout = float(self.get_parameter('coast_timeout').value)
        pub_rate = float(self.get_parameter('publish_rate').value)
        self.min_proc_dt = 1.0 / max(1.0, float(self.get_parameter('max_proc_rate').value))
        self.publish_annotated = bool(self.get_parameter('publish_annotated').value)
        self.annotated_topic = str(self.get_parameter('annotated_topic').value)

        # Default pinhole intrinsics from SDF (overridden once /camera/camera_info arrives)
        w = float(self.get_parameter('default_width').value)
        h = float(self.get_parameter('default_height').value)
        hfov = float(self.get_parameter('default_hfov').value)
        fx = w / (2.0 * math.tan(hfov / 2.0))
        self.camera_matrix = np.array([
            [fx,  0.0, w / 2.0],
            [0.0, fx,  h / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        self.dist_coeffs = np.zeros((5, 1), dtype=np.float64)
        self.have_cam_info = False

        # OpenCV ArUco setup (supports both 4.6 legacy and 4.7+ ArucoDetector API)
        self._use_new_api = hasattr(cv2.aruco, 'ArucoDetector')
        if hasattr(cv2.aruco, 'getPredefinedDictionary'):
            self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        else:
            self.aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)

        if self._use_new_api:
            params = cv2.aruco.DetectorParameters()
            self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, params)
            self.det_params = params
            api_label = 'OpenCV 4.7+ ArucoDetector'
        else:
            params = cv2.aruco.DetectorParameters_create()
            self.detector = None
            self.det_params = params
            api_label = f'OpenCV {cv2.__version__} legacy detectMarkers'

        # Light tuning for low-res aerial frames
        self.det_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det_params.minMarkerPerimeterRate = 0.02

        self.kf = ConstantVelocityKF2D(process_var=0.20, meas_var=0.05)

        # Latest drone state
        self.drone_pos_ned = None
        self.drone_yaw = 0.0
        self.drone_q = None
        self.last_det_time = None
        self.last_frame_stamp = None
        self.last_proc_wall = 0.0
        self.active_marker_id = -1
        self.consec_detections = 0
        self.last_log_wall = 0.0

        # QoS profiles
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Subscribers
        img_topic = str(self.get_parameter('image_topic').value)
        info_topic = str(self.get_parameter('camera_info_topic').value)
        self.img_sub = self.create_subscription(Image, img_topic, self.image_callback, sensor_qos)
        self.info_sub = self.create_subscription(CameraInfo, info_topic, self.cam_info_callback, sensor_qos)
        self.pos_sub = self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position_v1', self.local_pos_callback, px4_qos
        )
        self.att_sub = self.create_subscription(
            VehicleAttitude, '/fmu/out/vehicle_attitude', self.attitude_callback, px4_qos
        )

        # Publishers
        self.pose_pub = self.create_publisher(PoseStamped, '/landing_target/pose', 10)
        self.vel_pub = self.create_publisher(TwistStamped, '/landing_target/velocity', 10)
        self.vis_pub = self.create_publisher(Bool, '/landing_target/visible', 10)
        self.id_pub = self.create_publisher(Int32, '/landing_target/marker_id', 10)
        self.conf_pub = self.create_publisher(Float32, '/landing_target/confidence', 10)
        # RELIABLE/VOLATILE is compatible with both RELIABLE and BEST_EFFORT subscribers (incl. rqt_image_view)
        annotated_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.annotated_pub = self.create_publisher(Image, self.annotated_topic, annotated_qos)

        self.pub_timer = self.create_timer(1.0 / max(1.0, pub_rate), self.publish_state)
        self.get_logger().info(
            f'ArucoTracker started ({api_label}), outer ID {self.outer_id} ({self.outer_size:.3f} m), '
            f'inner ID {self.inner_id} ({self.inner_size:.3f} m), topic={img_topic}'
        )

    def cam_info_callback(self, msg):
        if len(msg.k) == 9 and msg.k[0] > 0.0:
            self.camera_matrix = np.array(msg.k, dtype=np.float64).reshape((3, 3))
            if len(msg.d) >= 4:
                self.dist_coeffs = np.array(msg.d, dtype=np.float64).reshape((-1, 1))
            if not self.have_cam_info:
                self.have_cam_info = True
                self.get_logger().info(
                    f'CameraInfo received: {msg.width}x{msg.height}, fx={msg.k[0]:.1f}, fy={msg.k[4]:.1f}'
                )

    def local_pos_callback(self, msg):
        if msg.xy_valid and msg.z_valid:
            self.drone_pos_ned = np.array([msg.x, msg.y, msg.z], dtype=np.float64)
            self.drone_yaw = float(msg.heading)

    def attitude_callback(self, msg):
        self.drone_q = np.array(msg.q, dtype=np.float64)

    def _msg_to_gray(self, msg):
        enc = msg.encoding.lower()
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if enc in ('rgb8', 'bgr8'):
            img = buf.reshape((msg.height, msg.step // 3 if msg.step >= msg.width * 3 else msg.width, 3))
            img = img[:, :msg.width, :]
            code = cv2.COLOR_RGB2GRAY if enc == 'rgb8' else cv2.COLOR_BGR2GRAY
            return cv2.cvtColor(img, code)
        if enc in ('rgba8', 'bgra8'):
            img = buf.reshape((msg.height, msg.step // 4, 4))[:, :msg.width, :]
            code = cv2.COLOR_RGBA2GRAY if enc == 'rgba8' else cv2.COLOR_BGRA2GRAY
            return cv2.cvtColor(img, code)
        if enc == 'mono8':
            return buf.reshape((msg.height, msg.step))[:, :msg.width]
        return None

    def _msg_to_rgb(self, msg):
        """Return a writable contiguous HxWx3 RGB uint8 copy for overlay drawing."""
        enc = msg.encoding.lower()
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if enc == 'rgb8':
            img = buf.reshape((msg.height, msg.step // 3 if msg.step >= msg.width * 3 else msg.width, 3))
            return np.ascontiguousarray(img[:, :msg.width, :].copy())
        if enc == 'bgr8':
            img = buf.reshape((msg.height, msg.step // 3 if msg.step >= msg.width * 3 else msg.width, 3))
            return np.ascontiguousarray(cv2.cvtColor(img[:, :msg.width, :], cv2.COLOR_BGR2RGB))
        if enc == 'rgba8':
            img = buf.reshape((msg.height, msg.step // 4, 4))[:, :msg.width, :]
            return np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_RGBA2RGB))
        if enc == 'bgra8':
            img = buf.reshape((msg.height, msg.step // 4, 4))[:, :msg.width, :]
            return np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGRA2RGB))
        if enc == 'mono8':
            gray = buf.reshape((msg.height, msg.step))[:, :msg.width]
            return np.ascontiguousarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))
        return None

    def _detect(self, gray):
        if self._use_new_api:
            return self.detector.detectMarkers(gray)
        return cv2.aruco.detectMarkers(gray, self.aruco_dict, parameters=self.det_params)

    def _estimate_pose(self, corners_2d, marker_size):
        half = marker_size / 2.0
        obj_pts = np.array([
            [-half,  half, 0.0],
            [ half,  half, 0.0],
            [ half, -half, 0.0],
            [-half, -half, 0.0],
        ], dtype=np.float64)
        img_pts = corners_2d.reshape((4, 2)).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts, self.camera_matrix, self.dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE_SQUARE if hasattr(cv2, 'SOLVEPNP_IPPE_SQUARE') else cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            return None, None
        return rvec, tvec.reshape(3)

    def _estimate_tvec(self, corners_2d, marker_size):
        _, tvec = self._estimate_pose(corners_2d, marker_size)
        return tvec

    def draw_annotated_frame(self, frame_rgb, found, chosen_id, chosen_rvec, chosen_tvec, status_label):
        """Draw marker boxes, coordinate axes, and compact HUD directly on an RGB uint8 array."""
        h, w = frame_rgb.shape[:2]

        # Draw detected marker boxes (outer ID 0 = green, inner ID 1 = cyan)
        for mid, corners in found.items():
            pts = corners.reshape((4, 2)).astype(np.int32)
            color = (0, 230, 80) if mid == self.outer_id else (0, 220, 255)
            thickness = 2 if mid == chosen_id else 1
            cv2.polylines(frame_rgb, [pts], True, color, thickness, cv2.LINE_AA)
            label_pt = (int(pts[0, 0]), max(14, int(pts[0, 1]) - 5))
            cv2.putText(
                frame_rgb, f'ID {mid}', label_pt,
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA
            )

        # Draw coordinate axes for the active marker
        if chosen_id is not None and chosen_rvec is not None and chosen_tvec is not None:
            axis_len = (self.inner_size if chosen_id == self.inner_id else self.outer_size) * 0.45
            if hasattr(cv2, 'drawFrameAxes'):
                try:
                    cv2.drawFrameAxes(
                        frame_rgb, self.camera_matrix, self.dist_coeffs,
                        chosen_rvec, chosen_tvec.reshape((3, 1)), float(axis_len), 2
                    )
                except cv2.error:
                    pass
            else:
                pts = found[chosen_id].reshape((4, 2)).astype(np.int32)
                c = tuple(np.mean(pts, axis=0).astype(int).tolist())
                cv2.line(frame_rgb, c, tuple(pts[0].tolist()), (255, 60, 60), 2, cv2.LINE_AA)
                cv2.line(frame_rgb, c, tuple(pts[1].tolist()), (60, 255, 60), 2, cv2.LINE_AA)

        # Compact center crosshair
        cx, cy = w // 2, h // 2
        cv2.line(frame_rgb, (cx - 8, cy), (cx + 8, cy), (220, 220, 220), 1, cv2.LINE_AA)
        cv2.line(frame_rgb, (cx, cy - 8), (cx, cy + 8), (220, 220, 220), 1, cv2.LINE_AA)

        # Top-left HUD strip
        if self.kf.initialized:
            _, _, vn, ve = self.kf.state()
        else:
            vn, ve = 0.0, 0.0

        if chosen_id is not None and chosen_tvec is not None:
            line1 = f'ID {chosen_id} | X={chosen_tvec[0]:+.2f}, Y={chosen_tvec[1]:+.2f}, Z={chosen_tvec[2]:.2f} m'
        else:
            line1 = 'ID -- | X=--, Y=--, Z=-- m'
        line2 = f'PAD V=({vn:+.2f}, {ve:+.2f}) m/s | {status_label}'

        status_color = (
            (0, 230, 80) if status_label == 'VISIBLE'
            else (255, 200, 40) if status_label == 'COAST'
            else (255, 80, 80)
        )

        # Solid dark bar at top-left for fast, crisp readability
        overlay_w = min(w - 8, 345)
        cv2.rectangle(frame_rgb, (4, 4), (4 + overlay_w, 46), (20, 24, 30), -1)
        cv2.rectangle(frame_rgb, (4, 4), (4 + overlay_w, 46), status_color, 1)
        cv2.putText(
            frame_rgb, line1, (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 244, 248), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame_rgb, line2, (10, 39),
            cv2.FONT_HERSHEY_SIMPLEX, 0.43, status_color, 1, cv2.LINE_AA
        )
        return frame_rgb

    def _publish_annotated(self, msg, found, chosen_id, chosen_rvec, chosen_tvec, status_label):
        frame_rgb = self._msg_to_rgb(msg)
        if frame_rgb is None:
            return
        self.draw_annotated_frame(frame_rgb, found, chosen_id, chosen_rvec, chosen_tvec, status_label)
        out = Image()
        out.header = msg.header
        out.height = int(frame_rgb.shape[0])
        out.width = int(frame_rgb.shape[1])
        out.encoding = 'rgb8'
        out.is_bigendian = 0
        out.step = int(frame_rgb.shape[1] * 3)
        out.data = frame_rgb.tobytes()
        self.annotated_pub.publish(out)

    def _touches_border(self, corners_2d, width, height, margin=10.0):
        pts = corners_2d.reshape((4, 2))
        return bool(
            np.any(pts[:, 0] < margin) or np.any(pts[:, 0] > width - margin) or
            np.any(pts[:, 1] < margin) or np.any(pts[:, 1] > height - margin)
        )

    def image_callback(self, msg):
        now_wall = time.monotonic()
        if (now_wall - self.last_proc_wall) < self.min_proc_dt:
            return
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if stamp != (0, 0) and stamp == self.last_frame_stamp:
            return
        self.last_frame_stamp = stamp
        self.last_proc_wall = now_wall

        want_annotated = self.publish_annotated and (self.annotated_pub.get_subscription_count() > 0)

        gray = self._msg_to_gray(msg)
        if gray is None:
            return

        corners_list, ids, _ = self._detect(gray)
        found = {}
        if ids is not None and len(ids) > 0:
            for i, mid in enumerate(ids.flatten().tolist()):
                if mid in (self.outer_id, self.inner_id):
                    found[mid] = corners_list[i]

        if not found:
            self.consec_detections = max(0, self.consec_detections - 1)
            if want_annotated:
                coasting = self.last_det_time is not None and (now_wall - self.last_det_time) <= self.coast_timeout
                status_label = 'COAST' if coasting else 'LOST'
                self._publish_annotated(msg, found, None, None, None, status_label)
            return

        if self.drone_pos_ned is None:
            if want_annotated:
                self._publish_annotated(msg, found, None, None, None, 'WAIT_POS')
            return

        # Select marker: prefer inner ID 1 close to deck or when outer marker clips frame edge
        agl = max(0.0, (-self.drone_pos_ned[2]) - (-self.pad_deck_z_ned))
        chosen_id = None
        chosen_size = None
        meas_scale = 1.0

        outer_clips = (
            self.outer_id in found and
            self._touches_border(found[self.outer_id], msg.width, msg.height)
        )

        if self.inner_id in found and (agl < self.switch_alt or outer_clips or self.outer_id not in found):
            chosen_id = self.inner_id
            chosen_size = self.inner_size
            meas_scale = 0.7  # tighter precision at close range
        elif self.outer_id in found:
            chosen_id = self.outer_id
            chosen_size = self.outer_size
            meas_scale = 1.0

        if chosen_id is None:
            if want_annotated:
                self._publish_annotated(msg, found, None, None, None, 'LOST')
            return

        rvec_opt, tvec_opt = self._estimate_pose(found[chosen_id], chosen_size)
        if tvec_opt is None or tvec_opt[2] <= 0.05 or tvec_opt[2] > 25.0:
            if want_annotated:
                coasting = self.last_det_time is not None and (now_wall - self.last_det_time) <= self.coast_timeout
                self._publish_annotated(msg, found, chosen_id, None, None, 'COAST' if coasting else 'LOST')
            return

        # Transform optical frame -> drone FRD -> local NED
        p_frd = self.cam_offset_frd + (R_FRD_FROM_OPT @ tvec_opt)
        if self.drone_q is not None:
            R_ned_frd = quat_to_rotmat_wxyz(self.drone_q)
        else:
            R_ned_frd = yaw_to_rotmat_ned(self.drone_yaw)
        p_rel_ned = R_ned_frd @ p_frd
        p_pad_ned = self.drone_pos_ned + p_rel_ned

        # Sanity gate against wild PnP flips
        if math.hypot(p_rel_ned[0], p_rel_ned[1]) > 15.0:
            if want_annotated:
                self._publish_annotated(msg, found, chosen_id, None, None, 'LOST')
            return

        self.kf.update(p_pad_ned[0], p_pad_ned[1], now_wall, meas_scale=meas_scale)
        self.last_det_time = now_wall
        self.active_marker_id = chosen_id
        self.consec_detections = min(20, self.consec_detections + 1)

        if want_annotated:
            self._publish_annotated(msg, found, chosen_id, rvec_opt, tvec_opt, 'VISIBLE')

        if (now_wall - self.last_log_wall) > 1.5:
            n, e, vn, ve = self.kf.state()
            self.get_logger().info(
                f'ArUco ID {chosen_id} | pad NED=({n:.2f}, {e:.2f}) '
                f'vel=({vn:.2f}, {ve:.2f}) m/s | agl={agl:.2f} m'
            )
            self.last_log_wall = now_wall

    def publish_state(self):
        now_wall = time.monotonic()
        stamp_msg = self.get_clock().now().to_msg()

        vis = False
        if self.last_det_time is not None and (now_wall - self.last_det_time) <= self.coast_timeout:
            vis = True
            self.kf.predict(now_wall)
        else:
            self.active_marker_id = -1

        vis_msg = Bool()
        vis_msg.data = vis
        self.vis_pub.publish(vis_msg)

        id_msg = Int32()
        id_msg.data = int(self.active_marker_id if vis else -1)
        self.id_pub.publish(id_msg)

        conf_msg = Float32()
        conf_msg.data = float(min(1.0, self.consec_detections / 5.0)) if vis else 0.0
        self.conf_pub.publish(conf_msg)

        if self.kf.initialized:
            n, e, vn, ve = self.kf.state()

            pose_msg = PoseStamped()
            pose_msg.header.stamp = stamp_msg
            pose_msg.header.frame_id = 'ned'
            pose_msg.pose.position.x = n
            pose_msg.pose.position.y = e
            pose_msg.pose.position.z = self.pad_deck_z_ned
            pose_msg.pose.orientation.w = 1.0
            self.pose_pub.publish(pose_msg)

            vel_msg = TwistStamped()
            vel_msg.header.stamp = stamp_msg
            vel_msg.header.frame_id = 'ned'
            vel_msg.twist.linear.x = vn
            vel_msg.twist.linear.y = ve
            vel_msg.twist.linear.z = 0.0
            self.vel_pub.publish(vel_msg)


def main(args=None):
    rclpy.init(args=args)
    node = ArucoTracker()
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
