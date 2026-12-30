import math
import time
import tkinter as tk
from tkinter import ttk

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool, Float32, Int32
from px4_msgs.msg import VehicleCommand, VehicleLocalPosition, VehicleStatus


# World ENU geometry matching pad_world.sdf
PAD_SPAWN_X = 4.0
PAD_SPAWN_Y = 0.0
PAD_DECK_Z = 0.30
DRONE_SPAWN_X = -2.0
DRONE_SPAWN_Y = 0.0

WORLD_X_MIN, WORLD_X_MAX = -5.5, 17.5
WORLD_Y_MIN, WORLD_Y_MAX = -3.5, 9.5

# PX4 VehicleStatus nav_state labels (common subset)
NAV_STATE_NAMES = {
    0: 'MANUAL',
    1: 'ALTCTL',
    2: 'POSCTL',
    3: 'MISSION',
    4: 'LOITER',
    5: 'RTL',
    14: 'OFFBOARD',
    15: 'STABILIZED',
    17: 'TAKEOFF',
    18: 'LAND',
    19: 'FOLLOW',
    20: 'PRECLAND',
}

# Presets in WORLD ENU coordinates (converted to pad-local on publish)
PRESETS_WORLD = {
    'Road Loop': [(4.0, 0.0), (12.0, 0.0), (12.0, 6.0), (0.0, 6.0), (0.0, 0.0)],
    'Straight': [(4.0, 0.0), (12.0, 0.0), (0.0, 0.0)],
    'Square': [(4.0, 0.0), (8.0, 0.0), (8.0, 4.0), (4.0, 4.0)],
    'Circle': [
        (6.0 + 3.0 * math.cos(2.0 * math.pi * i / 16), 3.0 + 3.0 * math.sin(2.0 * math.pi * i / 16))
        for i in range(16)
    ],
}

# Dark theme palette
BG = '#14171c'
CARD_BG = '#1e232b'
BORDER = '#2f3744'
FG = '#e6eaf0'
MUTED = '#9aa4b2'
GREEN = '#2ecc71'
CYAN = '#26c6da'
BLUE = '#42a5f5'
RED = '#ef5350'
AMBER = '#ffca28'
GRASS = '#3d5636'
ASPHALT = '#32363c'
YELLOW = '#e8c82e'
WHITE = '#e8eaed'


class PadGuiNode(Node):
    """Lightweight ROS 2 bridge for the tkinter Pad Control Panel."""

    def __init__(self):
        super().__init__('pad_gui')

        self.declare_parameter('pad_spawn_x', PAD_SPAWN_X)
        self.declare_parameter('pad_spawn_y', PAD_SPAWN_Y)
        self.declare_parameter('drone_spawn_x', DRONE_SPAWN_X)
        self.declare_parameter('drone_spawn_y', DRONE_SPAWN_Y)
        self.declare_parameter('pad_deck_height', PAD_DECK_Z)

        self.pad_spawn_x = float(self.get_parameter('pad_spawn_x').value)
        self.pad_spawn_y = float(self.get_parameter('pad_spawn_y').value)
        self.drone_spawn_x = float(self.get_parameter('drone_spawn_x').value)
        self.drone_spawn_y = float(self.get_parameter('drone_spawn_y').value)
        self.pad_deck_height = float(self.get_parameter('pad_deck_height').value)

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Publishers to pad_controller & pad
        self.wp_pub = self.create_publisher(Path, '/landing_pad/set_waypoints', 10)
        self.pause_pub = self.create_publisher(Bool, '/landing_pad/set_paused', 10)
        self.speed_pub = self.create_publisher(Float32, '/landing_pad/set_speed', 10)
        self.loop_pub = self.create_publisher(Bool, '/landing_pad/set_loop', 10)
        self.cmd_vel_pub = self.create_publisher(Twist, '/model/landing_pad/cmd_vel', 10)
        self.veh_cmd_pub = self.create_publisher(VehicleCommand, '/fmu/in/vehicle_command_v1', px4_qos)

        # Telemetry state
        self.drone_armed = False
        self.drone_mode = 'WAIT'
        self.drone_x = self.drone_spawn_x
        self.drone_y = self.drone_spawn_y
        self.drone_agl = 0.0
        self.drone_speed = 0.0
        self.drone_heading = 0.0  # rad NED (0 = North/+Y ENU, CW+)
        self.drone_valid = False

        self.pad_x = self.pad_spawn_x
        self.pad_y = self.pad_spawn_y
        self.pad_vx = 0.0
        self.pad_vy = 0.0
        self.pad_speed = 0.0
        self.pad_valid = False
        self.last_pad_t = None
        self.last_pad_xy = None

        self.marker_visible = False
        self.marker_id = -1

        # Subscribers
        self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position_v1', self._local_pos_cb, px4_qos
        )
        self.create_subscription(
            VehicleStatus, '/fmu/out/vehicle_status_v5', self._status_cb, px4_qos
        )
        self.create_subscription(
            Odometry, '/model/landing_pad/odometry', self._pad_odom_cb, 10
        )
        self.create_subscription(Bool, '/landing_target/visible', self._vis_cb, 10)
        self.create_subscription(Int32, '/landing_target/marker_id', self._id_cb, 10)

    def _local_pos_cb(self, msg):
        if msg.xy_valid and msg.z_valid:
            # PX4 local NED relative to drone spawn -> world ENU
            self.drone_x = self.drone_spawn_x + float(msg.y)
            self.drone_y = self.drone_spawn_y + float(msg.x)
            self.drone_agl = max(0.0, (-float(msg.z)) - self.pad_deck_height)
            self.drone_speed = math.hypot(float(msg.vx), float(msg.vy))
            self.drone_heading = float(msg.heading)
            self.drone_valid = True

    def _status_cb(self, msg):
        self.drone_armed = (int(msg.arming_state) == 2)
        self.drone_mode = NAV_STATE_NAMES.get(int(msg.nav_state), f'NAV_{int(msg.nav_state)}')

    def _pad_odom_cb(self, msg):
        x = float(msg.pose.pose.position.x)
        y = float(msg.pose.pose.position.y)
        now = time.monotonic()
        vx = float(msg.twist.twist.linear.x)
        vy = float(msg.twist.twist.linear.y)
        if abs(vx) < 1e-4 and abs(vy) < 1e-4 and self.last_pad_t is not None and self.last_pad_xy is not None:
            dt = now - self.last_pad_t
            if 0.02 < dt < 1.0:
                vx = (x - self.last_pad_xy[0]) / dt
                vy = (y - self.last_pad_xy[1]) / dt
        self.last_pad_t = now
        self.last_pad_xy = (x, y)
        self.pad_x = x
        self.pad_y = y
        self.pad_vx = vx
        self.pad_vy = vy
        self.pad_speed = math.hypot(vx, vy)
        self.pad_valid = True

    def _vis_cb(self, msg):
        self.marker_visible = bool(msg.data)

    def _id_cb(self, msg):
        self.marker_id = int(msg.data)

    def publish_waypoints_world(self, pts_world, loop=True):
        """Send world ENU waypoints converted to pad-local frame relative to spawn."""
        if not pts_world:
            return
        loop_msg = Bool()
        loop_msg.data = bool(loop)
        self.loop_pub.publish(loop_msg)

        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = 'landing_pad_local'
        for wx, wy in pts_world:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x = float(wx) - self.pad_spawn_x
            ps.pose.position.y = float(wy) - self.pad_spawn_y
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.wp_pub.publish(path)

    def publish_paused(self, paused):
        msg = Bool()
        msg.data = bool(paused)
        self.pause_pub.publish(msg)
        if paused:
            self.cmd_vel_pub.publish(Twist())

    def publish_zero_vel(self):
        self.publish_paused(True)
        self.cmd_vel_pub.publish(Twist())

    def publish_speed(self, speed):
        msg = Float32()
        msg.data = max(0.0, min(0.8, float(speed)))
        self.speed_pub.publish(msg)

    def publish_loop(self, loop):
        msg = Bool()
        msg.data = bool(loop)
        self.loop_pub.publish(msg)

    def send_force_disarm(self):
        cmd = VehicleCommand()
        cmd.timestamp = int(self.get_clock().now().nanoseconds // 1000)
        cmd.command = 400  # VEHICLE_CMD_COMPONENT_ARM_DISARM
        cmd.param1 = 0.0   # disarm
        cmd.param2 = 21196.0  # force disarm magic
        cmd.target_system = 1
        cmd.target_component = 1
        cmd.source_system = 1
        cmd.source_component = 1
        cmd.from_external = True
        self.veh_cmd_pub.publish(cmd)
        self.get_logger().warn('Manual FORCE DISARM (param2=21196.0) sent!')


class PadGuiApp:
    """Compact dark-theme tkinter panel (~380x720) for left side of screen."""

    def __init__(self, node: PadGuiNode):
        self.node = node
        self.root = tk.Tk()
        self.root.title('Pad Control Panel')
        self.root.geometry('380x720+0+24')
        self.root.minsize(330, 560)
        self.root.configure(bg=BG)

        self.waypoints = list(PRESETS_WORLD['Road Loop'])
        self.active_mode_label = 'Road Loop'
        self.paused = False
        self.loop_var = tk.BooleanVar(value=True)
        self.freehand_var = tk.BooleanVar(value=False)
        self.speed_var = tk.DoubleVar(value=0.30)

        self.drag_index = None
        self.canvas_transform = (1.0, 0.0, 0.0)  # (scale, offset_x, offset_y)

        self._build_styles()
        self._build_ui()
        self.root.protocol('WM_DELETE_WINDOW', self._on_close)
        self.root.after(100, self._tick)

    def _build_styles(self):
        style = ttk.Style()
        try:
            style.theme_use('clam')
        except tk.TclError:
            pass
        style.configure('TScale', background=CARD_BG, troughcolor=BG)

    def _make_card(self, parent, title):
        outer = tk.Frame(parent, bg=CARD_BG, highlightbackground=BORDER, highlightthickness=1)
        hdr = tk.Label(outer, text=title, bg=CARD_BG, fg=MUTED, font=('TkDefaultFont', 8, 'bold'))
        hdr.pack(anchor='w', padx=8, pady=(5, 1))
        return outer

    def _build_ui(self):
        # 1. Top compact status cards (QGC multi-vehicle inspired)
        cards = tk.Frame(self.root, bg=BG)
        cards.pack(fill='x', padx=8, pady=(8, 4))
        cards.columnconfigure(0, weight=1, uniform='cards')
        cards.columnconfigure(1, weight=1, uniform='cards')

        # Vehicle 1 — Drone
        c1 = self._make_card(cards, 'VEHICLE 1 · DRONE')
        c1.grid(row=0, column=0, sticky='nsew', padx=(0, 3))
        self.drone_badge = tk.Label(
            c1, text='DISARMED', bg='#3a2224', fg=RED,
            font=('TkDefaultFont', 9, 'bold'), padx=6, pady=1
        )
        self.drone_badge.pack(anchor='w', padx=8, pady=(0, 2))
        self.drone_info = tk.Label(
            c1, text='Mode: WAIT\nAGL: -- m  Spd: -- m/s\nHdg: --°',
            bg=CARD_BG, fg=FG, justify='left', font=('TkFixedFont', 8)
        )
        self.drone_info.pack(anchor='w', padx=8, pady=(0, 6))

        # Vehicle 2 — Pad
        c2 = self._make_card(cards, 'VEHICLE 2 · PAD')
        c2.grid(row=0, column=1, sticky='nsew', padx=(3, 0))
        badge_row = tk.Frame(c2, bg=CARD_BG)
        badge_row.pack(anchor='w', padx=8, pady=(0, 2))
        self.pad_badge = tk.Label(
            badge_row, text='MOVING', bg='#1d3528', fg=GREEN,
            font=('TkDefaultFont', 9, 'bold'), padx=5, pady=1
        )
        self.pad_badge.pack(side='left', padx=(0, 4))
        self.marker_badge = tk.Label(
            badge_row, text='LOST', bg='#3a2224', fg=RED,
            font=('TkDefaultFont', 8, 'bold'), padx=5, pady=1
        )
        self.marker_badge.pack(side='left')
        self.pad_info = tk.Label(
            c2, text='Path: Road Loop\nSpd: 0.00 m/s\nPos: (4.0, 0.0)',
            bg=CARD_BG, fg=FG, justify='left', font=('TkFixedFont', 8)
        )
        self.pad_info.pack(anchor='w', padx=8, pady=(0, 6))

        # 2. Interactive 2D Road Map Canvas
        map_frame = tk.Frame(self.root, bg=CARD_BG, highlightbackground=BORDER, highlightthickness=1)
        map_frame.pack(fill='both', expand=True, padx=8, pady=4)

        map_hdr = tk.Frame(map_frame, bg=CARD_BG)
        map_hdr.pack(fill='x', padx=8, pady=(5, 2))
        tk.Label(
            map_hdr, text='ROAD MAP (ENU m) · click/drag waypoints',
            bg=CARD_BG, fg=MUTED, font=('TkDefaultFont', 8, 'bold')
        ).pack(side='left')
        tk.Checkbutton(
            map_hdr, text='Freehand', variable=self.freehand_var,
            bg=CARD_BG, fg=FG, selectcolor=BG, activebackground=CARD_BG,
            activeforeground=FG, font=('TkDefaultFont', 8)
        ).pack(side='right')

        self.canvas = tk.Canvas(map_frame, bg=GRASS, highlightthickness=0, height=250)
        self.canvas.pack(fill='both', expand=True, padx=6, pady=(0, 4))
        self.canvas.bind('<Button-1>', self._on_mouse_down)
        self.canvas.bind('<B1-Motion>', self._on_mouse_drag)
        self.canvas.bind('<ButtonRelease-1>', self._on_mouse_up)

        # Path action buttons under map
        wp_btns = tk.Frame(map_frame, bg=CARD_BG)
        wp_btns.pack(fill='x', padx=6, pady=(0, 6))
        self._btn(wp_btns, 'Send & Loop', self._send_path, bg='#1f6feb', fg='white').pack(side='left', expand=True, fill='x', padx=(0, 3))
        self._btn(wp_btns, 'Undo', self._undo_wp, bg='#2c3440', fg=FG).pack(side='left', expand=True, fill='x', padx=3)
        self._btn(wp_btns, 'Clear', self._clear_wps, bg='#2c3440', fg=FG).pack(side='left', expand=True, fill='x', padx=(3, 0))

        # 3. Movement controls
        ctrl = self._make_card(self.root, 'PAD CONTROLS')
        ctrl.pack(fill='x', padx=8, pady=(4, 8))

        play_row = tk.Frame(ctrl, bg=CARD_BG)
        play_row.pack(fill='x', padx=8, pady=(2, 5))
        self._btn(play_row, 'Play', self._play, bg='#238636', fg='white').pack(side='left', expand=True, fill='x', padx=(0, 3))
        self._btn(play_row, 'Pause', self._pause, bg='#9e6a03', fg='white').pack(side='left', expand=True, fill='x', padx=3)
        self._btn(play_row, 'Stop (0 Vel)', self._stop_zero, bg='#30363d', fg=FG).pack(side='left', expand=True, fill='x', padx=(3, 0))

        spd_row = tk.Frame(ctrl, bg=CARD_BG)
        spd_row.pack(fill='x', padx=8, pady=(0, 4))
        tk.Label(spd_row, text='Speed:', bg=CARD_BG, fg=FG, font=('TkDefaultFont', 8)).pack(side='left')
        self.speed_label = tk.Label(spd_row, text='0.30 m/s', bg=CARD_BG, fg=CYAN, font=('TkFixedFont', 8, 'bold'))
        self.speed_label.pack(side='right')
        self.speed_scale = ttk.Scale(
            ctrl, from_=0.0, to=0.6, orient='horizontal',
            variable=self.speed_var, command=self._on_speed_change
        )
        self.speed_scale.pack(fill='x', padx=8, pady=(0, 6))

        preset_row = tk.Frame(ctrl, bg=CARD_BG)
        preset_row.pack(fill='x', padx=8, pady=(0, 5))
        for i, name in enumerate(('Road Loop', 'Straight', 'Square', 'Circle')):
            pad_l = 0 if i == 0 else 2
            pad_r = 0 if i == 3 else 2
            self._btn(
                preset_row, name, lambda n=name: self._apply_preset(n),
                bg='#2c3440', fg=FG, font_size=8
            ).pack(side='left', expand=True, fill='x', padx=(pad_l, pad_r))

        bot_row = tk.Frame(ctrl, bg=CARD_BG)
        bot_row.pack(fill='x', padx=8, pady=(2, 8))
        tk.Checkbutton(
            bot_row, text='Loop Path', variable=self.loop_var,
            command=self._on_loop_toggle,
            bg=CARD_BG, fg=FG, selectcolor=BG, activebackground=CARD_BG,
            activeforeground=FG, font=('TkDefaultFont', 8)
        ).pack(side='left')
        self._btn(
            bot_row, 'Force Disarm', self.node.send_force_disarm,
            bg='#b62324', fg='white', font_size=8
        ).pack(side='right')

    def _btn(self, parent, text, cmd, bg='#2c3440', fg=FG, font_size=8):
        return tk.Button(
            parent, text=text, command=cmd, bg=bg, fg=fg,
            activebackground=bg, activeforeground=fg,
            relief='flat', bd=0, padx=6, pady=4,
            font=('TkDefaultFont', font_size, 'bold'), cursor='hand2'
        )

    # Coordinate helpers (uniform aspect ratio)
    def _update_transform(self):
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        wx_span = WORLD_X_MAX - WORLD_X_MIN
        wy_span = WORLD_Y_MAX - WORLD_Y_MIN
        scale = min(cw / wx_span, ch / wy_span)
        ox = (cw - wx_span * scale) * 0.5 - WORLD_X_MIN * scale
        oy = (ch + wy_span * scale) * 0.5 + WORLD_Y_MIN * scale
        self.canvas_transform = (scale, ox, oy)

    def _w2c(self, wx, wy):
        scale, ox, oy = self.canvas_transform
        return ox + wx * scale, oy - wy * scale

    def _c2w(self, cx, cy):
        scale, ox, oy = self.canvas_transform
        return (cx - ox) / scale, (oy - cy) / scale

    def _find_wp_near(self, cx, cy, tol_px=11.0):
        best_i, best_d = None, tol_px
        for i, (wx, wy) in enumerate(self.waypoints):
            px, py = self._w2c(wx, wy)
            d = math.hypot(cx - px, cy - py)
            if d < best_d:
                best_d = d
                best_i = i
        return best_i

    # Mouse interaction
    def _on_mouse_down(self, event):
        wx, wy = self._c2w(event.x, event.y)
        if self.freehand_var.get():
            self.waypoints = [(wx, wy)]
            self.active_mode_label = 'Freehand'
            self.drag_index = -1
            self._redraw_canvas()
            return
        hit = self._find_wp_near(event.x, event.y)
        if hit is not None:
            self.drag_index = hit
        else:
            self.waypoints.append((wx, wy))
            self.active_mode_label = 'Custom'
            self.drag_index = len(self.waypoints) - 1
            self._redraw_canvas()

    def _on_mouse_drag(self, event):
        wx, wy = self._c2w(event.x, event.y)
        if self.freehand_var.get() and self.drag_index == -1:
            if self.waypoints:
                lx, ly = self.waypoints[-1]
                if math.hypot(wx - lx, wy - ly) >= 0.5:
                    self.waypoints.append((wx, wy))
                    self._redraw_canvas()
            return
        if self.drag_index is not None and 0 <= self.drag_index < len(self.waypoints):
            self.waypoints[self.drag_index] = (wx, wy)
            self.active_mode_label = 'Custom'
            self._redraw_canvas()

    def _on_mouse_up(self, _event):
        if self.drag_index is not None and self.freehand_var.get() and len(self.waypoints) >= 2:
            self._send_path()
        self.drag_index = None

    # Control callbacks
    def _send_path(self):
        if not self.waypoints:
            return
        self.paused = False
        self.node.publish_paused(False)
        self.node.publish_waypoints_world(self.waypoints, loop=self.loop_var.get())

    def _undo_wp(self):
        if self.waypoints:
            self.waypoints.pop()
            self._redraw_canvas()

    def _clear_wps(self):
        self.waypoints = []
        self.active_mode_label = 'Cleared'
        self._redraw_canvas()

    def _play(self):
        self.paused = False
        self.node.publish_paused(False)

    def _pause(self):
        self.paused = True
        self.node.publish_paused(True)

    def _stop_zero(self):
        self.paused = True
        self.node.publish_zero_vel()

    def _on_speed_change(self, _val):
        spd = float(self.speed_var.get())
        self.speed_label.config(text=f'{spd:.2f} m/s')
        self.node.publish_speed(spd)

    def _on_loop_toggle(self):
        self.node.publish_loop(self.loop_var.get())

    def _apply_preset(self, name):
        self.waypoints = list(PRESETS_WORLD[name])
        self.active_mode_label = name
        self.loop_var.set(True)
        self._send_path()
        self._redraw_canvas()

    # Drawing
    def _draw_rect_world(self, cx, cy, sx, sy, fill, outline=''):
        x0, y0 = self._w2c(cx - sx * 0.5, cy + sy * 0.5)
        x1, y1 = self._w2c(cx + sx * 0.5, cy - sy * 0.5)
        self.canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline=outline)

    def _redraw_canvas(self):
        self._update_transform()
        c = self.canvas
        c.delete('all')

        # Asphalt road_loop matching pad_world.sdf
        self._draw_rect_world(6.0, 0.0, 20.0, 4.0, ASPHALT)
        self._draw_rect_world(6.0, 6.0, 16.0, 4.0, ASPHALT)
        self._draw_rect_world(0.0, 3.0, 4.0, 10.0, ASPHALT)
        self._draw_rect_world(12.0, 3.0, 4.0, 10.0, ASPHALT)

        # White outer shoulder lines
        self._draw_rect_world(6.0, -1.9, 19.8, 0.10, WHITE)
        self._draw_rect_world(6.0, 7.9, 15.8, 0.10, WHITE)

        # Yellow center dashes
        for x in (0.0, 3.0, 6.0, 9.0, 12.0):
            self._draw_rect_world(x, 0.0, 1.4, 0.14, YELLOW)
            self._draw_rect_world(x, 6.0, 1.4, 0.14, YELLOW)
        for y in (2.0, 4.0):
            self._draw_rect_world(0.0, y, 0.14, 1.2, YELLOW)
            self._draw_rect_world(12.0, y, 0.14, 1.2, YELLOW)

        # Active path (red line + numbered waypoint dots)
        if len(self.waypoints) >= 2:
            pts_px = []
            for wx, wy in self.waypoints:
                px, py = self._w2c(wx, wy)
                pts_px.extend([px, py])
            if self.loop_var.get():
                px0, py0 = self._w2c(self.waypoints[0][0], self.waypoints[0][1])
                pts_px.extend([px0, py0])
            c.create_line(*pts_px, fill=RED, width=2, capstyle='round', joinstyle='round')

        show_nums = len(self.waypoints) <= 12
        for i, (wx, wy) in enumerate(self.waypoints):
            px, py = self._w2c(wx, wy)
            r = 5 if show_nums else 3
            c.create_oval(px - r, py - r, px + r, py + r, fill=RED, outline='white', width=1)
            if show_nums:
                c.create_text(px, py - 10, text=str(i), fill='white', font=('TkDefaultFont', 7, 'bold'))

        # Landing pad (blue 1.8m square + velocity arrow)
        self._draw_rect_world(self.node.pad_x, self.node.pad_y, 1.8, 1.8, BLUE, outline='white')
        if self.node.pad_speed > 0.03:
            p0 = self._w2c(self.node.pad_x, self.node.pad_y)
            arrow_scale = 2.2
            p1 = self._w2c(
                self.node.pad_x + self.node.pad_vx * arrow_scale,
                self.node.pad_y + self.node.pad_vy * arrow_scale,
            )
            c.create_line(p0[0], p0[1], p1[0], p1[1], fill=CYAN, width=2, arrow=tk.LAST)

        # Drone (green dot + heading arrow)
        dx, dy = self._w2c(self.node.drone_x, self.node.drone_y)
        # NED heading 0 = North (+Y ENU), clockwise positive
        hx = math.sin(self.node.drone_heading)
        hy = math.cos(self.node.drone_heading)
        hx1, hy1 = self._w2c(self.node.drone_x + hx * 1.4, self.node.drone_y + hy * 1.4)
        c.create_line(dx, dy, hx1, hy1, fill=GREEN, width=2, arrow=tk.LAST)
        c.create_oval(dx - 6, dy - 6, dx + 6, dy + 6, fill=GREEN, outline='black', width=1)

    def _update_cards(self):
        # Drone card
        if self.node.drone_armed:
            self.drone_badge.config(text='ARMED', bg='#1d3528', fg=GREEN)
        else:
            self.drone_badge.config(text='DISARMED', bg='#3a2224', fg=RED)
        hdg_deg = (math.degrees(self.node.drone_heading) + 360.0) % 360.0
        agl_str = f'{self.node.drone_agl:.2f}' if self.node.drone_valid else '--'
        spd_str = f'{self.node.drone_speed:.2f}' if self.node.drone_valid else '--'
        self.drone_info.config(
            text=f'Mode: {self.node.drone_mode}\nAGL: {agl_str} m  Spd: {spd_str} m/s\nHdg: {hdg_deg:5.1f}°'
        )

        # Pad card
        is_moving = (not self.paused) and (self.node.pad_speed > 0.02)
        if self.paused:
            self.pad_badge.config(text='PAUSED', bg='#3a321a', fg=AMBER)
        elif is_moving:
            self.pad_badge.config(text='MOVING', bg='#1d3528', fg=GREEN)
        else:
            self.pad_badge.config(text='IDLE', bg='#2c3440', fg=MUTED)

        if self.node.marker_visible and self.node.marker_id >= 0:
            fg_m = GREEN if self.node.marker_id == 0 else CYAN
            self.marker_badge.config(text=f'ID {self.node.marker_id}', bg='#173338', fg=fg_m)
        else:
            self.marker_badge.config(text='LOST', bg='#3a2224', fg=RED)

        self.pad_info.config(
            text=(
                f'Path: {self.active_mode_label}\n'
                f'Spd: {self.node.pad_speed:.2f} m/s\n'
                f'Pos: ({self.node.pad_x:.1f}, {self.node.pad_y:.1f})'
            )
        )

    def _tick(self):
        if not rclpy.ok():
            self._on_close()
            return
        try:
            for _ in range(10):
                rclpy.spin_once(self.node, timeout_sec=0.0)
        except Exception:
            pass
        self._update_cards()
        self._redraw_canvas()
        self.root.after(100, self._tick)  # ~10 Hz lightweight redraw

    def _on_close(self):
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main(args=None):
    rclpy.init(args=args)
    node = PadGuiNode()
    try:
        app = PadGuiApp(node)
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
