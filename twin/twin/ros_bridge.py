"""Link between the digital twin and ROS 2 through rosbridge (websocket, default ws://localhost:9090).

The twin plays the role of the boat and its sensors, the way Gazebo does for a ROS robot:
  publishes   /clock                      rosgraph_msgs/Clock            simulated time (nodes run with use_sim_time)
              /tf                         tf2_msgs/TFMessage             map -> base_link -> camera_optical (live)
              /odom                       nav_msgs/Odometry              boat pose and speed
              /camera/camera_info         sensor_msgs/CameraInfo         intrinsics of the robot camera
              /perception/detections      vision_msgs/Detection2DArray   boxes from the perception networks
                                                                         (or, for planner tests, from an ideal sensor)
              /camera/image_raw/compressed sensor_msgs/CompressedImage   (optional, 2 Hz, for rqt / RViz)
              /mission/route              nav_msgs/Path                  scenario waypoints
              /mission/cruise_speed       std_msgs/Float32
  subscribes  /cmd_vel                    geometry_msgs/Twist            forward speed and yaw rate for the boat
              /planner/status             maritime_msgs/PlannerStatus    shown in the interface
              /obstacles/tracks           maritime_msgs/ObstacleArray    shown in the interface
Frames follow REP 103/105: map is ENU (x east, y north, z up, z = 0 at the mean sea surface), base_link is
x forward, y left, z up; camera_optical is x right, y down, z forward.
"""
import base64
import math
import threading
import time

import cv2
import numpy as np

NAMES = ['powered_vessel', 'sailboat', 'small_craft', 'navigation_marker', 'person_in_water', 'other_obstacle']


def stamp(t):
    sec = int(math.floor(t))
    return {'sec': sec, 'nanosec': int((t - sec) * 1e9)}


def rot_to_quat(R):
    """3x3 rotation matrix -> (x, y, z, w)."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return (0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s)
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return ((R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s)
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return ((R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s)


def frame_of(render, np_, axes):
    """World pose of a Panda node with ROS axes. axes: three Panda-local vectors that are the ROS x, y, z axes."""
    p = np_.get_pos(render)
    cols = [render.get_relative_vector(np_, a) for a in axes]
    R = np.array([[c.x, c.y, c.z] for c in cols]).T
    return np.array([p.x, p.y, p.z]), R


BASE_AXES = ((0, 1, 0), (-1, 0, 0), (0, 0, 1))      # robot node: +Y forward, +X starboard
OPTICAL_AXES = ((1, 0, 0), (0, 0, -1), (0, 1, 0))   # camera node: +X right, -Z down, +Y forward


def tf_msg(parent, child, t, pos, R):
    q = rot_to_quat(R)
    return {'header': {'stamp': stamp(t), 'frame_id': parent}, 'child_frame_id': child,
            'transform': {'translation': {'x': float(pos[0]), 'y': float(pos[1]), 'z': float(pos[2])},
                          'rotation': {'x': q[0], 'y': q[1], 'z': q[2], 'w': q[3]}}}


class RosBridge:
    def __init__(self, app, host='localhost', port=9090):
        self.app, self.host, self.port = app, host, int(port)
        self.ros = None
        self.connected = False
        self.error = ''
        self.status = None              # latest /planner/status (dict)
        self.tracks = None              # latest /obstacles/tracks (dict)
        self.tracks_wall = self.status_wall = 0.0
        self.cmd_count = 0
        self.last_tf_t = self.last_route_t = self.last_img_t = self.last_ideal_t = -1e9
        self.publish_images = False
        self.source = 'detector'        # 'detector' or 'ideal'
        self.rng = np.random.default_rng(7)
        self.topics = {}
        threading.Thread(target=self._connect, daemon=True).start()

    # ------------------------------------------------------------------ connection
    def _connect(self):
        try:
            import roslibpy
        except ImportError:
            self.error = 'roslibpy is not installed (pip install roslibpy)'
            return
        try:
            self.ros = roslibpy.Ros(host=self.host, port=self.port)
            self.ros.run(timeout=5)
        except Exception as e:
            self.error = f'no rosbridge at ws://{self.host}:{self.port} ({type(e).__name__})'
            self.ros = None
            return
        T = lambda name, typ: roslibpy.Topic(self.ros, name, typ, queue_size=1)
        pubs = {'clock': ('/clock', 'rosgraph_msgs/msg/Clock'), 'tf': ('/tf', 'tf2_msgs/msg/TFMessage'),
                'odom': ('/odom', 'nav_msgs/msg/Odometry'), 'info': ('/camera/camera_info', 'sensor_msgs/msg/CameraInfo'),
                'det': ('/perception/detections', 'vision_msgs/msg/Detection2DArray'),
                'img': ('/camera/image_raw/compressed', 'sensor_msgs/msg/CompressedImage'),
                'route': ('/mission/route', 'nav_msgs/msg/Path'), 'speed': ('/mission/cruise_speed', 'std_msgs/msg/Float32')}
        for k, (name, typ) in pubs.items():
            self.topics[k] = T(name, typ)
            self.topics[k].advertise()
        T('/cmd_vel', 'geometry_msgs/msg/Twist').subscribe(self._on_cmd)
        T('/planner/status', 'maritime_msgs/msg/PlannerStatus').subscribe(self._on_status)
        T('/obstacles/tracks', 'maritime_msgs/msg/ObstacleArray').subscribe(self._on_tracks)
        self.connected = True
        self.error = ''

    def close(self):
        self.connected = False
        if self.ros is not None:
            try:
                for t in self.topics.values():
                    t.unadvertise()
                self.ros.close()
            except Exception:
                pass

    def alive(self):
        return self.connected and self.ros is not None and self.ros.is_connected

    def _pub(self, key, msg):
        if not self.alive():
            return
        try:
            import roslibpy
            self.topics[key].publish(roslibpy.Message(msg))
        except Exception as e:
            self.error = f'{type(e).__name__}: {e}'

    # ------------------------------------------------------------------ incoming
    def _on_cmd(self, m):
        r = self.app.robot
        r.cmd = (float(m['linear']['x']), float(m['angular']['z']))
        r.cmd_t = self.app.t
        self.cmd_count += 1

    def _on_status(self, m):
        self.status, self.status_wall = m, time.time()

    def _on_tracks(self, m):
        self.tracks, self.tracks_wall = m, time.time()

    # ------------------------------------------------------------------ outgoing (called every frame by the app)
    def step(self, t):
        if not self.alive():
            return
        a = self.app
        self._pub('clock', {'clock': stamp(t)})
        if t - self.last_tf_t >= 1 / 30:
            self.last_tf_t = t
            pb, Rb = frame_of(a.render, a.robot.np, BASE_AXES)
            pc, Rc = frame_of(a.render, a.robot.cam_mount, OPTICAL_AXES)
            Rbc = Rb.T @ Rc
            pbc = Rb.T @ (pc - pb)
            self._pub('tf', {'transforms': [tf_msg('map', 'base_link', t, pb, Rb),
                                            tf_msg('base_link', 'camera_optical', t, pbc, Rbc)]})
            q = rot_to_quat(Rb)
            self._pub('odom', {'header': {'stamp': stamp(t), 'frame_id': 'map'}, 'child_frame_id': 'base_link',
                               'pose': {'pose': {'position': {'x': float(pb[0]), 'y': float(pb[1]), 'z': float(pb[2])},
                                                 'orientation': {'x': q[0], 'y': q[1], 'z': q[2], 'w': q[3]}},
                                        'covariance': [0.0] * 36},
                               'twist': {'twist': {'linear': {'x': float(a.robot.speed), 'y': 0.0, 'z': 0.0},
                                                   'angular': {'x': 0.0, 'y': 0.0, 'z': float(a.robot.yaw_rate)}},
                                         'covariance': [0.0] * 36}})
        if t - self.last_route_t >= 1.0:
            self.last_route_t = t
            self._pub('route', {'header': {'stamp': stamp(t), 'frame_id': 'map'},
                                'poses': [{'header': {'stamp': stamp(t), 'frame_id': 'map'},
                                           'pose': {'position': {'x': float(x), 'y': float(y), 'z': 0.0},
                                                    'orientation': {'x': 0.0, 'y': 0.0, 'z': 0.0, 'w': 1.0}}}
                                          for x, y in a.scn['route']]})
            self._pub('speed', {'data': float(a.scn['speed'])})
            self._camera_info(t)
        if self.publish_images and a.last_frame is not None and t - self.last_img_t >= 0.5:
            self.last_img_t = t
            ok, jpg = cv2.imencode('.jpg', a.last_frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            self._pub('img', {'header': {'stamp': stamp(t), 'frame_id': 'camera_optical'}, 'format': 'jpeg',
                              'data': base64.b64encode(jpg.tobytes()).decode()})
        if self.source == 'ideal' and t - self.last_ideal_t >= 1.0 / a.a.rate and a.pending is not None:
            self.last_ideal_t = t
            self._ideal_detections()

    def _camera_info(self, t):
        a = self.app
        f = a.focal_px()
        W, H = 1280, 720
        self._pub('info', {'header': {'stamp': stamp(t), 'frame_id': 'camera_optical'}, 'height': H, 'width': W,
                           'distortion_model': 'plumb_bob', 'd': [0.0] * 5,
                           'k': [f, 0.0, W / 2, 0.0, f, H / 2, 0.0, 0.0, 1.0],
                           'r': [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                           'p': [f, 0.0, W / 2, 0.0, 0.0, f, H / 2, 0.0, 0.0, 0.0, 1.0, 0.0]})

    def _det_msg(self, t, items):
        """items: list of (class_name, score, (x1, y1, x2, y2))."""
        dets = []
        for i, (name, score, (x1, y1, x2, y2)) in enumerate(items):
            dets.append({'header': {'stamp': stamp(t), 'frame_id': 'camera_optical'}, 'id': str(i),
                         'results': [{'hypothesis': {'class_id': name, 'score': float(score)},
                                      'pose': {'pose': {'position': {'x': 0.0, 'y': 0.0, 'z': 0.0},
                                                        'orientation': {'x': 0.0, 'y': 0.0, 'z': 0.0, 'w': 1.0}},
                                               'covariance': [0.0] * 36}}],
                         'bbox': {'center': {'position': {'x': (x1 + x2) / 2, 'y': (y1 + y2) / 2}, 'theta': 0.0},
                                  'size_x': float(x2 - x1), 'size_y': float(y2 - y1)}})
        return {'header': {'stamp': stamp(t), 'frame_id': 'camera_optical'}, 'detections': dets}

    def on_result(self, r, t_capture):
        """A perception result for the frame captured at sim time t_capture (called by the app)."""
        if self.source != 'detector' or not self.alive():
            return
        items = [(d['name'], d['score'], d['box']) for d in r['detections'] if d['kept']]
        self._pub('det', self._det_msg(t_capture, items))

    def _ideal_detections(self):
        """Planner test sensor: the exact boxes with 1.5 px jitter, 10 % missed detections, objects >= 8 px only."""
        fid, tcap, gts, hz, bf, t_cap = self.app.pending
        items = []
        for g in gts:
            x1, y1, x2, y2 = g['box']
            if y2 - y1 < 8 or self.rng.random() < 0.10:
                continue
            j = self.rng.normal(0, 1.5, 4)
            items.append((g['name'], 0.9, (x1 + j[0], y1 + j[1], x2 + j[2], y2 + j[3])))
        self._pub('det', self._det_msg(t_cap, items))
