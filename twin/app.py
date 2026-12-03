"""Maritime perception digital twin: an aqua robot with a bow camera in a 3D ocean.

  python twin/app.py                                   # the twin with its control interface
  python twin/app.py --scenario search_and_rescue      # pick a scenario (see --list)
  python twin/app.py --backend pi --pi-host <pi-ip>   # perception on the Raspberry Pi (+ FPGA)
  python twin/app.py --no-gui                          # plain 3D window, keyboard only
  python twin/app.py --record                          # save frames + exact labels + predictions

Keys (click the 3D view first)
  W/S/A/D drive (switches the autopilot off)   SPACE autopilot on/off   1-8 sea state (Beaufort)
  T lighting (day/golden/overcast/dusk/fog)    R rain on/off            N next scenario
  V chase view / robot-camera view            G ground-truth boxes     M water-mask view   P perception on/off
  C recording on/off      H help              ESC quit (writes the score report)
  Mouse in chase view: drag to orbit around the robot, wheel to zoom
"""
import argparse
import json
import math
import sys
import time
from collections import OrderedDict, deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

try:                      # ONNX Runtime must be loaded before Panda3D on Windows (conflicting DLLs crash otherwise)
    import onnxruntime  # noqa: F401
except ImportError:
    pass
import cv2
import numpy as np
from panda3d.core import loadPrcFileData

W, H = 1280, 720          # robot camera resolution (the frames sent to perception)
CLASS_COL = [(1.0, 0.55, 0.0), (0.2, 0.8, 1.0), (0.3, 1.0, 0.3), (1.0, 0.2, 1.0), (1.0, 0.15, 0.15), (0.85, 0.85, 0.85)]
LIGHTS = ['day', 'golden', 'overcast', 'dusk', 'fog']


def parse():
    from twin.scenarios import SCENARIOS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario', default='all_classes', choices=list(SCENARIOS))
    ap.add_argument('--list', action='store_true', help='list the scenarios and exit')
    ap.add_argument('--backend', choices=['local', 'pi', 'none'], default=None, help='default: saved setting, else local')
    ap.add_argument('--pi-host', default=None)
    ap.add_argument('--pi-port', type=int, default=5600)
    ap.add_argument('--models', default=str(HERE / 'models'))
    ap.add_argument('--sprites', default=str(HERE / 'assets' / 'sprites'))
    ap.add_argument('--beaufort', type=int, default=None, help='override the scenario sea state')
    ap.add_argument('--lighting', choices=LIGHTS, default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--view', choices=['chase', 'camera'], default='chase',
                    help='chase: see the robot, with its camera feed in the corner; camera: full robot camera')
    ap.add_argument('--rate', type=float, default=15.0, help='max camera frames per second sent to perception')
    ap.add_argument('--record', action='store_true')
    ap.add_argument('--out', default=str(HERE / 'runs'))
    ap.add_argument('--settings', default=str(HERE / 'settings.json'), help='interface settings file')
    ap.add_argument('--no-gui', action='store_true', help='plain 3D window without the control interface')
    ap.add_argument('--video', action='store_true', help='record the whole simulator window to runs/videos/ (interface only)')
    ap.add_argument('--video-fps', type=float, default=12.0)
    ap.add_argument('--post', choices=['cpu', 'fpga', 'both'], default=None, help='detector post-processing on the Pi')
    ap.add_argument('--view-switch', type=float, default=0.0, metavar='S', help='alternate chase / camera view every S seconds')
    ap.add_argument('--ros', default=None, metavar='HOST[:PORT]', help='connect to ROS 2 through rosbridge, e.g. localhost:9090')
    ap.add_argument('--control', choices=['route', 'ros'], default='route', help='who steers: scripted route or ROS /cmd_vel')
    ap.add_argument('--ros-detections', choices=['detector', 'ideal'], default='detector',
                    help='detections sent to ROS: perception networks, or ideal sensor (ground truth + noise, planner tests)')
    ap.add_argument('--headless', action='store_true', help='render off-screen (tests, dataset generation)')
    ap.add_argument('--duration', type=float, default=0.0, help='quit after this many simulated seconds')
    ap.add_argument('--snapshots', type=int, default=0, help='save this many evenly spaced HUD-free frames')
    ap.add_argument('--no-camera-fx', action='store_true', help='send the clean render (no blur, noise, JPEG)')
    return ap.parse_args()


def camera_effects(img, rng, blur=0.7, noise=2.5, jpeg=80):
    """Make the clean render look like a real camera stream: lens blur, sensor noise, JPEG compression."""
    if blur > 0.05:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if noise > 0.05:
        n = rng.standard_normal(img.shape, dtype=np.float32)
        n *= noise
        n += img
        img = np.clip(n, 0, 255, out=n).astype(np.uint8)
    if jpeg < 100:
        ok, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg)])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img


def main():
    args = parse()
    from twin.scenarios import SCENARIOS
    if args.list:
        for k, s in SCENARIOS.items():
            print(f'{k:18s} B{s["beaufort"]}  {s["lighting"]:8s}  {s["title"]}')
        return
    gui = not (args.headless or args.no_gui)
    loadPrcFileData('', f'win-size {W} {H}\nwindow-title Maritime Perception Digital Twin\n'
                        'framebuffer-multisample 1\nmultisamples 4\naudio-library-name null\n'
                        'show-frame-rate-meter 0\n' + ('window-type offscreen\nsync-video 0\n' if args.headless else 'sync-video 1\n'))
    if not gui:
        args.backend = args.backend or 'local'
        TwinApp(args).run()
        return
    from twin.control_panel import ControlPanel
    ui = ControlPanel(args)                    # builds the interface; the 3D view is embedded in its centre
    app = TwinApp(args, parent=ui.view_handle(), size=ui.view_size(), ui=ui)
    ui.attach(app)
    ui.run()


from direct.showbase.ShowBase import ShowBase
from direct.gui.OnscreenText import OnscreenText
from panda3d.core import (BitMask32, CardMaker, LineSegs, PerspectiveLens, SamplerState, TextNode, Texture,
                          TransparencyAttrib, LVector3f, WindowProperties)


class TwinApp(ShowBase):
    def __init__(self, a, parent=None, size=None, ui=None):
        self.ui = ui
        if parent is None:
            ShowBase.__init__(self)
        else:                                  # embedded in the control interface window
            ShowBase.__init__(self, windowType='none')
            props = WindowProperties()
            props.set_parent_window(parent)
            props.set_origin(0, 0)
            props.set_size(*(size or (W, H)))
            self.open_default_window(props=props, type='onscreen')
        from twin.env import Environment
        from twin.objects import SpriteBank
        from twin.robot import Robot
        from twin.metrics import Scoreboard
        self.a = a
        self.base = self              # objects reach the scene graph through world.base
        self.disable_mouse()
        self.set_background_color(0.08, 0.10, 0.13, 1)
        self.env = Environment(self)
        self.bank = SpriteBank(a.sprites)
        self.robot = Robot(self, self.env)
        self.chase_lens = PerspectiveLens()
        self.chase_lens.set_fov(60, 60 * H / W)
        self.chase_lens.set_near_far(0.3, 9000)
        self.chase_pos = None
        self.orbit = {'yaw': 21.8, 'dist': 10.8, 'height': 4.5}     # chase camera, relative to the robot's stern
        self.drag = None
        # off-screen copy of the robot camera for perception (no HUD in it)
        self.ptex = Texture()
        self.pbuf = self.win.make_texture_buffer('perception', W, H, self.ptex, to_ram=True)
        self.pbuf.set_sort(-10)
        self.pcam = self.make_camera(self.pbuf, lens=self.robot.lens)
        self.pcam.reparent_to(self.robot.cam_mount)
        # rain streaks belong to the robot camera only: the main window camera uses mask bit 1, the perception camera bit 0
        self.cam.node().set_camera_mask(BitMask32.bit(1))
        self.pcam.node().set_camera_mask(BitMask32.bit(0))
        self.rain_parent = self.robot.cam_mount.attach_new_node('rain_parent')
        self.rain_parent.hide(BitMask32.bit(1))
        self.env.attach_rain(self.rain_parent, self.robot.hfov, self.robot.aspect)
        self.cam_cfg = {'height': 2.2, 'pitch': -2.0, 'roll': 0.0, 'hfov': 70.0}
        self.fx = {'on': not a.no_camera_fx, 'blur': 0.7, 'noise': 2.5, 'jpeg': 80}
        self.pset = {'conf': 0.25, 'iou': 0.45, 'gate': True, 'gate_margin': 20.0, 'mirror_sea': True, 'post': 'fpga'}
        self.objects = []
        self.board = Scoreboard()
        self.keys = {}
        for k in 'wasd':
            self.accept(k, self.keys.__setitem__, [k, True])
            self.accept(k + '-up', self.keys.__setitem__, [k, False])
        for i in range(1, 9):
            self.accept(str(i), self.set_beaufort, [i])
        self.accept('t', self.cycle_light)
        self.accept('r', lambda: self.env.set_rain(0.0 if self.env.rain > 0 else 0.6))
        self.accept('n', self.next_scenario)
        self.accept('v', self.toggle_view)
        self.accept('g', lambda: setattr(self, 'show_gt', not self.show_gt))
        self.accept('m', lambda: setattr(self, 'show_mask', not self.show_mask))
        self.accept('p', lambda: setattr(self, 'perceive', not self.perceive))
        self.accept('c', self.toggle_record)
        self.accept('h', lambda: self.help.show() if self.help.is_hidden() else self.help.hide())
        self.accept('space', lambda: setattr(self.robot, 'autopilot', not self.robot.autopilot))
        self.accept('escape', self.quit)
        self.accept('mouse1', self._drag_start)
        self.accept('mouse1-up', lambda: setattr(self, 'drag', None))
        self.accept('wheel_up', self._zoom, [0.88])
        self.accept('wheel_down', self._zoom, [1.0 / 0.88])
        self.show_gt, self.show_det, self.show_horizon, self.show_mask = True, True, True, True
        self.perceive = True
        self.hud = OnscreenText(text='', pos=(-1.75, 0.94), scale=0.042, fg=(1, 1, 1, 1), align=TextNode.A_left,
                                shadow=(0, 0, 0, 0.9), mayChange=True)
        self.help = OnscreenText(text=__doc__.split('Keys')[1], pos=(-1.75, -0.35), scale=0.038, fg=(1, 1, 0.7, 1),
                                 align=TextNode.A_left, shadow=(0, 0, 0, 1))
        self.help.hide()
        if ui is not None:
            self.hud.hide()                     # the interface panels show everything the HUD text would
        self.overlay = self.pixel2d.attach_new_node('overlay')
        self.overlay.set_bin('fixed', 10)       # boxes on top of the camera feed
        # semantic segmentation (water / sky / obstacle) laid over the camera feed, under the boxes
        self.mask_tex = Texture()
        self.mask_tex.set_magfilter(SamplerState.FT_nearest)
        cm = CardMaker('mask')
        cm.set_frame(0, 1, -1, 0)
        self.mask_card = self.pixel2d.attach_new_node(cm.generate())
        self.mask_card.set_texture(self.mask_tex)
        self.mask_card.set_transparency(TransparencyAttrib.M_alpha)
        self.mask_card.set_bin('fixed', 5)
        self.mask_card.hide()
        self.mask_ready = False
        # the robot camera feed (the same texture that is sent to perception): small in chase view, full in camera view
        cm = CardMaker('feed_bg')                # plain background around the letterboxed feed in camera view
        cm.set_frame(0, 1, -1, 0)
        self.feed_bg = self.pixel2d.attach_new_node(cm.generate())
        self.feed_bg.set_color(0.08, 0.10, 0.13, 1)
        self.feed_bg.set_bin('fixed', -5)
        self.feed_bg.hide()
        cm = CardMaker('feed')
        cm.set_frame(0, 1, -1, 0)
        self.feed = self.pixel2d.attach_new_node(cm.generate())
        self.feed.set_texture(self.ptex)
        self.feed.set_bin('fixed', 0)
        tn = TextNode('feed_label')
        tn.set_text('robot camera')
        tn.set_text_color(1, 1, 1, 1)
        tn.set_shadow(0.05, 0.05)
        tn.set_shadow_color(0, 0, 0, 1)
        self.feed_label = self.pixel2d.attach_new_node(tn)
        self.feed_label.set_scale(15)
        self.feed_label.set_bin('fixed', 20)
        self.win_size = None
        self.fpv = a.view != 'chase'
        self.set_view()
        # perception
        self.backend, self.backend_kind, self.backend_msg = None, 'none', ''
        self.result = None
        self.t, self.frame_id, self.last_submit, self.pending = 0.0, 0, -1.0, None
        self.fx_rng = np.random.default_rng(a.seed)
        self.last_record = -1.0
        self.gt_log = OrderedDict()
        self.last_result_id = -1
        self.result_times = deque(maxlen=60)
        self.hz_errs = deque(maxlen=400)        # signed horizon errors (left, right) in px, for calibration
        self.det_log = deque(maxlen=300)
        self.post_stats = {k: deque(maxlen=200) for k in ('cpu', 'fpga', 'fpga_us', 'server', 'e2e', 'agree')}
        self.ros = None
        self.robot.mode = a.control
        self.safety = {}
        self.last_frame = None
        self.run_dir = None
        self.snap_times = [a.duration * (i + 1) / (a.snapshots + 1) for i in range(a.snapshots)] if a.snapshots and a.duration else []
        self.scenario_names = list(__import__('twin.scenarios', fromlist=['SCENARIOS']).SCENARIOS)
        self.load_scenario(a.scenario)
        if ui is None:
            self.set_backend(a.backend or 'local', a.pi_host, a.pi_port)
            if a.backend == 'pi' and self.backend is None:
                sys.exit(f'Raspberry Pi backend: {self.backend_msg}')
        if a.record:
            self.toggle_record()
        if a.ros:
            host, _, port = a.ros.partition(':')
            self.connect_ros(host or 'localhost', int(port or 9090), a.ros_detections)
        self.task_mgr.add(self.update, 'update')

    # ------------------------------------------------------------ perception backend & settings
    def set_backend(self, kind, host=None, port=5600, jpeg=90):
        """Switch perception to 'local' (laptop ONNX), 'pi' (Raspberry Pi server) or 'none'. Returns an error text or None."""
        if self.backend is not None:
            self.backend.stop()
        self.backend, self.backend_kind, self.result = None, 'none', None
        self.board.reset()
        self.hz_errs.clear()
        try:
            if kind == 'local':
                from twin.backends import LocalBackend
                self.backend = LocalBackend(self.a.models)
            elif kind == 'pi':
                if not host:
                    raise ValueError('enter the Pi address')
                from twin.backends import PiBackend
                self.backend = PiBackend(host, int(port), jpeg_quality=int(jpeg))
        except Exception as e:
            self.backend_msg = f'{type(e).__name__}: {e}'
            return self.backend_msg
        self.backend_kind = kind if self.backend else 'none'
        self.backend_msg = ''
        self.apply_perception_settings()
        return None

    def set_perception_settings(self, **kw):
        self.pset.update(kw)
        self.apply_perception_settings()

    def apply_perception_settings(self):
        b = self.backend
        if b is None:
            return
        if hasattr(b, 'p'):                     # laptop: change the running engine directly
            for k, v in self.pset.items():
                setattr(b.p, k, v)
        else:                                   # Pi: sent with every frame, applied by the server
            b.settings = dict(self.pset)

    def set_camera(self, height=None, pitch=None, roll=None, hfov=None):
        """Camera mount (extrinsics) and lens (intrinsics) of the robot camera."""
        c = self.cam_cfg
        for k, v in (('height', height), ('pitch', pitch), ('roll', roll), ('hfov', hfov)):
            if v is not None:
                c[k] = float(v)
        r = self.robot
        r.cam_mount.set_pos(0, 1.66, c['height'])
        r.cam_mount.set_hpr(0, c['pitch'], c['roll'])
        if hfov is not None and abs(hfov - r.hfov) > 1e-6:
            r.hfov = c['hfov']
            r.lens.set_fov(r.hfov, math.degrees(2 * math.atan(math.tan(math.radians(r.hfov) / 2) / r.aspect)))
            self.env.attach_rain(self.rain_parent, r.hfov, r.aspect)

    def connect_ros(self, host='localhost', port=9090, source='detector'):
        from twin.ros_bridge import RosBridge
        self.disconnect_ros()
        self.ros = RosBridge(self, host, port)
        self.ros.source = source
        return self.ros

    def disconnect_ros(self):
        if self.ros is not None:
            self.ros.close()
        self.ros = None

    def set_control(self, mode):
        """'route': built-in scripted autopilot; 'ros': follow /cmd_vel from the ROS 2 avoidance planner."""
        self.robot.mode = mode
        if mode == 'route':
            self.robot.autopilot = True
        self.robot.cmd = None

    def _safety_step(self):
        """Exact clearance between the robot hull and every object (the planner never sees this)."""
        s = self.safety
        rb = self.robot
        closest = (float('inf'), None)
        for o in self.objects:
            c = math.hypot(o.x - rb.x, o.y - rb.y) - 2.1 - o.width / 2
            if c < closest[0]:
                closest = (c, o)
            key = id(o)
            inside, near = c < 0.0, c < 5.0
            prev = s['state'].get(key, (False, False))
            if inside and not prev[0]:
                s['collisions'] += 1
                s['events'].append((self.t, 'collision', o.name, c))
            if near and not prev[1]:
                s['near_misses'] += 1
                s['events'].append((self.t, 'near miss', o.name, c))
            s['state'][key] = (inside, near)
        if closest[1] is not None:
            s['closest'] = (closest[1].name, closest[0])
            s['min_clearance'] = min(s['min_clearance'], closest[0])
            if closest[0] < s['min_clearance'] + 1e-9:
                s['min_clearance_obj'] = closest[1].name

    def reset_safety(self):
        self.safety = {'collisions': 0, 'near_misses': 0, 'min_clearance': float('inf'), 'min_clearance_obj': '-',
                       'closest': ('-', float('inf')), 'state': {}, 'events': deque(maxlen=50), 'distance_m': 0.0}

    def focal_px(self):
        return (W / 2) / math.tan(math.radians(self.robot.hfov) / 2)

    # ------------------------------------------------------------ scenario & settings
    def load_scenario(self, name, seed=None):
        from twin.scenarios import build
        from twin.objects import FloatingObject
        import random
        if seed is not None:
            self.a.seed = int(seed)
        for o in self.objects:
            o.remove()
        s = build(name, self.a.seed)
        self.scn = s
        self.env.set_sea_state(self.a.beaufort or s['beaufort'])
        self.env.set_lighting(self.a.lighting or s['lighting'])
        self.env.set_rain(s['rain'])
        self.env.clear_coast()
        for bearing, dist, length, height in s['coast']:
            self.env.add_coast(90 - bearing, dist, length, height)
        rng = random.Random(self.a.seed)
        self.objects = [FloatingObject(self, o['name'], o['x'], o['y'], o['heading'], o['speed'], rng=rng) for o in s['objects']]
        self.robot.x, self.robot.y, self.robot.heading = 0.0, 0.0, math.pi / 2
        self.robot.set_route(s['route'], s['speed'])
        self.robot.autopilot = True
        self.sweep_i, self.sweep_t = 0, 0.0
        self.chase_pos = None
        self.board.reset()
        self.hz_errs.clear()
        for d in getattr(self, 'post_stats', {}).values():
            d.clear()
        self.reset_safety()
        self.robot.cmd = None
        self.a.beaufort = self.a.lighting = None      # overrides apply to the first scenario only

    def set_beaufort(self, b):
        self.env.set_sea_state(int(b))

    def cycle_light(self):
        self.env.set_lighting(LIGHTS[(LIGHTS.index(self.env.lighting_name) + 1) % len(LIGHTS)])

    def next_scenario(self):
        self.save_report()
        i = self.scenario_names.index(self.scn['name'])
        self.load_scenario(self.scenario_names[(i + 1) % len(self.scenario_names)])

    def toggle_view(self):
        self.fpv = not self.fpv
        self.set_view()

    def set_view(self):
        """Camera view: the robot camera feed fills the window. Chase view: 3D camera behind the robot + feed in the corner."""
        self.cam.reparent_to(self.render)
        self.cam.node().set_lens(self.chase_lens)
        self.cam.node().set_active(not self.fpv)      # no need to render the chase camera when the feed covers the view
        self.chase_pos = None
        self.win_size = None                          # re-layout the feed

    def _drag_start(self):
        if self.mouseWatcherNode.has_mouse() and not self.fpv:
            m = self.mouseWatcherNode.get_mouse()
            self.drag = (m.x, m.y)

    def _zoom(self, f):
        if not self.fpv:
            self.orbit['dist'] = max(4.0, min(80.0, self.orbit['dist'] * f))
            self.orbit['height'] = max(1.0, min(40.0, self.orbit['height'] * f))

    def toggle_record(self):
        if self.run_dir is None:
            stamp = time.strftime('%Y%m%d_%H%M%S')
            self.run_dir = Path(self.a.out) / f'{stamp}_{self.scn["name"]}'
            for sub in ('images', 'labels'):
                (self.run_dir / sub).mkdir(parents=True, exist_ok=True)
            self.pred_log = open(self.run_dir / 'predictions.jsonl', 'w')
            self.meta_log = open(self.run_dir / 'meta.jsonl', 'w')      # exact ground truth of every saved frame
            (self.run_dir / 'classes.txt').write_text('\n'.join(__import__('twin.objects', fromlist=['NAMES']).NAMES))
        else:
            self.pred_log.close()
            self.meta_log.close()
            self.save_report()
            self.run_dir = None

    def snapshot(self):
        """Save the window as you see it and the last camera frame that went to perception."""
        from panda3d.core import Filename
        d = Path(self.a.out) / 'snapshots'
        d.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        view = d / f'{stamp}_{self.scn["name"]}_view.png'
        self.win.save_screenshot(Filename.from_os_specific(str(view)))
        if self.last_frame is not None:
            cv2.imwrite(str(d / f'{stamp}_{self.scn["name"]}_camera.jpg'), self.last_frame)
        return d

    # ------------------------------------------------------------ per frame
    def update(self, task):
        dt = min(0.05, globalClock.get_dt()) if not self.a.headless else 1 / 30
        self.t += dt
        s = self.scn
        if s.get('sweep'):
            self.sweep_t += dt
            if self.sweep_t > s['sweep']['seconds']:
                self.sweep_t, self.sweep_i = 0.0, (self.sweep_i + 1) % len(s['sweep']['levels'])
                self.env.set_sea_state(s['sweep']['levels'][self.sweep_i])
        x0, y0 = self.robot.x, self.robot.y
        self.robot.update(self.t, dt, self.keys)
        self.safety['distance_m'] += math.hypot(self.robot.x - x0, self.robot.y - y0)
        cam_pos = self.robot.cam_pos()
        for o in self.objects:
            o.update(self.t, dt, cam_pos)
        sw = self.a.view_switch
        if sw and int(self.t / sw) != int((self.t - dt) / sw):
            self.toggle_view()
        if not self.fpv:
            self._chase(dt)
        self.env.update(self.t, self.cam.get_pos(self.render) if not self.fpv else cam_pos)
        self.capture()
        self.collect()
        self._safety_step()
        if self.ros is not None:
            self.ros.step(self.t)
        self.draw_hud()
        if self.a.duration and self.t >= self.a.duration:
            self.quit()
        return task.cont

    def _chase(self, dt):
        o = self.orbit
        if self.drag is not None and self.mouseWatcherNode.has_mouse():
            m = self.mouseWatcherNode.get_mouse()
            o['yaw'] = (o['yaw'] - (m.x - self.drag[0]) * 120) % 360
            o['height'] = max(1.0, min(40.0, o['height'] - (m.y - self.drag[1]) * 10))
            self.drag = (m.x, m.y)
        a = self.robot.heading + math.pi + math.radians(o['yaw'])
        want = LVector3f(self.robot.x + o['dist'] * math.cos(a), self.robot.y + o['dist'] * math.sin(a), o['height'])
        k = 1.0 if self.drag is not None else min(1.0, dt * 2.0)
        self.chase_pos = want if self.chase_pos is None else self.chase_pos + (want - self.chase_pos) * k
        self.cam.set_pos(self.chase_pos)
        self.cam.look_at(self.robot.np.get_pos() + LVector3f(0, 0, 1.5))

    def capture(self):
        """Pair the frame rendered last loop with the ground truth computed for it, and send it to perception."""
        from twin.groundtruth import object_boxes, horizon_line
        img = None
        period = 1.0 / self.a.rate
        due_submit = bool(self.backend) and self.perceive and self.t - self.last_submit >= period
        due_record = self.run_dir is not None and self.t - self.last_record >= period
        due_snap = bool(self.snap_times) and self.t >= self.snap_times[0]
        # read the frame back from the GPU only when someone needs it (perception, recording, snapshot)
        if self.pending is not None and (due_submit or due_record or due_snap) and self.ptex.has_ram_image():
            raw = self.ptex.get_ram_image_as('BGR')
            if len(raw) == W * H * 3:
                img = np.frombuffer(raw, np.uint8).reshape(H, W, 3)[::-1].copy()
        if img is not None:
            if self.fx['on']:
                img = camera_effects(img, self.fx_rng, self.fx['blur'], self.fx['noise'], self.fx['jpeg'])
            fid, tcap, gts, hz, bf, tsim = self.pending
            self.gt_log[fid] = (gts, hz, bf, tsim)
            while len(self.gt_log) > 4000:
                self.gt_log.popitem(last=False)
            self.last_frame = img
            if due_snap:
                self.snap_times.pop(0)
                d = Path(self.a.out) / 'snapshots'
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f'{self.scn["name"]}_B{bf}_{fid:05d}.jpg'), img)
                json.dump({'gt': gts, 'horizon': hz, 'beaufort': bf}, open(d / f'{self.scn["name"]}_B{bf}_{fid:05d}.json', 'w'))
            if due_record:
                self.last_record = self.t
                cv2.imwrite(str(self.run_dir / 'images' / f'{fid:06d}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                self.meta_log.write(json.dumps({'frame': fid, 'image': f'images/{fid:06d}.jpg', 't': round(tsim, 3),
                                                'scenario': self.scn['name'], 'beaufort': bf, 'lighting': self.env.lighting_name,
                                                'horizon': hz, 'gt': gts}) + '\n')
                with open(self.run_dir / 'labels' / f'{fid:06d}.txt', 'w') as f:
                    for g in gts:
                        x1, y1, x2, y2 = g['box']
                        f.write(f'{g["cls"]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n')
            if due_submit:
                self.backend.submit(fid, tcap, img)
                self.last_submit = self.t
        self.frame_id += 1
        gts = object_boxes(self.objects, self.pcam, self.robot.lens, self.render, W, H)
        hz = horizon_line(self.pcam, self.robot.lens, self.render, W, H)
        self.pending = (self.frame_id, time.perf_counter(), gts, hz, self.env.sea.beaufort, self.t)
        self.gts_now = gts
        self.hz_now = hz

    def collect(self):
        if not self.backend:
            return
        r = self.backend.latest()
        if r is None or r['frame_id'] == self.last_result_id:
            return
        self.last_result_id = r['frame_id']
        self.result = r
        self.result_times.append(time.perf_counter())
        tm, ps = r.get('timing_ms', {}), self.post_stats
        for key, val in (('cpu', tm.get('post_cpu')), ('fpga', tm.get('post_fpga')), ('server', tm.get('server_total')),
                         ('e2e', r.get('latency_ms')), ('fpga_us', (r.get('fpga') or {}).get('fpga_us'))):
            if val is not None:
                ps[key].append(val)
        if r.get('compare'):
            ps['agree'].append(r['compare']['identical_set'])
        for d in r['detections']:
            x1, y1, x2, y2 = d['box']
            self.det_log.append(f'{r["frame_id"]:6d}  {d["name"][:17]:17s} {d["score"]:.2f}  '
                                f'{x1:4.0f},{y1:4.0f},{x2:4.0f},{y2:4.0f}' + ('' if d['kept'] else '  gated'))
        gt = self.gt_log.get(r['frame_id'])
        if gt is not None and self.ros is not None:
            self.ros.on_result(r, gt[3])                # stamped with the frame's capture time (sim clock)
        if gt is not None:
            self.board.add(gt[0], r, gt[1], gt[2])
            h = r.get('horizon')
            if gt[1] is not None and h and h.get('agreement', 0) >= 0.5:
                self.hz_errs.append((h['y_left'] - gt[1][0], h['y_right'] - gt[1][1]))
            if self.run_dir is not None:
                rec = {k: v for k, v in r.items() if k != 'water_mask'}
                rec.update(gt=gt[0], horizon_gt=gt[1], beaufort=gt[2])
                self.pred_log.write(json.dumps(rec) + '\n')
        if self.show_mask and r.get('water_mask') is not None and r.get('mask_box'):
            self._mask_texture(r['water_mask'], r['mask_box'])

    def _mask_texture(self, mask, box):
        """Class map on the 640x384 letterbox (sent at 1/4 size) -> RGBA tint aligned with the 1280x720 camera frame.
        Obstacle red, water blue, sky grey; partly transparent so the image stays visible."""
        mh, mw = mask.shape[:2]
        k = mw / 640.0                                          # 160x96 map for the 640x384 letterbox
        left, top, r = box
        x0, y0 = int(round(left * k)), int(round(top * k))
        x1, y1 = int(round((left + W * r) * k)), int(round((top + H * r) * k))
        crop = mask[max(0, y0):min(mh, y1), max(0, x0):min(mw, x1)]
        if crop.size == 0:
            return
        rgba = np.array([[230, 50, 40, 120], [40, 130, 255, 85], [170, 170, 180, 45]], np.uint8)[crop]
        h, w = rgba.shape[:2]
        self.mask_tex.setup_2d_texture(w, h, Texture.T_unsigned_byte, Texture.F_rgba)
        self.mask_tex.set_ram_image_as(np.ascontiguousarray(rgba[::-1]).tobytes(), 'RGBA')
        self.mask_ready = True

    def results_per_s(self):
        t = self.result_times
        if len(t) < 2 or time.perf_counter() - t[-1] > 5:
            return None
        return (len(t) - 1) / (t[-1] - t[0])

    # ------------------------------------------------------------ HUD
    def _layout(self):
        """Where the camera feed sits in the window (pixels): full and letterboxed in camera view, a corner inset in chase view."""
        wx, wy = self.win.get_x_size(), self.win.get_y_size()
        if (wx, wy) != self.win_size:
            self.win_size = (wx, wy)
            self.chase_lens.set_fov(60)
            self.chase_lens.set_aspect_ratio(wx / max(1, wy))
            if self.fpv:
                s = min(wx / W, wy / H)
                fw, fh = W * s, H * s
                fx, fy = (wx - fw) / 2, (wy - fh) / 2
            else:
                fw = min(480.0, 0.38 * wx)
                fh = fw * H / W
                fx, fy = wx - fw - 12, wy - fh - 12
            self.feed_rect = (fx, fy, fw, fh)
            self.feed.set_pos(fx, 0, -fy)
            self.feed.set_scale(fw, 1, fh)
            self.feed_label.set_pos(fx + 6, 0, -fy + 7)
            self.mask_card.set_pos(fx, 0, -fy)                 # exactly on top of the camera feed
            self.mask_card.set_scale(fw, 1, fh)
            self.feed_label.show() if not self.fpv else self.feed_label.hide()
            self.feed_bg.set_pos(0, 0, 0)
            self.feed_bg.set_scale(wx, 1, wy)
            self.feed_bg.show() if self.fpv else self.feed_bg.hide()
        return self.feed_rect

    def draw_hud(self):
        fx, fy, fw, fh = self._layout()
        sc = fw / W
        tx = lambda x: fx + x * sc
        ty = lambda y: -(fy + y * sc)
        self.overlay.get_children().detach()
        ls = LineSegs()
        ls.set_thickness(2)
        labels = []
        if not self.fpv:
            ls.set_color(1.0, 0.54, 0.12, 1)             # frame around the camera feed
            for (ax, ay, bx, by) in ((0, 0, W, 0), (W, 0, W, H), (W, H, 0, H), (0, H, 0, 0)):
                ls.move_to(tx(ax), 0, ty(ay)); ls.draw_to(tx(bx), 0, ty(by))
        if self.show_gt:
            ls.set_color(0.2, 1.0, 0.2, 0.9)
            for g in self.gts_now:
                x1, y1, x2, y2 = g['box']
                for (ax, ay, bx, by) in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
                    ls.move_to(tx(ax), 0, ty(ay)); ls.draw_to(tx(bx), 0, ty(by))
        r = self.result
        if r is not None and self.perceive and self.backend:
            if self.show_det:
                for d in r['detections']:
                    x1, y1, x2, y2 = d['box']
                    col = CLASS_COL[d['cls']] if d['kept'] else (1, 0, 0)
                    ls.set_color(*col, 1.0)
                    for (ax, ay, bx, by) in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
                        ls.move_to(tx(ax), 0, ty(ay)); ls.draw_to(tx(bx), 0, ty(by))
                    labels.append((tx(x1), -ty(y1), f'{d["name"]} {d["score"]:.2f}' + ('' if d['kept'] else ' (gated)'), col))
            hz = r.get('horizon')
            if hz and self.show_horizon:
                ls.set_color(1, 1, 0, 0.8)
                ls.move_to(tx(0), 0, ty(hz['y_left'])); ls.draw_to(tx(W - 1), 0, ty(hz['y_right']))
        self.overlay.attach_new_node(ls.create())
        for x, y, txt, col in labels[:40]:
            tn = TextNode('lbl')
            tn.set_text(txt)
            tn.set_text_color(*col, 1)
            tn.set_shadow(0.05, 0.05)
            tn.set_shadow_color(0, 0, 0, 1)
            n = self.overlay.attach_new_node(tn)
            n.set_scale(14 if self.fpv else 11)
            n.set_pos(x, 0, -max(fy + 12, y - 4))
        show = self.show_mask and self.mask_ready and self.perceive and self.backend is not None
        self.mask_card.show() if show else self.mask_card.hide()
        if self.ui is None:
            self._hud_text()

    def _hud_text(self):
        r = self.result
        sm = self.board.summary()
        fmt = lambda v, p=2: '-' if v is None else f'{v:.{p}f}'
        lines = [f'{self.scn["title"]}',
                 f'sea state Beaufort {self.env.sea.beaufort} (Hs {self.env.sea.hs:.1f} m)   light {self.env.lighting_name}'
                 f'   rain {"on" if self.env.rain > 0 else "off"}   {"autopilot" if self.robot.autopilot else "manual"}  {self.robot.speed:.1f} m/s',
                 f'objects in view {len(self.gts_now)}   perception: {self.backend.label if self.backend else "off"}'
                 + ('   REC' if self.run_dir is not None else '')]
        if self.backend and self.backend.error:
            lines.append(f'perception error: {self.backend.error}')
        if r is not None:
            tm = r.get('timing_ms', {})
            sea = r.get('sea')
            lines.append(f'latency {fmt(r.get("latency_ms"), 0)} ms  (models {fmt(tm.get("total"), 0)} ms)'
                         + (f'   FPGA {r["fpga"].get("fpga_us", 0):.1f} us' if r.get('fpga') else '')
                         + f'   horizon agreement {r["horizon"]["agreement"]:.2f}'
                         + (f'   sea: {sea["category"]} (B~{sea["beaufort"]:.1f})' if sea else '   sea: no patch'))
        lines.append(f'score over {sm["frames"]} frames:  recall {fmt(sm["recall"])}  precision {fmt(sm["precision"])}'
                     f'   horizon err {fmt(sm["horizon_error_px"], 1)} px   sea-state acc {fmt(sm["sea_state_accuracy"])}')
        per = sm['per_class']
        lines.append('  '.join(f'{n.split("_")[0][:6]} {fmt(v["recall"])}' for n, v in per.items()) + '   (recall per class)')
        lines.append('H: help')
        self.hud.setText('\n'.join(lines))

    # ------------------------------------------------------------ exit
    def save_report(self):
        out = Path(self.run_dir) if self.run_dir is not None else Path(self.a.out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f'score_{self.scn["name"]}.json'
        self.board.save(path, {'scenario': self.scn['name'], 'beaufort_end': self.env.sea.beaufort,
                               'lighting': self.env.lighting_name, 'backend': self.backend.label if self.backend else None,
                               'camera': self.cam_cfg, 'perception_settings': self.pset,
                               'control': self.robot.mode,
                               'safety': {k: v for k, v in self.safety.items() if k not in ('state', 'events')} |
                                         {'events': list(self.safety.get('events', []))}})
        return path

    def quit(self):
        if getattr(self, '_quitting', False):
            return
        self._quitting = True
        if self.run_dir is not None:
            self.pred_log.close()
            self.meta_log.close()
        self.save_report()
        if self.backend:
            self.backend.stop()
        self.disconnect_ros()
        if self.ui is not None:                 # close the 3D window before its parent interface window
            try:
                self.destroy()
            except Exception:
                pass
            self.ui.close()
            sys.exit(0)
        self.user_exit()


if __name__ == '__main__':
    main()
