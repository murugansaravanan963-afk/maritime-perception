"""Control interface of the digital twin: the 3D view in the centre, settings on the left, live telemetry on the right.

Left tabs
  Scenario     scenario, seed, sea state, lighting, rain, robot speed / autopilot, view and overlays
  Connection   perception backend (laptop ONNX / Raspberry Pi + Hailo-8L / off), Pi address, link test,
               frame rate, and the command to start the Pi server (with or without the FPGA)
  Calibration  camera mount (height, pitch, roll) and lens (field of view), camera realism (blur, noise,
               JPEG), perception thresholds, and two automatic calibrations from the ground truth
Right panel    robot telemetry, sea, perception timing (models, network, FPGA), live score against the exact
               ground truth, per-class recall, detection log
Settings are saved to twin/settings.json and loaded at the next start.
"""
import json
import math
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

C = dict(bg='#202A34', panel='#2A3541', panel2='#243039', line='#3A4754', text='#E8EDF2', muted='#9AA8B5',
         orange='#FF8A1F', green='#58E08A', red='#FF5A5A', amber='#FFC857', log='#151C23')
FONT, FONT_B, SMALL, MONO = ('Segoe UI', 10), ('Segoe UI Semibold', 10), ('Segoe UI', 9), ('Consolas', 9)
BEAUFORT_NAME = {1: 'light air', 2: 'light breeze', 3: 'gentle breeze', 4: 'moderate breeze', 5: 'fresh breeze',
                 6: 'strong breeze', 7: 'near gale', 8: 'gale'}
LIGHTS = ['day', 'golden', 'overcast', 'dusk', 'fog']
SETTINGS_KEYS = ('backend', 'pi_host', 'pi_port', 'pi_jpeg', 'rate', 'cam_height', 'cam_pitch', 'cam_roll', 'hfov',
                 'fx_on', 'blur', 'noise', 'jpeg', 'conf', 'iou', 'gate', 'gate_margin', 'mirror_sea', 'speed',
                 'show_gt', 'show_det', 'show_horizon', 'show_mask', 'srv_fpga', 'srv_spi', 'srv_mhz', 'srv_gpio',
                 'srv_models', 'srv_hef', 'srv_code', 'ros_host', 'ros_port', 'control', 'ros_source', 'ros_images', 'post')
DEFAULTS = dict(backend='local', pi_host='', pi_port=5600, pi_jpeg=90, rate=15, cam_height=2.2, cam_pitch=-2.0,
                cam_roll=0.0, hfov=70, fx_on=True, blur=0.7, noise=2.5, jpeg=80, conf=0.25, iou=0.45, gate=True,
                gate_margin=20, mirror_sea=True, speed=2.0, show_gt=True, show_det=True, show_horizon=True,
                show_mask=True, srv_fpga=True, srv_spi='0.0', srv_mhz=20, srv_gpio=25, srv_models='~/scene_models',
                srv_hef='~/maritime6_pi/maritime6_960.hef', srv_code='~/maritime6_pi/mode_b_spi',
                ros_host='localhost', ros_port=9090, control='route', ros_source='detector', ros_images=False, post='fpga')
ROS_CMD = ('wsl -d Ubuntu-24.04 -u root -- bash -lc "source /opt/ros/jazzy/setup.bash && '
           'source ~/ros2_ws/install/setup.bash && ros2 launch maritime_autonomy autonomy.launch.py"')
KEYS_TO_3D = set('wasd12345678trnvgmpch') | {'space', 'escape'}


def _style(root):
    st = ttk.Style(root)
    st.theme_use('clam')
    st.configure('.', background=C['panel'], foreground=C['text'], fieldbackground=C['panel2'], bordercolor=C['line'],
                 lightcolor=C['panel'], darkcolor=C['panel'], troughcolor=C['panel2'], font=FONT,
                 focuscolor=C['panel'], insertcolor=C['text'], selectbackground=C['orange'], selectforeground='#1a1207')
    st.configure('TFrame', background=C['panel'])
    st.configure('Head.TFrame', background=C['panel'])
    st.configure('Stat.TFrame', background=C['panel2'])
    st.configure('TLabel', background=C['panel'], foreground=C['text'])
    st.configure('H1.TLabel', font=('Segoe UI Semibold', 12))
    st.configure('H2.TLabel', font=FONT_B)
    st.configure('Muted.TLabel', foreground=C['muted'], font=SMALL)
    st.configure('Val.TLabel', font=MONO)
    st.configure('Ok.TLabel', foreground=C['green'], font=SMALL)
    st.configure('Warn.TLabel', foreground=C['amber'], font=SMALL)
    st.configure('Err.TLabel', foreground=C['red'], font=SMALL)
    st.configure('StatN.TLabel', background=C['panel2'], font=('Consolas', 15))
    st.configure('StatL.TLabel', background=C['panel2'], foreground=C['muted'], font=('Segoe UI', 8))
    st.configure('TButton', background=C['panel2'], foreground=C['text'], bordercolor=C['line'], padding=(10, 4),
                 lightcolor=C['panel2'], darkcolor=C['panel2'])
    st.map('TButton', background=[('active', C['line'])], bordercolor=[('active', C['muted'])])
    st.configure('Primary.TButton', background=C['orange'], foreground='#1a1207', bordercolor=C['orange'],
                 lightcolor=C['orange'], darkcolor=C['orange'], font=FONT_B)
    st.map('Primary.TButton', background=[('active', '#ffa04a')])
    st.configure('On.TButton', foreground=C['green'], bordercolor=C['green'])
    st.configure('Rec.TButton', foreground=C['red'], bordercolor=C['red'])
    st.configure('TNotebook', background=C['panel'], bordercolor=C['line'], tabmargins=(6, 6, 6, 0))
    st.configure('TNotebook.Tab', background=C['panel2'], foreground=C['muted'], padding=(12, 5), bordercolor=C['line'],
                 lightcolor=C['panel2'])
    st.map('TNotebook.Tab', background=[('selected', C['panel'])], foreground=[('selected', C['text'])],
           lightcolor=[('selected', C['orange'])])
    for w in ('TCheckbutton', 'TRadiobutton'):
        st.configure(w, background=C['panel'], foreground=C['text'], indicatorbackground='#151C23',
                     indicatorforeground=C['bg'], upperbordercolor=C['muted'], lowerbordercolor=C['muted'],
                     indicatorsize=14, indicatormargin=(0, 0, 8, 0))
        st.map(w, background=[('active', C['panel'])], indicatorbackground=[('selected', C['orange'])],
               upperbordercolor=[('selected', C['orange']), ('active', C['text'])],
               lowerbordercolor=[('selected', C['orange']), ('active', C['text'])])
    st.configure('Horizontal.TScale', background=C['orange'], troughcolor=C['panel2'], bordercolor=C['line'],
                 lightcolor=C['orange'], darkcolor=C['orange'], sliderthickness=14)
    st.configure('TEntry', fieldbackground=C['panel2'], foreground=C['text'], bordercolor=C['line'], padding=3)
    st.configure('TCombobox', fieldbackground=C['panel2'], background=C['panel2'], foreground=C['text'],
                 arrowcolor=C['text'], bordercolor=C['line'], padding=3)
    st.map('TCombobox', fieldbackground=[('readonly', C['panel2'])], foreground=[('readonly', C['text'])],
           selectbackground=[('readonly', C['panel2'])], selectforeground=[('readonly', C['text'])])
    st.configure('Vertical.TScrollbar', background=C['panel2'], troughcolor=C['panel'], arrowcolor=C['muted'],
                 bordercolor=C['panel'], lightcolor=C['panel2'], darkcolor=C['panel2'])
    root.option_add('*TCombobox*Listbox.background', C['panel2'])
    root.option_add('*TCombobox*Listbox.foreground', C['text'])
    root.option_add('*TCombobox*Listbox.selectBackground', C['orange'])
    root.option_add('*TCombobox*Listbox.font', FONT)


class Scroll(ttk.Frame):
    """A vertically scrolling panel (mouse wheel works while the pointer is over it)."""

    def __init__(self, parent, width):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, bg=C['panel'], highlightthickness=0, width=width)
        bar = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas, padding=(14, 10, 10, 14))
        self.inner.bind('<Configure>', lambda e: self.canvas.configure(scrollregion=self.canvas.bbox('all')))
        self.win = self.canvas.create_window((0, 0), window=self.inner, anchor='nw')
        self.canvas.bind('<Configure>', lambda e: self.canvas.itemconfigure(self.win, width=e.width))
        self.canvas.configure(yscrollcommand=bar.set)
        self.canvas.pack(side='left', fill='both', expand=True)
        bar.pack(side='right', fill='y')
        self.bind_all('<MouseWheel>', self._wheel, add='+')

    def _wheel(self, e):
        w = e.widget
        while w is not None:
            if w is self:
                if self.canvas.winfo_height() < self.inner.winfo_height():
                    self.canvas.yview_scroll(int(-e.delta / 120), 'units')
                return
            w = getattr(w, 'master', None)


class ControlPanel:
    def __init__(self, args):
        self.a = args
        self.app = None
        self.settings_path = Path(args.settings)
        self.cfg = dict(DEFAULTS)
        self._load_file(quiet=True)
        if args.backend:
            self.cfg['backend'] = args.backend
        if args.pi_host:
            self.cfg['pi_host'], self.cfg['pi_port'] = args.pi_host, args.pi_port
        if args.no_camera_fx:
            self.cfg['fx_on'] = False
        if args.post:
            self.cfg['post'] = args.post
        self.rec = None
        self.v = {}                    # tk variables by setting key
        self.cb = {}                   # apply-callback by setting key
        self.out = {}                  # read-only value labels
        self.root = tk.Tk()
        self.root.title('Maritime Perception Digital Twin')
        self.root.configure(bg=C['bg'])
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        w, h = min(1720, sw - 40), min(960, sh - 80)
        self.root.geometry(f'{w}x{h}+{(sw - w) // 2}+{max(0, (sh - h) // 2 - 20)}')
        self.root.minsize(1100, 640)
        _style(self.root)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(1, weight=1)
        self._header()
        left = ttk.Frame(self.root, width=330)
        left.grid(row=1, column=0, sticky='ns')
        left.grid_propagate(False)
        self._left(left)
        self.view = tk.Frame(self.root, bg='#141a20', highlightthickness=0)
        self.view.grid(row=1, column=1, sticky='nsew')
        right = Scroll(self.root, 330)
        right.grid(row=1, column=2, sticky='ns')
        self._right(right.inner)
        # the embedded 3D window can hold the Windows keyboard focus: a click on a text field takes it back
        for cls in ('TEntry', 'TSpinbox', 'TCombobox', 'Text'):
            self.root.bind_class(cls, '<Button-1>', lambda e: e.widget.after(1, e.widget.focus_force), add='+')
        self.root.protocol('WM_DELETE_WINDOW', self._close_clicked)
        self.root.bind_all('<KeyPress>', self._key, add='+')
        self.root.bind_all('<KeyRelease>', self._key_up, add='+')
        self.view.bind('<Configure>', self._resize)
        self.root.update()

    # ------------------------------------------------------------------ helpers
    def view_handle(self):
        return self.view.winfo_id()

    def view_size(self):
        return max(320, self.view.winfo_width()), max(240, self.view.winfo_height())

    def section(self, parent, title, hint=None):
        f = ttk.Frame(parent)
        f.pack(fill='x', pady=(0, 14))
        ttk.Separator(f).pack(fill='x', pady=(0, 8))
        ttk.Label(f, text=title, style='H2.TLabel').pack(anchor='w', pady=(0, 4))
        if hint:
            ttk.Label(f, text=hint, style='Muted.TLabel', wraplength=290, justify='left').pack(anchor='w', pady=(0, 4))
        return f

    def slider(self, parent, key, label, lo, hi, step, fmt, apply):
        f = ttk.Frame(parent)
        f.pack(fill='x', pady=2)
        top = ttk.Frame(f)
        top.pack(fill='x')
        ttk.Label(top, text=label).pack(side='left')
        val = ttk.Label(top, style='Val.TLabel')
        val.pack(side='right')
        var = tk.DoubleVar(value=self.cfg[key])
        show = lambda x: val.configure(text=fmt(x))
        self.show_fn = getattr(self, 'show_fn', {})
        self.show_fn[key] = show

        def moved(_=None):
            x = round(round(var.get() / step) * step, 6)
            if isinstance(DEFAULTS[key], int) and float(step).is_integer():
                x = int(x)
            self.cfg[key] = x
            show(x)
            if self.app is not None:
                apply(x)
        ttk.Scale(f, from_=lo, to=hi, variable=var, command=moved).pack(fill='x')
        show(self.cfg[key])
        self.v[key] = var
        self.cb[key] = moved
        return var

    def check(self, parent, key, label, apply):
        var = tk.BooleanVar(value=self.cfg[key])

        def changed():
            self.cfg[key] = bool(var.get())
            if self.app is not None:
                apply(self.cfg[key])
        ttk.Checkbutton(parent, text=label, variable=var, command=changed).pack(anchor='w', pady=1)
        self.v[key] = var
        self.cb[key] = changed
        return var

    def entry(self, parent, key, label, width=None):
        f = ttk.Frame(parent)
        f.pack(fill='x', pady=2)
        ttk.Label(f, text=label, width=12).pack(side='left')
        var = tk.StringVar(value=str(self.cfg[key]))

        def changed(*_):
            self.cfg[key] = var.get().strip()
            self._server_cmd()
        var.trace_add('write', changed)
        ttk.Entry(f, textvariable=var, width=width or 24).pack(side='left', fill='x', expand=True)
        self.v[key] = var
        return var

    def kv(self, parent, rows):
        g = ttk.Frame(parent)
        g.pack(fill='x')
        g.columnconfigure(1, weight=1)
        for i, (key, label) in enumerate(rows):
            ttk.Label(g, text=label, style='Muted.TLabel').grid(row=i, column=0, sticky='w', pady=1)
            self.out[key] = ttk.Label(g, text='-', style='Val.TLabel')
            self.out[key].grid(row=i, column=1, sticky='e', pady=1)

    def stat(self, parent, col, key, label):
        f = ttk.Frame(parent, style='Stat.TFrame', padding=(8, 5))
        f.grid(row=0, column=col, sticky='ew', padx=(0 if col == 0 else 6, 0))
        self.out[key] = ttk.Label(f, text='-', style='StatN.TLabel')
        self.out[key].pack(anchor='w')
        ttk.Label(f, text=label, style='StatL.TLabel').pack(anchor='w')

    def set_out(self, key, text, style=None):
        w = self.out[key]
        if w.cget('text') != text:
            w.configure(text=text)
        if style and str(w.cget('style')) != style:
            w.configure(style=style)

    # ------------------------------------------------------------------ layout
    def _header(self):
        h = ttk.Frame(self.root, style='Head.TFrame', padding=(14, 8))
        h.grid(row=0, column=0, columnspan=3, sticky='ew')
        ttk.Label(h, text='Maritime Perception Digital Twin', style='H1.TLabel').pack(side='left')
        ttk.Label(h, text='   aqua robot  ·  Raspberry Pi 5 + Hailo-8L  ·  DE10-Lite FPGA', style='Muted.TLabel').pack(side='left')
        for text, cmd in (('Reset', self._reset), ('Report', self._report), ('Snapshot', self._snapshot)):
            ttk.Button(h, text=text, command=cmd).pack(side='right', padx=(6, 0))
        self.b_vid = ttk.Button(h, text='Record video', command=self._toggle_video)
        self.b_vid.pack(side='right', padx=(6, 0))
        self.b_rec = ttk.Button(h, text='Record', command=self._record)
        self.b_rec.pack(side='right', padx=(6, 0))
        self.b_view = ttk.Button(h, text='Robot camera view', command=self._toggle_view)
        self.b_view.pack(side='right', padx=(6, 0))
        self.b_perc = ttk.Button(h, text='Pause perception', style='Primary.TButton', command=self._toggle_perception)
        self.b_perc.pack(side='right', padx=(6, 0))
        self.out['status'] = ttk.Label(h, text='', style='Warn.TLabel')
        self.out['status'].pack(side='right', padx=(0, 12))

    def _left(self, parent):
        nb = ttk.Notebook(parent)
        nb.pack(fill='both', expand=True, padx=(8, 0), pady=(8, 0))
        tabs = {}
        for name in ('Scenario', 'Connection', 'Calibration', 'Autonomy'):
            s = Scroll(nb, 300)
            nb.add(s, text=name)
            tabs[name] = s.inner
        self._tab_scenario(tabs['Scenario'])
        self._tab_connection(tabs['Connection'])
        self._tab_calibration(tabs['Calibration'])
        self._tab_autonomy(tabs['Autonomy'])
        bar = ttk.Frame(parent, padding=(10, 8))
        bar.pack(fill='x')
        ttk.Button(bar, text='Save settings', command=self._save_file).pack(side='left')
        ttk.Button(bar, text='Load', command=lambda: (self._load_file(), self._apply_all())).pack(side='left', padx=6)
        ttk.Button(bar, text='Defaults', command=self._defaults).pack(side='left')

    def _tab_scenario(self, p):
        from twin.scenarios import SCENARIOS
        f = self.section(p, 'Scenario')
        self.scn_var = tk.StringVar(value=self.a.scenario)
        cb = ttk.Combobox(f, textvariable=self.scn_var, values=list(SCENARIOS), state='readonly')
        cb.pack(fill='x')
        cb.bind('<<ComboboxSelected>>', lambda e: self._scn_title())
        self.scn_title = ttk.Label(f, style='Muted.TLabel', wraplength=290, justify='left')
        self.scn_title.pack(anchor='w', pady=(4, 4))
        row = ttk.Frame(f)
        row.pack(fill='x')
        ttk.Label(row, text='Seed').pack(side='left')
        self.seed_var = tk.IntVar(value=self.a.seed)
        ttk.Spinbox(row, from_=0, to=999, textvariable=self.seed_var, width=5).pack(side='left', padx=6)
        ttk.Button(row, text='Load scenario', style='Primary.TButton', command=self._load_scenario).pack(side='right')
        self._scn_title()

        f = self.section(p, 'Environment')
        self.cfg['beaufort'] = 4
        DEFAULTS.setdefault('beaufort', 4)
        self.slider(f, 'beaufort', 'Sea state (Beaufort)', 1, 8, 1, lambda x: f'B{int(x)}', lambda x: self.app.set_beaufort(x))
        self.out['sea_desc'] = ttk.Label(f, style='Muted.TLabel')
        self.out['sea_desc'].pack(anchor='w')
        row = ttk.Frame(f)
        row.pack(fill='x', pady=(6, 2))
        ttk.Label(row, text='Lighting').pack(side='left')
        self.light_var = tk.StringVar(value='day')
        lc = ttk.Combobox(row, textvariable=self.light_var, values=LIGHTS, state='readonly', width=12)
        lc.pack(side='right')
        lc.bind('<<ComboboxSelected>>', lambda e: self.app and self.app.env.set_lighting(self.light_var.get()))
        self.cfg['rain'] = 0.0
        DEFAULTS.setdefault('rain', 0.0)
        self.slider(f, 'rain', 'Rain', 0, 1, 0.05, lambda x: 'off' if x <= 0 else f'{x:.2f}', lambda x: self.app.env.set_rain(x))

        f = self.section(p, 'Robot', 'Autopilot follows the scenario route. W/S/A/D in the 3D view drive by hand.')
        self.auto_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text='Autopilot', variable=self.auto_var,
                        command=lambda: setattr(self.app.robot, 'autopilot', self.auto_var.get())).pack(anchor='w')
        self.slider(f, 'speed', 'Cruise speed', 0.5, 6, 0.1, lambda x: f'{x:.1f} m/s',
                    lambda x: setattr(self.app.robot, 'target_speed', x))

        f = self.section(p, 'View and overlays', 'Chase view: drag in the 3D view to orbit, mouse wheel to zoom.')
        self.view_var = tk.StringVar(value='camera' if self.a.view == 'camera' else 'chase')
        for val, txt in (('chase', 'Chase view (robot + camera feed)'), ('camera', 'Robot camera, full view')):
            ttk.Radiobutton(f, text=txt, value=val, variable=self.view_var, command=self._view_from_radio).pack(anchor='w')
        for key, txt, attr in (('show_gt', 'Ground-truth boxes (green)', 'show_gt'), ('show_det', 'Detections', 'show_det'),
                               ('show_horizon', 'Predicted horizon line', 'show_horizon'), ('show_mask', 'Segmentation mask (water / sky / obstacle)', 'show_mask')):
            self.check(f, key, txt, lambda x, attr=attr: setattr(self.app, attr, x))

    def _tab_connection(self, p):
        f = self.section(p, 'Perception backend', 'Where the four networks run on the robot-camera frames.')
        self.backend_var = tk.StringVar(value=self.cfg['backend'])
        for val, txt in (('local', 'Laptop (ONNX Runtime)'), ('pi', 'Raspberry Pi 5 + Hailo-8L'), ('none', 'Off (simulator only)')):
            ttk.Radiobutton(f, text=txt, value=val, variable=self.backend_var,
                            command=lambda: self.cfg.__setitem__('backend', self.backend_var.get())).pack(anchor='w')
        self.entry(f, 'pi_host', 'Pi address')
        self.entry(f, 'pi_port', 'Port', 8)
        self.slider(f, 'pi_jpeg', 'Frame JPEG quality (to Pi)', 50, 100, 1, lambda x: f'{int(x)}', lambda x: None)
        self.slider(f, 'rate', 'Max frames to perception', 1, 30, 1, lambda x: f'{int(x)} /s',
                    lambda x: setattr(self.app.a, 'rate', float(x)))
        row = ttk.Frame(f)
        row.pack(fill='x', pady=(6, 2))
        ttk.Button(row, text='Connect', style='Primary.TButton', command=self._connect).pack(side='left')
        ttk.Button(row, text='Test link', command=self._test_link).pack(side='left', padx=6)
        ttk.Button(row, text='Disconnect', command=lambda: self._connect('none')).pack(side='left')
        self.out['link'] = ttk.Label(f, text='not connected', style='Warn.TLabel', wraplength=290, justify='left')
        self.out['link'].pack(anchor='w', pady=(4, 0))

        f = self.section(p, 'Detector post-processing on the Pi', 'Same Hailo-8L output either way. "Both" runs the '
                                                                       'Pi CPU and the FPGA on every frame and compares the boxes.')
        self.post_var = tk.StringVar(value=self.cfg['post'])
        for val, txt in (('cpu', 'Raspberry Pi CPU only'), ('fpga', 'DE10-Lite FPGA over SPI'), ('both', 'Both (A/B on the same frame)')):
            ttk.Radiobutton(f, text=txt, value=val, variable=self.post_var, command=self._post_changed).pack(anchor='w')

        f = self.section(p, 'Link status', 'Averages over the last 200 results; reset with the scenario.')
        self.kv(f, [('l_backend', 'Backend'), ('l_rate', 'Results per second'), ('l_lat', 'End-to-end latency (mean)'),
                    ('l_net', 'Network + JPEG'), ('l_srv', 'Pi server time (mean)'), ('l_fpga', 'Post-processing used'),
                    ('l_post_cpu', 'Pi CPU decode + NMS (mean)'), ('l_post_fpga', 'FPGA path: pack + SPI (mean)'),
                    ('l_fpga_us', 'FPGA compute (mean)'), ('l_agree', 'CPU = FPGA boxes'), ('l_err', 'Last error')])

        f = self.section(p, 'Pi server command', 'Run this on the Raspberry Pi first, then Connect. '
                                                'With the FPGA, the DE10-Lite does decode + NMS (its thresholds are fixed in the RTL).')
        self.check(f, 'srv_fpga', 'FPGA post-processing over SPI', lambda x: self._server_cmd())
        self.entry(f, 'srv_spi', 'SPI device', 8)
        self.entry(f, 'srv_mhz', 'SPI MHz', 8)
        self.entry(f, 'srv_gpio', 'READY GPIO', 8)
        self.entry(f, 'srv_models', 'Scene HEFs')
        self.entry(f, 'srv_hef', 'Detector HEF')
        self.entry(f, 'srv_code', 'FPGA code')
        self.cmd_text = tk.Text(f, height=5, wrap='word', bg=C['log'], fg=C['text'], insertbackground=C['text'],
                                relief='flat', font=MONO, highlightthickness=1, highlightbackground=C['line'])
        self.cmd_text.pack(fill='x', pady=(6, 4))
        ttk.Button(f, text='Copy command', command=self._copy_cmd).pack(anchor='w')
        self._server_cmd()

    def _tab_calibration(self, p):
        f = self.section(p, 'Camera mount (extrinsics)', 'Match these to the real robot camera.')
        self.slider(f, 'cam_height', 'Height above waterline', 0.8, 4.0, 0.05, lambda x: f'{x:.2f} m',
                    lambda x: self.app.set_camera(height=x))
        self.slider(f, 'cam_pitch', 'Pitch (tilt, + up)', -15, 10, 0.5, lambda x: f'{x:+.1f}°',
                    lambda x: self.app.set_camera(pitch=x))
        self.slider(f, 'cam_roll', 'Roll', -10, 10, 0.5, lambda x: f'{x:+.1f}°', lambda x: self.app.set_camera(roll=x))

        f = self.section(p, 'Lens (intrinsics)')
        self.slider(f, 'hfov', 'Horizontal field of view', 40, 110, 1, lambda x: f'{int(x)}°',
                    lambda x: self.app.set_camera(hfov=x))
        self.kv(f, [('c_res', 'Resolution'), ('c_vfov', 'Vertical field of view'), ('c_f', 'Focal length'),
                    ('c_pp', 'Principal point')])

        f = self.section(p, 'Camera realism', 'Applied to the frames sent to perception and recorded.')
        self.check(f, 'fx_on', 'Camera effects on', lambda x: self.app.fx.__setitem__('on', x))
        self.slider(f, 'blur', 'Lens blur (sigma)', 0, 2.5, 0.05, lambda x: f'{x:.2f} px', lambda x: self.app.fx.__setitem__('blur', x))
        self.slider(f, 'noise', 'Sensor noise (sigma)', 0, 12, 0.5, lambda x: f'{x:.1f}', lambda x: self.app.fx.__setitem__('noise', x))
        self.slider(f, 'jpeg', 'JPEG quality', 30, 100, 1, lambda x: f'{int(x)}', lambda x: self.app.fx.__setitem__('jpeg', x))

        f = self.section(p, 'Perception thresholds', 'Confidence and NMS IoU apply to CPU post-processing '
                                                    '(laptop, or Pi without the FPGA).')
        ps = lambda k: (lambda x: self.app.set_perception_settings(**{k: x}))
        self.slider(f, 'conf', 'Detection confidence', 0.05, 0.9, 0.01, lambda x: f'{x:.2f}', ps('conf'))
        self.slider(f, 'iou', 'NMS IoU', 0.2, 0.8, 0.01, lambda x: f'{x:.2f}', ps('iou'))
        self.check(f, 'gate', 'Horizon gate (drop boxes above the horizon)', ps('gate'))
        self.slider(f, 'gate_margin', 'Gate margin', 0, 80, 1, lambda x: f'{int(x)} px', ps('gate_margin'))
        self.check(f, 'mirror_sea', 'Sea state: average with mirrored patch', ps('mirror_sea'))

        f = self.section(p, 'Automatic calibration', 'Uses the simulator\'s exact horizon on the last frames '
                                                    '(perception must be running).')
        row = ttk.Frame(f)
        row.pack(fill='x')
        ttk.Button(row, text='Measure horizon bias', command=self._horizon_bias).pack(side='left')
        ttk.Button(row, text='Calibrate gate margin', command=self._calib_gate).pack(side='left', padx=6)
        self.out['calib'] = ttk.Label(f, text='', style='Muted.TLabel', wraplength=290, justify='left')
        self.out['calib'].pack(anchor='w', pady=(6, 0))

    def _tab_autonomy(self, p):
        f = self.section(p, 'ROS 2 link (rosbridge)', 'Start the ROS 2 side first (command at the bottom), then Connect.')
        self.entry(f, 'ros_host', 'Host')
        self.entry(f, 'ros_port', 'Port', 8)
        row = ttk.Frame(f)
        row.pack(fill='x', pady=(6, 2))
        ttk.Button(row, text='Connect', style='Primary.TButton', command=self._ros_connect).pack(side='left')
        ttk.Button(row, text='Disconnect', command=self._ros_disconnect).pack(side='left', padx=6)
        self.out['ros_link'] = ttk.Label(f, text='not connected', style='Warn.TLabel', wraplength=290, justify='left')
        self.out['ros_link'].pack(anchor='w', pady=(4, 0))
        self.check(f, 'ros_images', 'Also publish camera images (2 Hz, for rqt / RViz)',
                   lambda x: self.app.ros and setattr(self.app.ros, 'publish_images', x))

        f = self.section(p, 'Who steers the robot', 'ROS: the boat follows /cmd_vel from avoidance_planner and stops '
                                                   'if commands stop for 1 s. W/S/A/D still override (safety pilot).')
        self.control_var = tk.StringVar(value=self.cfg['control'])
        for val, txt in (('route', 'Scripted route (built-in autopilot, no avoidance)'), ('ros', 'ROS 2 planner (/cmd_vel)')):
            ttk.Radiobutton(f, text=txt, value=val, variable=self.control_var, command=self._control_changed).pack(anchor='w')

        f = self.section(p, 'Detections sent to ROS', 'Ideal sensor = exact boxes with pixel noise and 10 % misses; '
                                                     'use it to test the planner on its own, then switch to the networks.')
        self.source_var = tk.StringVar(value=self.cfg['ros_source'])
        for val, txt in (('detector', 'Perception networks (needs a backend)'), ('ideal', 'Ideal sensor (planner test)')):
            ttk.Radiobutton(f, text=txt, value=val, variable=self.source_var, command=self._source_changed).pack(anchor='w')

        f = self.section(p, 'Planner (/planner/status)')
        self.kv(f, [('a_mode', 'Mode'), ('a_wp', 'Waypoint'), ('a_head', 'Course: route -> commanded'),
                    ('a_speed', 'Commanded speed'), ('a_crit', 'Critical obstacle'), ('a_cpa', 'CPA / time to CPA'),
                    ('a_sit', 'COLREGs situation'), ('a_tracks', 'Tracks (confirmed / all)'), ('a_cmd', '/cmd_vel received')])

        f = self.section(p, 'Safety (exact, from the twin)', 'Clearance = hull to object edge. The planner never sees these numbers.')
        self.kv(f, [('s2_closest', 'Closest object'), ('s2_clear', 'Clearance now'), ('s2_min', 'Minimum clearance'),
                    ('s2_near', 'Near misses (< 5 m)'), ('s2_coll', 'Collisions'), ('s2_dist', 'Distance sailed')])

        f = self.section(p, 'Start the ROS 2 side (Windows PowerShell)', 'Or double-click twin\\start_ros.bat.')
        t = tk.Text(f, height=5, wrap='word', bg=C['log'], fg=C['text'], relief='flat', font=MONO,
                    highlightthickness=1, highlightbackground=C['line'])
        t.insert('1.0', ROS_CMD)
        t.configure(state='disabled')
        t.pack(fill='x', pady=(2, 4))
        ttk.Button(f, text='Copy command', command=self._copy_ros_cmd).pack(anchor='w')

    def _copy_ros_cmd(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(ROS_CMD)
        self.set_out('status', 'ROS command copied', 'Ok.TLabel')

    def _ros_connect(self):
        try:
            port = int(self.cfg['ros_port'])
        except (TypeError, ValueError):
            port = 9090
        self.app.connect_ros(self.cfg['ros_host'] or 'localhost', port, self.cfg['ros_source'])
        self.app.ros.publish_images = bool(self.cfg['ros_images'])
        self.set_out('ros_link', f'connecting to ws://{self.cfg["ros_host"]}:{port} ...', 'Warn.TLabel')

    def _ros_disconnect(self):
        self.app.disconnect_ros()
        if self.control_var.get() == 'ros':
            self.control_var.set('route')
            self._control_changed()
        self.set_out('ros_link', 'not connected', 'Warn.TLabel')

    def _control_changed(self):
        self.cfg['control'] = self.control_var.get()
        self.app.set_control(self.cfg['control'])

    def _source_changed(self):
        self.cfg['ros_source'] = self.source_var.get()
        if self.app.ros is not None:
            self.app.ros.source = self.cfg['ros_source']

    def _refresh_autonomy(self):
        a = self.app
        fmt = lambda v, p=1: '-' if v is None else f'{v:.{p}f}'
        ros = a.ros
        if ros is None:
            self.set_out('ros_link', 'not connected', 'Warn.TLabel')
        elif ros.alive():
            self.set_out('ros_link', f'connected to ws://{ros.host}:{ros.port} (publishing /clock /tf /odom /perception/detections)',
                         'Ok.TLabel')
        elif ros.error:
            self.set_out('ros_link', f'failed: {ros.error}', 'Err.TLabel')
        if self.control_var.get() != a.robot.mode:
            self.control_var.set(a.robot.mode)
        st = ros.status if ros is not None and time.time() - ros.status_wall < 2.0 else None
        deg = lambda r: (90 - math.degrees(r)) % 360         # ENU rad -> compass deg
        if st:
            self.set_out('a_mode', st['mode'], 'Ok.TLabel' if st['mode'] == 'TRANSIT' else 'Warn.TLabel')
            self.set_out('a_wp', str(st['waypoint_index']))
            self.set_out('a_head', f'{deg(st["desired_heading"]):.0f} -> {deg(st["commanded_heading"]):.0f} deg')
            self.set_out('a_speed', f'{st["commanded_speed"]:.1f} m/s')
            self.set_out('a_crit', f'#{st["critical_track_id"]} {st["critical_class"]}' if st['critical_track_id'] >= 0 else 'none')
            self.set_out('a_cpa', f'{st["cpa_distance"]:.0f} m / {st["cpa_time"]:.0f} s' if st['cpa_distance'] >= 0 else '-')
            self.set_out('a_sit', st['colreg_situation'])
        else:
            for k in ('a_mode', 'a_wp', 'a_head', 'a_speed', 'a_crit', 'a_cpa', 'a_sit'):
                self.set_out(k, '-', 'Val.TLabel')
        tr = ros.tracks if ros is not None and time.time() - ros.tracks_wall < 2.0 else None
        if tr is not None:
            obs = tr['obstacles']
            self.set_out('a_tracks', f'{sum(o["confirmed"] for o in obs)} / {len(obs)}')
        else:
            self.set_out('a_tracks', '-')
        if a.robot.mode == 'ros':
            self.set_out('a_cmd', 'STALE: robot stopped' if a.robot.cmd_stale else f'yes ({ros.cmd_count if ros else 0})',
                         'Err.TLabel' if a.robot.cmd_stale else 'Ok.TLabel')
        else:
            self.set_out('a_cmd', f'{ros.cmd_count if ros else 0} (not used: scripted route)', 'Val.TLabel')
        sf = a.safety
        name, c = sf.get('closest', ('-', float('inf')))
        self.set_out('s2_closest', name.replace('_', ' '))
        self.set_out('s2_clear', (fmt(c) if math.isfinite(c) else '-') + ' m',
                     'Err.TLabel' if c < 0 else ('Warn.TLabel' if c < 10 else 'Val.TLabel'))
        m = sf.get('min_clearance', float('inf'))
        self.set_out('s2_min', f'{m:.1f} m ({sf.get("min_clearance_obj", "-").replace("_", " ")})' if math.isfinite(m) else '-')
        self.set_out('s2_near', str(sf.get('near_misses', 0)), 'Warn.TLabel' if sf.get('near_misses') else 'Val.TLabel')
        self.set_out('s2_coll', str(sf.get('collisions', 0)), 'Err.TLabel' if sf.get('collisions') else 'Ok.TLabel')
        self.set_out('s2_dist', f'{sf.get("distance_m", 0.0):.0f} m')

    def _right(self, p):
        f = self.section(p, 'Robot telemetry')
        self.kv(f, [('t_pos', 'Position x, y'), ('t_head', 'Heading'), ('t_speed', 'Speed'), ('t_heave', 'Heave'),
                    ('t_att', 'Pitch / roll'), ('t_cam', 'Camera above water'), ('t_mode', 'Steering'), ('t_time', 'Sim time')])
        f = self.section(p, 'Sea and weather')
        self.kv(f, [('s_bf', 'Sea state'), ('s_hs', 'Significant wave height'), ('s_wind', 'Wind'), ('s_light', 'Lighting'),
                    ('s_rain', 'Rain'), ('s_obj', 'Objects in camera view')])
        f = self.section(p, 'Perception')
        g = ttk.Frame(f)
        g.pack(fill='x', pady=(0, 8))
        for i in range(3):
            g.columnconfigure(i, weight=1)
        self.stat(g, 0, 'p_fps', 'results / s')
        self.stat(g, 1, 'p_lat', 'latency ms')
        self.stat(g, 2, 'p_frames', 'scored frames')
        self.kv(f, [('p_models', 'Models (W / H / S / D)'), ('p_post', 'Post-processing'), ('p_det', 'Detections kept / gated'),
                    ('p_hz', 'Horizon agreement'), ('p_sea', 'Sea state predicted')])
        f = self.section(p, 'Score against ground truth', 'Same class and IoU ≥ 0.5; reset when the scenario or backend changes.')
        self.kv(f, [('sc_rec', 'Recall'), ('sc_prec', 'Precision'), ('sc_hz', 'Horizon error'), ('sc_sea', 'Sea-state accuracy'),
                    ('sc_gate', 'True objects removed by gate')])
        ttk.Label(f, text='Recall per class', style='Muted.TLabel').pack(anchor='w', pady=(8, 2))
        from twin.maritime_post import NAMES
        self.kv(f, [(f'cls_{n}', n.replace('_', ' ')) for n in NAMES])
        f = self.section(p, 'Detection log')
        self.log = tk.Text(f, height=14, width=40, bg=C['log'], fg=C['muted'], relief='flat', font=('Consolas', 8),
                           highlightthickness=1, highlightbackground=C['line'], state='disabled')
        self.log.pack(fill='x')
        self.log_n = 0

    # ------------------------------------------------------------------ attach & loop
    def attach(self, app):
        self.app = app
        self._apply_all()
        self.app.pset['post'] = self.cfg['post']
        self._connect(self.cfg['backend'], quiet=True)
        if self.app.a.ros:                                   # --ros on the command line
            self.cfg['ros_source'] = self.app.a.ros_detections
            self.source_var.set(self.cfg['ros_source'])
        self.app.set_control(self.app.a.control if self.app.a.control == 'ros' else
                             (self.cfg['control'] if self.app.ros is not None else 'route'))
        self._sync_from_app()
        self.last_ui = 0.0
        self.root.after(1, self._tick)
        if self.a.video:
            self.root.after(3000, self._toggle_video)      # start once the scene and the link are up


    def run(self):
        self.root.mainloop()

    def _tick(self):
        try:
            self.app.task_mgr.step()
            if self.rec is not None:
                try:
                    self.rec.capture()
                except Exception as e:                  # a recording problem must never stop the simulator
                    print(f'[video] capture error, recording stopped: {type(e).__name__}: {e}', flush=True)
                    self._toggle_video()
        except SystemExit:
            raise
        now = time.perf_counter()
        if now - self.last_ui > 0.2:
            self.last_ui = now
            self._refresh()
        if self.root.winfo_exists():
            self.root.after(1, self._tick)

    def _resize(self, e):
        if self.app is not None and self.app.win is not None:
            from panda3d.core import WindowProperties
            props = WindowProperties()
            props.set_origin(0, 0)
            props.set_size(max(1, e.width), max(1, e.height))
            self.app.win.request_properties(props)

    def _key(self, e):
        self._forward(e, '')

    def _key_up(self, e):
        self._forward(e, '-up')

    def _forward(self, e, suffix):
        """Keys pressed while the interface (not the 3D view) has focus still drive the twin, except while typing."""
        try:
            typing = e.widget.winfo_class() in ('TEntry', 'Entry', 'TCombobox', 'Text', 'TSpinbox', 'Spinbox')
        except (AttributeError, tk.TclError):
            typing = True
        if self.app is None or typing:
            return
        k = e.keysym.lower()
        if k in KEYS_TO_3D and (suffix == '' or k in 'wasd'):
            self.app.messenger.send(k + suffix)

    def close(self):
        if self.rec is not None:
            self._toggle_video()
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def _close_clicked(self):
        self.app.quit() if self.app else self.close()

    # ------------------------------------------------------------------ actions
    def _apply_all(self):
        for key, var in self.v.items():
            if key in self.cfg and not isinstance(var, tk.StringVar):
                var.set(self.cfg[key])
            elif key in self.cfg:
                var.set(str(self.cfg[key]))
        for key, fn in self.cb.items():
            if key not in ('beaufort', 'rain'):          # those belong to the scenario, not to the saved settings
                fn()
        self.backend_var.set(self.cfg['backend'])
        self._server_cmd()

    def _sync_from_app(self):
        a = self.app
        self.v['beaufort'].set(a.env.sea.beaufort)
        self.cfg['beaufort'] = a.env.sea.beaufort
        self.v['rain'].set(a.env.rain)
        self.cfg['rain'] = a.env.rain
        self.light_var.set(a.env.lighting_name)
        self.auto_var.set(a.robot.autopilot)
        a.robot.target_speed = self.cfg['speed']

    def _scn_title(self):
        from twin.scenarios import SCENARIOS
        s = SCENARIOS[self.scn_var.get()]
        self.scn_title.configure(text=f'{s["title"]}  (B{s["beaufort"]}, {s["lighting"]})')

    def _load_scenario(self):
        try:
            seed = int(self.seed_var.get())
        except (tk.TclError, ValueError):
            seed = 0
        self.app.load_scenario(self.scn_var.get(), seed)
        self._sync_from_app()

    def _view_from_radio(self):
        want_fpv = self.view_var.get() == 'camera'
        if self.app.fpv != want_fpv:
            self.app.toggle_view()

    def _toggle_view(self):
        self.app.toggle_view()

    def _toggle_perception(self):
        self.app.perceive = not self.app.perceive

    def _record(self):
        self.app.toggle_record()

    def _toggle_video(self):
        """Start / stop recording the whole simulator window (panels + 3D view) to runs/videos/*.mp4."""
        if self.rec is None:
            from twin.video import VideoRecorder
            d = Path(self.a.out) / 'videos'
            d.mkdir(parents=True, exist_ok=True)
            post = self.cfg['post'] if self.app.backend_kind == 'pi' else self.app.backend_kind
            path = d / f'{time.strftime("%Y%m%d_%H%M%S")}_{self.app.scn["name"]}_{post}.mp4'
            self.rec = VideoRecorder(self.root, self.view, self.app, path, self.a.video_fps)
            print(f'[video] recording to {path}', flush=True)
            self.b_vid.configure(text='Stop video', style='Rec.TButton')
        else:
            path, n, dropped, secs = self.rec.stop()
            self.rec = None
            print(f'[video] saved {path}: {n} frames in {secs:.0f} s ({dropped} dropped)', flush=True)
            self.b_vid.configure(text='Record video', style='TButton')
            self.set_out('status', f'video saved: {Path(path).name}', 'Ok.TLabel')

    def _snapshot(self):
        d = self.app.snapshot()
        self.set_out('status', f'snapshot saved to {d}', 'Ok.TLabel')

    def _reset(self):
        self.app.load_scenario(self.app.scn['name'])
        self._sync_from_app()

    def _report(self):
        path = self.app.save_report()
        sm = self.app.board.summary()
        f = lambda v, p=2: '-' if v is None else f'{v:.{p}f}'
        lines = [f'Scenario: {self.app.scn["title"]}', f'Backend: {self.app.backend.label if self.app.backend else "off"}',
                 f'Scored frames: {sm["frames"]}', '',
                 f'Recall {f(sm["recall"])}    Precision {f(sm["precision"])}',
                 f'Horizon error {f(sm["horizon_error_px"], 1)} px    Sea-state accuracy {f(sm["sea_state_accuracy"])}',
                 f'Median latency {f(sm["latency_ms_median"], 0)} ms    True objects removed by gate {sm["true_objects_removed_by_gate"]}',
                 '', 'Recall per class:']
        lines += [f'  {n:18s} {f(v["recall"])}   (tp {v["tp"]}, fn {v["fn"]}, fp {v["fp"]})' for n, v in sm['per_class'].items()]
        lines += ['', f'Saved to {path}']
        messagebox.showinfo('Score report', '\n'.join(lines), parent=self.root)

    def _connect(self, kind=None, quiet=False):
        if kind is None and self.backend_var.get() == 'none':      # Connect pressed while "Off" is selected
            self.set_out('link', 'Perception is set to Off. Select "Raspberry Pi 5 + Hailo-8L" (or Laptop) above, '
                                 'then press Connect.', 'Err.TLabel')
            return
        kind = kind or self.backend_var.get()
        self.cfg['backend'] = kind
        self.backend_var.set(kind)
        names = {'local': 'loading laptop models…', 'pi': f'connecting to {self.cfg["pi_host"]}…', 'none': ''}
        if names[kind]:
            self.set_out('link', names[kind], 'Warn.TLabel')
            self.root.update_idletasks()
        err = self.app.set_backend(kind, self.cfg['pi_host'], self.cfg['pi_port'] or 5600, self.cfg['pi_jpeg'])
        if err:
            self.set_out('link', f'failed: {err}', 'Err.TLabel')
        elif kind == 'none':
            self.set_out('link', 'perception off (simulator only)', 'Warn.TLabel')
        else:
            self.set_out('link', f'connected: {self.app.backend.label}' +
                         ('  (the link opens with the first frame)' if kind == 'pi' else ''), 'Ok.TLabel')
        self.log_n = 0

    def _post_changed(self):
        self.cfg['post'] = self.post_var.get()
        self.app.set_perception_settings(post=self.cfg['post'])
        for d in self.app.post_stats.values():
            d.clear()

    def _test_link(self):
        host, port = self.cfg['pi_host'], self.cfg['pi_port'] or 5600
        if not host:
            self.set_out('link', 'enter the Pi address first', 'Err.TLabel')
            return
        if self.app.backend_kind == 'pi':
            b = self.app.backend
            ok = b.error is None and self.app.results_per_s() is not None
            self.set_out('link', 'link is live: results are arriving' if ok else f'link in use, no results yet ({b.error or "waiting"})',
                         'Ok.TLabel' if ok else 'Warn.TLabel')
            return
        self.set_out('link', f'testing {host}:{port}…', 'Warn.TLabel')

        def work():
            from twin.backends import ping_pi
            try:
                r = ping_pi(host, port)
                s = r.get('settings', {})
                msg = (f'Pi server reachable, round trip {r["rtt_ms"]:.0f} ms. '
                       f'Post-processing: {"FPGA over SPI" if r.get("fpga") else "CPU"}. '
                       f'Server gate {"on" if s.get("gate") else "off"}, margin {s.get("gate_margin", "-")} px.')
                style = 'Ok.TLabel'
            except Exception as e:
                msg, style = f'no answer from {host}:{port}: {type(e).__name__}: {e}', 'Err.TLabel'
            self.root.after(0, lambda: self.set_out('link', msg, style))
        threading.Thread(target=work, daemon=True).start()

    def _server_cmd(self):
        if not hasattr(self, 'cmd_text'):
            return
        c = self.cfg
        cmd = f'python3 ~/twin/pi/twin_pi_server.py --models {c["srv_models"]} --det-hef {c["srv_hef"]} --port {c["pi_port"] or 5600}'
        if c['srv_fpga']:
            try:
                hz = int(float(c['srv_mhz']) * 1e6)
            except ValueError:
                hz = 20_000_000
            cmd += f' --fpga --spi {c["srv_spi"]} --spi-hz {hz} --ready-gpio {c["srv_gpio"]} --fpga-code {c["srv_code"]}'
        self.cmd_text.configure(state='normal')
        self.cmd_text.delete('1.0', 'end')
        self.cmd_text.insert('1.0', cmd)
        self.cmd_text.configure(state='disabled')

    def _copy_cmd(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.cmd_text.get('1.0', 'end').strip())
        self.set_out('status', 'Pi server command copied', 'Ok.TLabel')

    def _hz_errors(self):
        e = list(self.app.hz_errs)
        if len(e) < 5:
            self.set_out('calib', f'need at least 5 frames with a confident horizon (have {len(e)}); keep perception running.', 'Warn.TLabel')
            return None
        return e

    def _horizon_bias(self):
        e = self._hz_errors()
        if e is None:
            return
        mid = sorted((l + r) / 2 for l, r in e)
        mean = sum(mid) / len(mid)
        roll = [math.degrees(math.atan((r - l) / 1280.0)) for l, r in e]
        mroll = sum(roll) / len(roll)
        f = self.app.focal_px()
        pitch = math.degrees(math.atan(mean / f))
        side = 'below' if mean > 0 else 'above'
        self.set_out('calib', f'Over {len(e)} frames the predicted horizon sits {abs(mean):.1f} px {side} the true one '
                              f'(median {mid[len(mid) // 2]:+.1f} px), i.e. {abs(pitch):.2f}° of camera pitch; '
                              f'tilt error {mroll:+.2f}°. Small values mean the horizon model needs no correction.', 'Muted.TLabel')

    def _calib_gate(self):
        e = self._hz_errors()
        if e is None:
            return
        worst = sorted(max(abs(l), abs(r)) for l, r in e)
        p95 = worst[min(len(worst) - 1, int(0.95 * len(worst)))]
        margin = int(math.ceil(p95 + 5))
        margin = max(5, min(80, margin))
        self.cfg['gate_margin'] = margin
        self.v['gate_margin'].set(margin)
        self.cb['gate_margin']()
        self.set_out('calib', f'95% of frames have a horizon error below {p95:.1f} px, so the gate margin is set to '
                              f'{margin} px (error + 5 px): boxes are dropped only when they are clearly above the horizon.',
                     'Ok.TLabel')

    # ------------------------------------------------------------------ settings file
    def _save_file(self):
        data = {k: self.cfg[k] for k in SETTINGS_KEYS if k in self.cfg}
        self.settings_path.write_text(json.dumps(data, indent=1))
        self.set_out('status', f'settings saved to {self.settings_path.name}', 'Ok.TLabel')

    def _load_file(self, quiet=False):
        try:
            data = json.loads(self.settings_path.read_text())
            for k in SETTINGS_KEYS:
                if k in data:
                    self.cfg[k] = data[k]
        except (OSError, ValueError):
            if not quiet:
                messagebox.showwarning('Settings', f'no settings file at {self.settings_path}', parent=self.root)

    def _defaults(self):
        for k in SETTINGS_KEYS:
            self.cfg[k] = DEFAULTS[k]
        self._apply_all()

    # ------------------------------------------------------------------ live panels
    def _refresh(self):
        a = self.app
        if a is None or getattr(a, '_quitting', False):
            return
        r, sea, rb = a.result, a.env.sea, a.robot
        fmt = lambda v, p=2: '-' if v is None else f'{v:.{p}f}'
        # header
        self.b_perc.configure(text='Pause perception' if a.perceive else 'Start perception')
        self.b_view.configure(text='Chase view' if a.fpv else 'Robot camera view')
        self.b_rec.configure(text='Stop recording' if a.run_dir is not None else 'Record',
                             style='Rec.TButton' if a.run_dir is not None else 'TButton')
        if self.view_var.get() != ('camera' if a.fpv else 'chase'):
            self.view_var.set('camera' if a.fpv else 'chase')
        if a.backend is None:
            st, sty = 'perception off', 'Warn.TLabel'
        elif a.backend.error:
            st, sty = f'perception error: {a.backend.error[:60]}', 'Err.TLabel'
        elif not a.perceive:
            st, sty = 'perception paused', 'Warn.TLabel'
        else:
            st, sty = f'perception running · {a.backend.label}', 'Ok.TLabel'
        if not str(self.out['status'].cget('text')).startswith(('snapshot', 'settings', 'Pi server command', 'video')) or a.backend and a.backend.error:
            self.set_out('status', st, sty)
        # keep controls in step with keyboard changes made in the 3D view
        if int(self.cfg.get('beaufort', 0)) != sea.beaufort:
            self.cfg['beaufort'] = sea.beaufort
            self.v['beaufort'].set(sea.beaufort)
            self.show_fn['beaufort'](sea.beaufort)
        self.out_sea()
        if self.light_var.get() != a.env.lighting_name:
            self.light_var.set(a.env.lighting_name)
        if self.auto_var.get() != rb.autopilot:
            self.auto_var.set(rb.autopilot)
        for key in ('show_gt', 'show_det', 'show_horizon', 'show_mask'):
            if self.v[key].get() != getattr(a, key):
                self.v[key].set(getattr(a, key))
                self.cfg[key] = getattr(a, key)
        # calibration read-outs
        vfov = math.degrees(2 * math.atan(math.tan(math.radians(rb.hfov) / 2) / rb.aspect))
        self.set_out('c_res', '1280 × 720')
        self.set_out('c_vfov', f'{vfov:.1f}°')
        self.set_out('c_f', f'{a.focal_px():.0f} px')
        self.set_out('c_pp', '640, 360 px')
        # telemetry
        self.set_out('t_pos', f'{rb.x:7.1f}, {rb.y:7.1f} m')
        self.set_out('t_head', f'{(90 - math.degrees(rb.heading)) % 360:5.1f}° (from north)')
        self.set_out('t_speed', f'{rb.speed:.2f} m/s')
        self.set_out('t_heave', f'{rb.z:+.2f} m')
        self.set_out('t_att', f'{rb.pitch:+.1f}° / {rb.roll:+.1f}°')
        cp = rb.cam_pos()
        self.set_out('t_cam', f'{cp.z - sea.height(cp.x, cp.y, a.t):.2f} m')
        self.set_out('t_mode', 'autopilot' if rb.autopilot else 'manual (W/S/A/D)')
        self.set_out('t_time', f'{a.t:.0f} s')
        from twin.ocean import WIND_MS
        self.set_out('s_bf', f'B{sea.beaufort} {BEAUFORT_NAME[sea.beaufort]}')
        self.set_out('s_hs', f'{sea.hs:.2f} m')
        self.set_out('s_wind', f'{WIND_MS[sea.beaufort]:.1f} m/s')
        self.set_out('s_light', a.env.lighting_name)
        self.set_out('s_rain', 'off' if a.env.rain <= 0 else f'{a.env.rain:.2f}')
        self.set_out('s_obj', str(len(getattr(a, 'gts_now', []))))
        # perception
        rps = a.results_per_s()
        self.set_out('p_fps', fmt(rps, 1))
        self.set_out('p_lat', fmt(r.get('latency_ms') if r else None, 0))
        sm = a.board.summary()
        self.set_out('p_frames', str(sm['frames']))
        if r is not None:
            tm = r.get('timing_ms', {})
            self.set_out('p_models', ' / '.join(fmt(tm.get(k), 0) for k in ('water', 'horizon', 'seastate', 'detector')) + ' ms')
            self.set_out('p_post', (f'FPGA {r["fpga"].get("fpga_us", 0):.1f} µs' if r.get('fpga') else f'CPU {fmt(tm.get("post"), 1)} ms'))
            kept = sum(d['kept'] for d in r['detections'])
            self.set_out('p_det', f'{kept} / {len(r["detections"]) - kept}')
            self.set_out('p_hz', f'{r["horizon"]["agreement"]:.2f}' + ('' if r['horizon'].get('gate_on') else '  (gate off)'))
            s = r.get('sea')
            self.set_out('p_sea', f'{s["category"]} (B≈{s["beaufort"]:.1f})' if s else 'no sea patch')
        self.set_out('sc_rec', fmt(sm['recall']))
        self.set_out('sc_prec', fmt(sm['precision']))
        self.set_out('sc_hz', fmt(sm['horizon_error_px'], 1) + ' px')
        self.set_out('sc_sea', fmt(sm['sea_state_accuracy']))
        self.set_out('sc_gate', str(sm['true_objects_removed_by_gate']))
        for n, v in sm['per_class'].items():
            self.set_out(f'cls_{n}', f'{fmt(v["recall"])}   ({v["tp"]}/{v["tp"] + v["fn"]})')
        # link
        b = a.backend
        self.set_out('l_backend', {'local': 'laptop ONNX', 'pi': 'Raspberry Pi', 'none': 'off'}[a.backend_kind])
        self.set_out('l_rate', fmt(rps, 1))
        self.set_out('l_net', fmt(r.get('network_ms') if r else None, 0) + ' ms')
        ps = a.post_stats
        mean = lambda d: sum(d) / len(d) if d else None
        mode = {'cpu': 'Pi CPU', 'fpga': 'FPGA', 'both': 'both (FPGA used)'}.get(r.get('post_mode'), '-') if r else '-'
        self.set_out('l_fpga', mode)
        self.set_out('l_lat', fmt(mean(ps['e2e']), 0) + ' ms')
        self.set_out('l_srv', fmt(mean(ps['server']), 1) + ' ms')
        self.set_out('l_post_cpu', fmt(mean(ps['cpu']), 2) + ' ms')
        self.set_out('l_post_fpga', fmt(mean(ps['fpga']), 2) + ' ms')
        self.set_out('l_fpga_us', (fmt(mean(ps['fpga_us']), 1) + ' µs') if ps['fpga_us'] else '-')
        ag = ps['agree']
        self.set_out('l_agree', f'{sum(ag)}/{len(ag)} frames identical' if ag else '-',
                     ('Ok.TLabel' if sum(ag) == len(ag) else 'Warn.TLabel') if ag else 'Val.TLabel')
        err = (b.error if b else None) or a.backend_msg or 'none'
        self.set_out('l_err', err[:34], 'Err.TLabel' if err != 'none' else 'Val.TLabel')
        self._refresh_autonomy()
        # detection log (append only the new lines)
        lines = list(a.det_log)
        if len(lines) and lines[-1] != getattr(self, '_last_line', None):
            new = lines[-min(len(lines), 30):]
            self._last_line = lines[-1]
            self.log.configure(state='normal')
            self.log.delete('1.0', 'end')
            self.log.insert('end', ' frame  class             conf  box\n' + '\n'.join(reversed(new)))
            self.log.configure(state='disabled')

    def out_sea(self):
        from twin.ocean import HS_M, WIND_MS
        b = int(self.cfg.get('beaufort', 4))
        self.set_out('sea_desc', f'{BEAUFORT_NAME[b]} · Hs {HS_M[b]:.2f} m · wind {WIND_MS[b]:.1f} m/s')
