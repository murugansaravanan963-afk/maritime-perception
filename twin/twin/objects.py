"""Floating objects of the six detector classes, built from real cut-out photos (see build_sprites.py).

Each object is an upright card that turns to face the camera (axis billboard), floats on the Gerstner
waves, can move with a heading and speed, and is clipped at the water surface. Because the card is the
tight alpha box of the photo, its projection gives an exact ground-truth box.
"""
import json
import math
import random
from pathlib import Path

from panda3d.core import CardMaker, LVector3f, SamplerState, Texture, TransparencyAttrib, PNMImage, Filename

NAMES = ['powered_vessel', 'sailboat', 'small_craft', 'navigation_marker', 'person_in_water', 'other_obstacle']
# real-world height of the visible object (m) and how much of the card sits below the mean waterline
SIZE_M = {'powered_vessel': (9.0, 26.0), 'sailboat': (8.0, 15.0), 'small_craft': (1.4, 3.2),
          'navigation_marker': (1.5, 4.0), 'person_in_water': (0.55, 0.95), 'other_obstacle': (0.5, 2.2)}
SINK = {'powered_vessel': 0.06, 'sailboat': 0.04, 'small_craft': 0.12, 'navigation_marker': 0.10,
        'person_in_water': 0.25, 'other_obstacle': 0.25}


class SpriteBank:
    def __init__(self, root):
        self.root = Path(root)
        meta = json.load(open(self.root / 'sprites.json'))
        self.by_class = {n: [s for s in meta['sprites'] if s['name'] == n] for n in NAMES}
        self.cache = {}

    def texture(self, entry):
        f = entry['file']
        if f not in self.cache:
            img = PNMImage()
            img.read(Filename.from_os_specific(str(self.root / f)))
            tex = Texture(f)
            tex.load(img)
            tex.set_minfilter(SamplerState.FT_linear_mipmap_linear)
            tex.set_magfilter(SamplerState.FT_linear)
            tex.set_wrap_u(SamplerState.WM_clamp)
            tex.set_wrap_v(SamplerState.WM_clamp)
            self.cache[f] = tex
        return self.cache[f]

    def pick(self, name, rng, index=None):
        lst = self.by_class[name]
        return lst[index % len(lst)] if index is not None else rng.choice(lst)


class FloatingObject:
    def __init__(self, world, name, x, y, heading_deg=0.0, speed=0.0, height=None, sprite=None, rng=None):
        rng = rng or random.Random()
        self.world = world
        self.name, self.cls = name, NAMES.index(name)
        self.x, self.y = x, y
        self.heading = math.radians(heading_deg)
        self.speed = speed
        lo, hi = SIZE_M[name]
        self.height = height if height else rng.uniform(lo, hi)
        self.entry = sprite or world.bank.pick(name, rng)
        self.width = self.height * self.entry['w'] / self.entry['h']
        self.sink = SINK[name] * self.height
        self.phase = rng.uniform(0, 6.28)
        cm = CardMaker(name)
        cm.set_frame(-self.width / 2, self.width / 2, 0, self.height)
        self.np = world.base.render.attach_new_node(cm.generate())
        self.np.set_texture(world.bank.texture(self.entry))
        self.np.set_transparency(TransparencyAttrib.M_alpha)
        self.np.set_bin('transparent', 0)
        self.np.set_depth_write(False)
        self.np.set_two_sided(True)
        self.np.set_shader(world.env.sprite_shader)
        self.np.set_billboard_axis()
        self.z = 0.0

    def update(self, t, dt, cam_pos):
        self.x += math.cos(self.heading) * self.speed * dt
        self.y += math.sin(self.heading) * self.speed * dt
        sea = self.world.env.sea
        self.z = sea.height(self.x, self.y, t)
        bob = 0.03 * self.height * math.sin(1.3 * t + self.phase) * min(1.0, sea.hs)
        self.np.set_pos(self.x, self.y, self.z - self.sink + bob)
        self.np.set_shader_input('waterline', self.z - 0.02)
        self.np.set_shader_input('cam_pos', cam_pos)
        e = self.world.env
        self.np.set_shader_input('light', e.light)
        self.np.set_shader_input('fog_col', e.fog_col)
        self.np.set_shader_input('fog_density', e.fog_d)

    def corners_world(self, cam_pos):
        """Visible part of the card (above the local water surface) as 4 world points facing the camera."""
        dx, dy = cam_pos.x - self.x, cam_pos.y - self.y
        n = math.hypot(dx, dy) or 1.0
        rx, ry = -dy / n, dx / n                       # right vector of a camera-facing card
        base = self.np.get_pos()
        z0 = max(base.z, self.z)                        # waterline
        z1 = base.z + self.height
        hw = self.width / 2
        return [LVector3f(base.x - rx * hw, base.y - ry * hw, z0), LVector3f(base.x + rx * hw, base.y + ry * hw, z0),
                LVector3f(base.x - rx * hw, base.y - ry * hw, z1), LVector3f(base.x + rx * hw, base.y + ry * hw, z1)]

    def remove(self):
        self.np.remove_node()
