"""Environment: sky, ocean, lighting/weather presets, rain overlay, distant coastline."""
import math
import random

from panda3d.core import (CardMaker, Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat,
                          GeomVertexWriter, LVector3f, NodePath, Shader, TransparencyAttrib)

from .ocean import SeaState, make_ocean_grid, make_sky_dome, ocean_shader, sky_shader

# name: sun elevation/azimuth (deg), sun colour, zenith, horizon, deep water, shallow water, fog colour,
#       fog density (1/m), cloud cover, object light (tint applied to sprites)
LIGHTING = {
    'day':      dict(sun=(45, 140), sun_col=(1.0, 0.96, 0.88), zenith=(0.20, 0.42, 0.78), horizon=(0.70, 0.80, 0.90),
                     deep=(0.01, 0.07, 0.12), shallow=(0.02, 0.20, 0.24), fog=(0.72, 0.80, 0.88), fog_d=0.00012,
                     clouds=0.25, light=(1.0, 1.0, 1.0)),
    'golden':   dict(sun=(8, 250), sun_col=(1.0, 0.70, 0.40), zenith=(0.22, 0.30, 0.55), horizon=(0.95, 0.66, 0.45),
                     deep=(0.02, 0.05, 0.09), shallow=(0.08, 0.12, 0.14), fog=(0.88, 0.66, 0.50), fog_d=0.00018,
                     clouds=0.30, light=(1.0, 0.82, 0.66)),
    'overcast': dict(sun=(35, 160), sun_col=(0.35, 0.35, 0.36), zenith=(0.50, 0.53, 0.57), horizon=(0.70, 0.72, 0.74),
                     deep=(0.03, 0.06, 0.08), shallow=(0.06, 0.12, 0.13), fog=(0.68, 0.70, 0.72), fog_d=0.00035,
                     clouds=0.85, light=(0.78, 0.80, 0.82)),
    'dusk':     dict(sun=(-4, 260), sun_col=(0.25, 0.15, 0.10), zenith=(0.04, 0.06, 0.14), horizon=(0.30, 0.24, 0.30),
                     deep=(0.005, 0.012, 0.025), shallow=(0.01, 0.025, 0.04), fog=(0.20, 0.18, 0.24), fog_d=0.00030,
                     clouds=0.40, light=(0.35, 0.33, 0.40)),
    'fog':      dict(sun=(30, 150), sun_col=(0.30, 0.30, 0.30), zenith=(0.70, 0.72, 0.74), horizon=(0.78, 0.79, 0.80),
                     deep=(0.05, 0.08, 0.09), shallow=(0.08, 0.12, 0.13), fog=(0.78, 0.79, 0.80), fog_d=0.0028,
                     clouds=0.90, light=(0.82, 0.83, 0.84)),
}

SPRITE_VERT = """
#version 150
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelMatrix;
in vec4 p3d_Vertex;
in vec2 p3d_MultiTexCoord0;
out vec2 uv;
out vec3 wpos;
void main(){ uv = p3d_MultiTexCoord0; wpos = (p3d_ModelMatrix * p3d_Vertex).xyz;
             gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; }
"""
SPRITE_FRAG = """
#version 150
in vec2 uv;
in vec3 wpos;
uniform sampler2D p3d_Texture0;
uniform vec3 cam_pos;
uniform vec3 light;
uniform vec3 fog_col;
uniform float fog_density;
uniform float waterline;
out vec4 color;
void main(){
  vec4 c = texture(p3d_Texture0, uv);
  if (c.a < 0.04 || wpos.z < waterline) discard;
  float f = 1.0 - exp(-fog_density * length(cam_pos - wpos));
  color = vec4(mix(c.rgb * light, fog_col, clamp(f, 0.0, 1.0)), c.a);
}
"""

RAIN_VERT = """
#version 150
uniform mat4 p3d_ModelViewProjectionMatrix;
in vec4 p3d_Vertex;
in vec2 p3d_MultiTexCoord0;
out vec2 uv;
void main(){ uv = p3d_MultiTexCoord0; gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; }
"""
RAIN_FRAG = """
#version 150
in vec2 uv;
uniform float t;
uniform float amount;
out vec4 color;
float hash(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
void main(){
  float a = 0.0;
  for (int l = 0; l < 3; ++l) {
    float s = 60.0 + 50.0 * float(l);
    vec2 p = vec2(uv.x * s + uv.y * 4.0, uv.y * s * 0.25 + t * (6.0 + 3.0 * float(l)));
    vec2 cell = floor(p); vec2 f = fract(p);
    float h = hash(cell + float(l) * 17.0);
    a += step(1.0 - amount * 0.35, h) * smoothstep(0.08, 0.0, abs(f.x - 0.5)) * smoothstep(0.0, 0.3, f.y) * smoothstep(1.0, 0.5, f.y);
  }
  color = vec4(vec3(0.78, 0.80, 0.84), clamp(a * 0.45, 0.0, 0.6) + amount * 0.12);
}
"""


class Environment:
    def __init__(self, base, beaufort=3, lighting='day', rain=0.0, wind_dir=30.0, seed=1):
        self.base = base
        self.sea = SeaState(beaufort, wind_dir, seed)
        self.sky = make_sky_dome()
        self.sky.reparent_to(base.render)
        self.sky.set_shader(sky_shader())
        self.sky.set_bin('background', 0)
        self.sky.set_depth_write(False)
        self.sky.set_light_off()
        self.ocean = make_ocean_grid()
        self.ocean.reparent_to(base.render)
        self.ocean.set_shader(ocean_shader())
        self.sprite_shader = Shader.make(Shader.SL_GLSL, SPRITE_VERT, SPRITE_FRAG)
        self.coast = NodePath('coast')
        self.coast.reparent_to(base.render)
        self.rain_card = None
        self.rain = 0.0
        self.set_lighting(lighting)
        self.set_rain(rain)
        self.apply_sea()

    # ---- settings ----
    def set_sea_state(self, beaufort):
        self.sea.set(beaufort)
        self.apply_sea()

    def apply_sea(self):
        wa, wb = self.sea.shader_inputs()
        self.ocean.set_shader_input('wave_a', wa)
        self.ocean.set_shader_input('wave_b', wb)
        self.ocean.set_shader_input('foam_cover', self.sea.foam)
        self.ocean.set_shader_input('wind', self.sea.wind)

    def set_lighting(self, name):
        self.lighting_name = name
        p = LIGHTING[name]
        el, az = map(math.radians, p['sun'])
        self.sun_dir = LVector3f(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
        self.light = p['light']
        self.fog_col, self.fog_d = p['fog'], p['fog_d']
        for np_ in (self.sky, self.ocean):
            np_.set_shader_input('sun_dir', self.sun_dir)
            np_.set_shader_input('sun_col', p['sun_col'])
            np_.set_shader_input('sky_zenith', p['zenith'])
            np_.set_shader_input('sky_horizon', p['horizon'])
            np_.set_shader_input('fog_col', p['fog'])
            np_.set_shader_input('fog_density', p['fog_d'])
        self.ocean.set_shader_input('water_deep', p['deep'])
        self.ocean.set_shader_input('water_shallow', p['shallow'])
        self.sky.set_shader_input('clouds', p['clouds'])
        self.base.set_background_color(*p['fog'], 1)
        for n in self.coast.get_children():
            n.set_shader_input('light', self.light)
            n.set_shader_input('fog_col', self.fog_col)
            n.set_shader_input('fog_density', self.fog_d)

    def attach_rain(self, camera_np, hfov_deg, aspect):
        """Rain streaks on a card just in front of the robot camera, so they appear in the camera frames too."""
        if self.rain_card is not None:
            self.rain_card.remove_node()
        d = 0.5
        hw = d * math.tan(math.radians(hfov_deg) / 2) * 1.05
        hh = hw / aspect
        cm = CardMaker('rain')
        cm.set_frame(-hw, hw, -hh, hh)
        self.rain_card = camera_np.attach_new_node(cm.generate())
        self.rain_card.set_pos(0, d, 0)
        self.rain_card.set_shader(Shader.make(Shader.SL_GLSL, RAIN_VERT, RAIN_FRAG))
        self.rain_card.set_transparency(TransparencyAttrib.M_alpha)
        self.rain_card.set_bin('fixed', 10)
        self.rain_card.set_depth_test(False)
        self.rain_card.set_depth_write(False)
        self.set_rain(self.rain)

    def set_rain(self, amount):
        self.rain = amount
        if self.rain_card is None:
            return
        self.rain_card.set_shader_input('amount', amount)
        self.rain_card.show() if amount > 0 else self.rain_card.hide()

    def add_coast(self, bearing_deg, distance, length, height, seed=0):
        """A low ridge of land on the horizon (detected as 'obstacle' by the water model, not by the detector)."""
        rng = random.Random(seed)
        n = 40
        vdata = GeomVertexData('coast', GeomVertexFormat.get_v3t2(), Geom.UH_static)
        vw, tw = GeomVertexWriter(vdata, 'vertex'), GeomVertexWriter(vdata, 'texcoord')
        b = math.radians(bearing_deg)
        cx, cy = distance * math.cos(b), distance * math.sin(b)
        ux, uy = -math.sin(b), math.cos(b)
        hs = [height * (0.35 + 0.65 * rng.random()) for _ in range(n + 1)]
        for i in range(n + 1):
            s = (i / n - 0.5) * length
            x, y = cx + ux * s, cy + uy * s
            vw.add_data3(x, y, -2.0); tw.add_data2(i / n, 0)
            vw.add_data3(x, y, hs[i] * math.sin(math.pi * i / n) ** 0.5); tw.add_data2(i / n, 1)
        tris = GeomTriangles(Geom.UH_static)
        for i in range(n):
            a = 2 * i
            tris.add_vertices(a, a + 2, a + 1)
            tris.add_vertices(a + 1, a + 2, a + 3)
        geom = Geom(vdata)
        geom.add_primitive(tris)
        node = self.coast.attach_new_node(GeomNode('ridge'))
        node.node().add_geom(geom)
        node.set_two_sided(True)
        node.set_shader(Shader.make(Shader.SL_GLSL, """
#version 150
uniform mat4 p3d_ModelViewProjectionMatrix; uniform mat4 p3d_ModelMatrix;
in vec4 p3d_Vertex; in vec2 p3d_MultiTexCoord0; out vec2 uv; out vec3 wpos;
void main(){ uv = p3d_MultiTexCoord0; wpos = (p3d_ModelMatrix * p3d_Vertex).xyz; gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; }
""", """
#version 150
in vec2 uv; in vec3 wpos; uniform vec3 cam_pos; uniform vec3 light; uniform vec3 fog_col; uniform float fog_density;
out vec4 color;
void main(){ vec3 c = mix(vec3(0.20, 0.24, 0.16), vec3(0.42, 0.40, 0.30), uv.y) * light;
             float f = 1.0 - exp(-fog_density * length(cam_pos - wpos) * 0.7);
             color = vec4(mix(c, fog_col, clamp(f, 0.0, 0.95)), 1.0); }
"""))
        node.set_shader_input('light', self.light)
        node.set_shader_input('fog_col', self.fog_col)
        node.set_shader_input('fog_density', self.fog_d)
        node.set_shader_input('cam_pos', LVector3f(0, 0, 2))

    def clear_coast(self):
        for n in self.coast.get_children():
            n.remove_node()

    # ---- per frame ----
    def update(self, t, cam_pos):
        self.ocean.set_pos(cam_pos.x, cam_pos.y, 0)
        self.sky.set_pos(cam_pos)
        for np_ in (self.sky, self.ocean):
            np_.set_shader_input('t', t)
        self.ocean.set_shader_input('cam_pos', cam_pos)
        for n in self.coast.get_children():
            n.set_shader_input('cam_pos', cam_pos)
        if self.rain_card is not None:
            self.rain_card.set_shader_input('t', t)
