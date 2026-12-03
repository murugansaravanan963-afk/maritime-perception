"""Ocean surface: Gerstner waves driven by the Beaufort sea state, rendered with a GLSL shader.

The same wave set is evaluated on the GPU (rendering) and on the CPU (buoyancy of the robot and the
objects), so everything floats on the waves you see.

Sea state -> waves (WMO table and Pierson-Moskowitz spectrum, simplified):
  significant wave height Hs and wind speed U per Beaufort level; peak period Tp = 2*pi*U / (0.877 g);
  peak wavelength = g Tp^2 / (2 pi); 8 component waves around the peak, spread around the wind direction;
  sum of A_i^2 = Hs^2 / 8 (so 4*sqrt(m0) = Hs); plus 6 short wind-chop waves (1.4-12 m) whose
  steepness grows with the level, so a gale looks rough; whitecap coverage also grows with the level.
"""
import math
import random

import numpy as np
from panda3d.core import (Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat,
                          GeomVertexWriter, PTA_LVecBase4f, LVecBase4f, Shader, NodePath)

G = 9.81
#            Beaufort: 1     2     3     4     5     6     7     8
HS_M = {1: 0.10, 2: 0.25, 3: 0.65, 4: 1.10, 5: 2.00, 6: 3.00, 7: 4.20, 8: 5.60}
WIND_MS = {1: 1.0, 2: 2.6, 3: 4.4, 4: 6.7, 5: 9.3, 6: 12.3, 7: 15.5, 8: 18.9}
FOAM_COVER = {1: 0.0, 2: 0.0, 3: 0.08, 4: 0.20, 5: 0.35, 6: 0.50, 7: 0.65, 8: 0.80}
N_SWELL = 8
N_CHOP = 6
N_WAVES = N_SWELL + N_CHOP
# steepness (k*a) of the short wind chop per Beaufort level: what makes a gale look rough
CHOP_KA = {1: 0.015, 2: 0.03, 3: 0.055, 4: 0.075, 5: 0.10, 6: 0.12, 7: 0.14, 8: 0.16}


class SeaState:
    def __init__(self, beaufort=3, wind_dir_deg=30.0, seed=1):
        self.set(beaufort, wind_dir_deg, seed)

    def set(self, beaufort, wind_dir_deg=None, seed=None):
        self.beaufort = int(min(8, max(1, beaufort)))
        if wind_dir_deg is not None:
            self.wind_dir = math.radians(wind_dir_deg)
        rng = random.Random(seed if seed is not None else 1)
        hs, u = HS_M[self.beaufort], WIND_MS[self.beaufort]
        tp = 2 * math.pi * u / (0.877 * G)
        lam_p = max(1.5, G * tp * tp / (2 * math.pi))
        ratios = [1.7, 1.3, 1.0, 0.8, 0.6, 0.45, 0.33, 0.24]
        w = np.array([r ** (1.5 if self.beaufort < 5 else 1.0) for r in ratios])
        amps = w / np.sqrt((w ** 2).sum()) * math.sqrt(hs * hs / 8.0) * math.sqrt(2)
        q_total = min(0.85, 0.30 + 0.07 * self.beaufort)
        self.waves = []        # (dir_x, dir_y, k, omega, amplitude, Q_i, phase)
        for i, (r, a) in enumerate(zip(ratios, amps)):
            lam = lam_p * r
            k = 2 * math.pi / lam
            a = min(float(a), max(0.004, 1.5 * CHOP_KA[self.beaufort]) / k)   # calm seas stay calm: cap the steepness
            ang = self.wind_dir + rng.uniform(-0.6, 0.6) * (0.4 + 0.6 * i / N_WAVES)
            q = q_total / (k * a * N_SWELL) if a > 0 else 0.0
            self.waves.append((math.cos(ang), math.sin(ang), k, math.sqrt(G * k), float(a), min(q, 1.0), rng.uniform(0, 6.28)))
        # short wind chop on top of the swell, steepness-limited (ka), wider spread of directions
        ka = CHOP_KA[self.beaufort]
        for j, lam in enumerate([12.0, 8.0, 5.0, 3.2, 2.1, 1.4]):
            k = 2 * math.pi / lam
            a = ka / k
            ang = self.wind_dir + rng.uniform(-1.0, 1.0)
            q = min(1.0, (0.25 + 0.06 * self.beaufort) / (k * a * N_CHOP))
            self.waves.append((math.cos(ang), math.sin(ang), k, math.sqrt(G * k), float(a), q, rng.uniform(0, 6.28)))
        self.hs, self.wind = hs, u
        self.foam = FOAM_COVER[self.beaufort]

    # ---- CPU side (buoyancy) ----
    def height(self, x, y, t):
        z = 0.0
        for dx, dy, k, om, a, q, ph in self.waves:
            z += a * math.sin(k * (dx * x + dy * y) - om * t + ph)
        return z

    def normal(self, x, y, t):
        nx = ny = 0.0
        nz = 1.0
        for dx, dy, k, om, a, q, ph in self.waves:
            th = k * (dx * x + dy * y) - om * t + ph
            c, s = math.cos(th), math.sin(th)
            nx -= dx * k * a * c
            ny -= dy * k * a * c
            nz -= q * k * a * s
        n = math.sqrt(nx * nx + ny * ny + nz * nz)
        return nx / n, ny / n, nz / n

    # ---- GPU side ----
    def shader_inputs(self):
        wa, wb = PTA_LVecBase4f(), PTA_LVecBase4f()
        for dx, dy, k, om, a, q, ph in self.waves:
            wa.push_back(LVecBase4f(dx, dy, k, om))
            wb.push_back(LVecBase4f(a, q, ph, 0))
        return wa, wb


OCEAN_VERT = """
#version 150
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelMatrix;
in vec4 p3d_Vertex;
uniform vec4 wave_a[14];   // dir.x, dir.y, k, omega
uniform vec4 wave_b[14];   // amplitude, Q, phase, -
uniform float t;
out vec3 wpos;
out vec3 wnormal;
out float jac;
void main() {
  vec4 w = p3d_ModelMatrix * p3d_Vertex;
  vec3 p = vec3(w.x, w.y, 0.0);
  vec3 n = vec3(0.0, 0.0, 1.0);
  float j = 1.0;
  for (int i = 0; i < 14; ++i) {
    vec2 d = wave_a[i].xy; float k = wave_a[i].z, om = wave_a[i].w;
    float a = wave_b[i].x, q = wave_b[i].y, ph = wave_b[i].z;
    float th = k * dot(d, w.xy) - om * t + ph;
    float c = cos(th), s = sin(th);
    p.xy += q * a * d * c;
    p.z  += a * s;
    n.xy -= d * k * a * c;
    n.z  -= q * k * a * s;
    j    -= q * k * a * s;
  }
  wpos = p; wnormal = n; jac = j;
  gl_Position = p3d_ModelViewProjectionMatrix * vec4(p - vec3(w.x, w.y, 0.0) + p3d_Vertex.xyz, 1.0);
}
"""

OCEAN_FRAG = """
#version 150
in vec3 wpos;
in vec3 wnormal;
in float jac;
uniform vec3 cam_pos;
uniform vec3 sun_dir;
uniform vec3 sun_col;
uniform vec3 sky_zenith;
uniform vec3 sky_horizon;
uniform vec3 water_deep;
uniform vec3 water_shallow;
uniform vec3 fog_col;
uniform float fog_density;
uniform float foam_cover;
uniform float wind;
uniform float t;
out vec4 color;
float hash(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
float noise(vec2 p){ vec2 i = floor(p), f = fract(p); vec2 u = f*f*(3.0-2.0*f);
  return mix(mix(hash(i), hash(i+vec2(1,0)), u.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), u.x), u.y); }
float fbm(vec2 p){ float v = 0.0, a = 0.5; for (int i = 0; i < 4; ++i){ v += a*noise(p); p *= 2.03; a *= 0.5; } return v; }
vec3 sky(vec3 d){ float h = clamp(d.z, 0.0, 1.0); return mix(sky_horizon, sky_zenith, pow(h, 0.45)); }
void main() {
  vec3 V = cam_pos - wpos; float dist = length(V); V /= dist;
  // small wind ripples on top of the swell (fade with distance)
  float rs = 0.03 + 0.008 * wind; float fade = exp(-dist / 60.0);
  vec2 lp = wpos.xy - floor(cam_pos.xy / 512.0) * 512.0;
  vec2 q = lp * 0.9 + vec2(t * 0.6, t * 0.35);
  vec2 g = vec2(fbm(q + vec2(0.13, 0.0)) - fbm(q - vec2(0.13, 0.0)), fbm(q + vec2(0.0, 0.13)) - fbm(q - vec2(0.0, 0.13)));
  vec3 N = normalize(normalize(wnormal) + vec3(-g * rs * 3.0 * fade, 0.0));
  float F = 0.02 + 0.98 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
  vec3 R = reflect(-V, N); R.z = abs(R.z);
  vec3 refl = sky(R);
  float crest = clamp(wpos.z * 0.6 + 0.5, 0.0, 1.0);
  vec3 body = mix(water_deep, water_shallow, crest * 0.6);
  vec3 col = mix(body, refl, F);
  float spec = pow(max(dot(R, sun_dir), 0.0), 220.0) * 2.5;
  col += sun_col * spec;
  // whitecaps on compressed (steep) crests, more with higher sea state
  float foamMask = smoothstep(0.98, 0.55, jac) * smoothstep(0.35, 0.75, fbm(lp * 0.35 + t * 0.05));
  float foam = clamp(foamMask * foam_cover * 2.2 + foam_cover * 0.25 * smoothstep(0.6, 0.9, fbm(lp * 0.12)), 0.0, 1.0);
  col = mix(col, vec3(0.92, 0.94, 0.95) * (0.55 + 0.45 * max(sun_dir.z, 0.2)), foam * fade * 0.9 + foam * 0.35);
  float f = 1.0 - exp(-fog_density * dist);
  col = mix(col, fog_col, clamp(f, 0.0, 1.0));
  color = vec4(col, 1.0);
}
"""

SKY_VERT = """
#version 150
uniform mat4 p3d_ModelViewProjectionMatrix;
in vec4 p3d_Vertex;
out vec3 dir;
void main(){ dir = normalize(p3d_Vertex.xyz); gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; }
"""

SKY_FRAG = """
#version 150
in vec3 dir;
uniform vec3 sun_dir;
uniform vec3 sun_col;
uniform vec3 sky_zenith;
uniform vec3 sky_horizon;
uniform vec3 fog_col;
uniform float fog_density;
uniform float clouds;
uniform float t;
out vec4 color;
float hash(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
float noise(vec2 p){ vec2 i = floor(p), f = fract(p); vec2 u = f*f*(3.0-2.0*f);
  return mix(mix(hash(i), hash(i+vec2(1,0)), u.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), u.x), u.y); }
float fbm(vec2 p){ float v = 0.0, a = 0.5; for (int i = 0; i < 5; ++i){ v += a*noise(p); p *= 2.1; a *= 0.5; } return v; }
void main(){
  vec3 d = normalize(dir);
  float h = clamp(d.z, 0.0, 1.0);
  vec3 col = mix(sky_horizon, sky_zenith, pow(h, 0.45));
  float sd = max(dot(d, sun_dir), 0.0);
  col += sun_col * (pow(sd, 900.0) * 6.0 + pow(sd, 12.0) * 0.25);
  if (d.z > 0.0) {
    vec2 uv = d.xy / (d.z + 0.15) * 1.2 + vec2(t * 0.004, 0.0);
    float c = smoothstep(1.0 - clouds, 1.0, fbm(uv) + clouds * 0.35);
    vec3 cc = mix(vec3(0.95), sky_horizon * 0.85, 0.4) * (0.6 + 0.4 * max(sun_dir.z, 0.0));
    col = mix(col, cc, c * smoothstep(0.0, 0.15, d.z));
  }
  // haze near and below the horizon so the far ocean edge blends in
  float haze = clamp(1.0 - smoothstep(-0.02, 0.10 / (1.0 + 40.0 * fog_density), d.z), 0.0, 1.0);
  col = mix(col, fog_col, haze);
  color = vec4(col, 1.0);
}
"""


def make_ocean_grid(n=280, radius=3000.0, power=2.6):
    """Grid that is dense near the camera and sparse far away; the node follows the camera."""
    vdata = GeomVertexData('ocean', GeomVertexFormat.get_v3(), Geom.UH_static)
    vdata.set_num_rows((n + 1) * (n + 1))
    vw = GeomVertexWriter(vdata, 'vertex')
    for j in range(n + 1):
        v = j / n * 2 - 1
        for i in range(n + 1):
            u = i / n * 2 - 1
            x = math.copysign(abs(u) ** power, u) * radius
            y = math.copysign(abs(v) ** power, v) * radius
            vw.add_data3(x, y, 0)
    tris = GeomTriangles(Geom.UH_static)
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            tris.add_vertices(a, a + 1, a + n + 2)
            tris.add_vertices(a, a + n + 2, a + n + 1)
    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode('ocean')
    node.add_geom(geom)
    return NodePath(node)


def make_sky_dome(radius=8000.0, rings=24, segs=48):
    vdata = GeomVertexData('sky', GeomVertexFormat.get_v3(), Geom.UH_static)
    vw = GeomVertexWriter(vdata, 'vertex')
    for r in range(rings + 1):
        el = -math.pi / 2 + math.pi * r / rings
        for s in range(segs + 1):
            az = 2 * math.pi * s / segs
            vw.add_data3(radius * math.cos(el) * math.cos(az), radius * math.cos(el) * math.sin(az), radius * math.sin(el))
    tris = GeomTriangles(Geom.UH_static)
    for r in range(rings):
        for s in range(segs):
            a = r * (segs + 1) + s
            tris.add_vertices(a, a + segs + 1, a + 1)
            tris.add_vertices(a + 1, a + segs + 1, a + segs + 2)
    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode('sky')
    node.add_geom(geom)
    return NodePath(node)


def ocean_shader():
    return Shader.make(Shader.SL_GLSL, OCEAN_VERT, OCEAN_FRAG)


def sky_shader():
    return Shader.make(Shader.SL_GLSL, SKY_VERT, SKY_FRAG)
