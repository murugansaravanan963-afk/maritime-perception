"""The aqua robot: a small autonomous surface vessel (USV) with a bow camera.

The hull rides on the same Gerstner waves as everything else: heave from the mean height under the
hull, pitch and roll from the bow/stern and port/starboard heights, smoothed by a first-order filter
(hull inertia). The camera sits on a short mast at the bow, so the camera rolls and pitches with the
sea, as it does on a real boat. Driven by an autopilot (waypoints) or by the keyboard.
"""
import math

from panda3d.core import (Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter,
                          NodePath, PerspectiveLens, LVector3f)


class _Mesh:
    """Tiny helper to build flat-shaded coloured geometry (faces get a fixed brightness by direction)."""

    def __init__(self, name):
        self.vdata = GeomVertexData(name, GeomVertexFormat.get_v3c4(), Geom.UH_static)
        self.vw, self.cw = GeomVertexWriter(self.vdata, 'vertex'), GeomVertexWriter(self.vdata, 'color')
        self.tris = GeomTriangles(Geom.UH_static)
        self.n, self.name = 0, name

    def poly(self, pts, col, shade=1.0):
        c = (col[0] * shade, col[1] * shade, col[2] * shade, 1)
        for p in pts:
            self.vw.add_data3(*p); self.cw.add_data4(*c)
        for i in range(1, len(pts) - 1):
            self.tris.add_vertices(self.n, self.n + i, self.n + i + 1)
        self.n += len(pts)

    def box(self, x0, x1, y0, y1, z0, z1, col):
        self.poly([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], col, 1.0)    # top
        self.poly([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], col, 0.85)   # front
        self.poly([(x1, y0, z0), (x0, y0, z0), (x0, y0, z1), (x1, y0, z1)], col, 0.65)   # back
        self.poly([(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)], col, 0.75)   # port
        self.poly([(x1, y1, z0), (x1, y0, z0), (x1, y0, z1), (x1, y1, z1)], col, 0.75)   # starboard

    def node(self):
        geom = Geom(self.vdata)
        geom.add_primitive(self.tris)
        gn = GeomNode(self.name)
        gn.add_geom(geom)
        return NodePath(gn)


def robot_geom(length=4.2, beam=1.7, depth=0.7):
    """Aqua robot: a small autonomous surface vessel with a cabin, solar panel, mast-mounted camera pod and antenna.
    Local frame: x = starboard, y = forward, z = up; the waterline is z = 0."""
    m = _Mesh('aqua_robot')
    L, B = length / 2, beam / 2
    outline = [(-B, -L), (-B, L * 0.45), (0.0, L), (B, L * 0.45), (B, -L)]      # (x, y) around the deck
    white, dark, orange = (0.93, 0.93, 0.95), (0.18, 0.20, 0.24), (0.98, 0.45, 0.08)
    for i in range(len(outline)):
        (ax, ay), (bx, by) = outline[i], outline[(i + 1) % len(outline)]
        side = 0.7 + 0.2 * abs(by - ay) / max(1e-6, math.hypot(bx - ax, by - ay))
        m.poly([(ax, ay, -0.30), (bx, by, -0.30), (bx, by, 0.05), (ax, ay, 0.05)], dark, side)        # below waterline band
        m.poly([(ax, ay, 0.05), (bx, by, 0.05), (bx, by, depth - 0.12), (ax, ay, depth - 0.12)], white, side)
        m.poly([(ax, ay, depth - 0.12), (bx, by, depth - 0.12), (bx, by, depth), (ax, ay, depth)], orange, side)
    m.poly([(x, y, depth) for x, y in outline], (0.55, 0.58, 0.62), 1.0)                                # deck
    m.box(-0.55, 0.55, -1.1, 0.5, depth, depth + 0.55, (0.82, 0.84, 0.87))                              # cabin
    m.box(-0.56, 0.56, 0.1, 0.51, depth + 0.25, depth + 0.45, (0.10, 0.14, 0.20))                       # windows
    m.box(-0.62, 0.62, -1.2, 0.55, depth + 0.55, depth + 0.60, (0.10, 0.16, 0.38))                      # solar panel
    m.box(-0.05, 0.05, 1.42, 1.52, depth, 2.05, (0.30, 0.31, 0.33))                                     # camera mast
    m.box(-0.14, 0.14, 1.35, 1.62, 2.02, 2.32, (0.08, 0.08, 0.09))                                      # camera pod
    m.box(-0.025, 0.025, -0.75, -0.70, depth + 0.6, depth + 2.0, (0.25, 0.25, 0.27))                    # antenna
    m.box(-0.06, 0.06, -0.78, -0.66, depth + 2.0, depth + 2.12, orange)                                 # beacon
    return m.node()


class Robot:
    def __init__(self, base, env, x=0.0, y=0.0, heading_deg=90.0, cam_height=2.2, hfov=70.0, aspect=16 / 9):
        self.base, self.env = base, env
        self.x, self.y = x, y
        self.heading = math.radians(heading_deg)       # 0 = +X (east), 90 = +Y (north)
        self.speed, self.target_speed = 0.0, 2.0      # m/s
        self.rudder = 0.0
        self.z, self.pitch, self.roll = 0.0, 0.0, 0.0
        self.np = base.render.attach_new_node('robot')
        self.hull = robot_geom()
        self.hull.reparent_to(self.np)
        self.hull.set_two_sided(True)
        self.cam_mount = self.np.attach_new_node('cam_mount')
        self.cam_mount.set_pos(0, 1.66, cam_height)    # front of the camera pod on the bow mast (+Y is forward)
        self.cam_mount.set_p(-2.0)
        self.lens = PerspectiveLens()
        self.lens.set_fov(hfov, math.degrees(2 * math.atan(math.tan(math.radians(hfov) / 2) / aspect)))
        self.lens.set_near_far(0.3, 9000)
        self.hfov, self.aspect = hfov, aspect
        self.waypoints, self.wp_index, self.autopilot = [], 0, True
        # control source: 'route' (built-in scripted waypoint autopilot) or 'ros' (/cmd_vel from the ROS 2 planner)
        self.mode = 'route'
        self.cmd, self.cmd_t, self.cmd_timeout = None, -1e9, 1.0
        self.yaw_rate, self.cmd_stale = 0.0, True
        self.max_yaw_rate = 0.35        # rad/s, like the scripted autopilot

    def set_route(self, waypoints, speed=2.0, loop=True):
        self.waypoints, self.wp_index, self.target_speed, self.loop = list(waypoints), 0, speed, loop

    def update(self, t, dt, keys):
        heading0 = self.heading
        # steering: keyboard overrides the autopilot / ROS while a key is pressed (safety pilot)
        manual = any(keys.get(k) for k in ('w', 's', 'a', 'd'))
        if manual and self.mode == 'route':
            self.autopilot = False
        if self.mode == 'ros' and not manual:
            # low-level controller: track the commanded speed and yaw rate with first-order lags; watchdog stop
            self.cmd_stale = self.cmd is None or t - self.cmd_t > self.cmd_timeout
            v, w = (0.0, 0.0) if self.cmd_stale else self.cmd
            v = max(-0.5, min(6.0, v))
            w = max(-self.max_yaw_rate, min(self.max_yaw_rate, w))
            self.speed += (v - self.speed) * min(1, dt * 0.6)
            self.yaw_rate += (w - self.yaw_rate) * min(1, dt / 0.8)
            self.heading += self.yaw_rate * dt
            self.x += math.cos(self.heading) * self.speed * dt
            self.y += math.sin(self.heading) * self.speed * dt
            self._ride(t, dt)
            return
        if self.autopilot and self.waypoints and not manual:
            wx, wy = self.waypoints[self.wp_index]
            if math.hypot(wx - self.x, wy - self.y) < 15:
                self.wp_index += 1
                if self.wp_index >= len(self.waypoints):
                    self.wp_index = 0 if self.loop else len(self.waypoints) - 1
            want = math.atan2(wy - self.y, wx - self.x)
            err = (want - self.heading + math.pi) % (2 * math.pi) - math.pi
            self.rudder = max(-1, min(1, err * 1.5))
            target = self.target_speed
        else:
            self.rudder = (1 if keys.get('a') else 0) - (1 if keys.get('d') else 0)
            target = self.target_speed * ((1 if keys.get('w') else 0) - 0.5 * (1 if keys.get('s') else 0)) if manual else self.speed * 0.98
        self.speed += (target - self.speed) * min(1, dt * 0.6)
        self.heading += self.rudder * 0.35 * dt * (0.3 + min(1.0, abs(self.speed) / 2))
        self.x += math.cos(self.heading) * self.speed * dt
        self.y += math.sin(self.heading) * self.speed * dt
        self.yaw_rate = (self.heading - heading0) / max(dt, 1e-6)
        self._ride(t, dt)

    def _ride(self, t, dt):
        """Heave, pitch and roll from the wave heights under the bow, stern and both sides."""
        sea = self.env.sea
        ch, sh = math.cos(self.heading), math.sin(self.heading)
        f = lambda dl, ds: sea.height(self.x + ch * dl - sh * ds, self.y + sh * dl + ch * ds, t)
        bow, stern, port, stbd = f(1.8, 0), f(-1.8, 0), f(0, 0.8), f(0, -0.8)
        z = (bow + stern + port + stbd) / 4
        pitch = math.degrees(math.atan2(bow - stern, 3.6))
        roll = math.degrees(math.atan2(port - stbd, 1.6))
        k = min(1.0, dt * 2.5)
        self.z += (z - self.z) * k
        self.pitch += (pitch - self.pitch) * k
        self.roll += (roll - self.roll) * k
        self.np.set_pos(self.x, self.y, self.z)
        self.np.set_hpr(math.degrees(self.heading) - 90, self.pitch, self.roll)

    def cam_pos(self):
        return self.cam_mount.get_pos(self.base.render)
