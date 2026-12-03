"""Route following and collision avoidance for a small unmanned surface vessel (USV).

1. Line-of-sight (LOS) guidance (Fossen): follow the straight segments between route waypoints; the desired
   course points at a spot `lookahead` metres ahead on the segment, so the cross-track error decays smoothly.
2. Velocity-obstacle collision avoidance (Fiorini & Shiller 1998; for USVs with COLREGs: Kuwata et al. 2014):
   candidate velocities (course offsets around the LOS course x speed factors) are scored by how close they
   bring the boat to every tracked obstacle (closest point of approach, CPA, within a time horizon), how far
   they deviate from the route, how much they slow down, and whether they break the COLREGs rules:
     Rule 14 head-on        both turn to starboard
     Rule 15 crossing       the vessel that has the other on its starboard side gives way (we turn to starboard)
     Rule 13 overtaking     the overtaking vessel keeps clear
     Rule 17 stand-on       hold course and speed, but avoid when the give-way vessel does not act
   Safety radii depend on the class: a person in the water and large vessels get the largest margins.
3. Heading controller: proportional yaw-rate command with saturation, slower when the heading error is large.
The output is a geometry_msgs/Twist (forward speed, yaw rate) for the boat's low-level controller.
"""
import math
from dataclasses import dataclass

from .geometry import wrap

VESSELS = {'powered_vessel', 'sailboat', 'small_craft'}
STATIC_SPEED = 0.7        # m/s: slower tracks are treated as static (velocity noise of far tracks)
MARGIN = {'person_in_water': 20.0, 'other_obstacle': 10.0, 'navigation_marker': 10.0, 'small_craft': 20.0,
          'sailboat': 30.0, 'powered_vessel': 40.0}


class LOSGuidance:
    def __init__(self, lookahead=25.0, accept_radius=15.0, loop=True):
        self.lookahead, self.accept, self.loop = lookahead, accept_radius, loop
        self.route, self.i, self.start = [], 0, None

    def set_route(self, pts, x=None, y=None):
        pts = [tuple(p) for p in pts]
        if pts != self.route:
            self.route, self.i = pts, 0
            self.start = (x, y) if x is not None else None

    def step(self, x, y):
        """-> (desired course rad, waypoint index, cross-track error m) or None without a route."""
        if not self.route:
            return None
        if self.start is None:
            self.start = (x, y)
        for _ in range(len(self.route)):
            a = self.start if self.i == 0 else self.route[self.i - 1]
            b = self.route[self.i]
            sx, sy = b[0] - a[0], b[1] - a[1]
            L = math.hypot(sx, sy) or 1e-6
            along = ((x - a[0]) * sx + (y - a[1]) * sy) / L
            if math.hypot(b[0] - x, b[1] - y) < self.accept or along > L:
                if self.i + 1 < len(self.route):
                    self.i += 1
                    continue
                if self.loop:
                    self.start, self.i = b, 0
                    continue
            break
        path = math.atan2(sy, sx)
        e = (-(x - a[0]) * sy + (y - a[1]) * sx) / L            # cross-track error, positive = left of the path
        return wrap(path - math.atan2(e, self.lookahead)), self.i, e


@dataclass
class Obstacle:
    id: int
    cls: str
    x: float
    y: float
    vx: float
    vy: float
    radius: float


@dataclass
class Decision:
    heading: float
    speed: float
    mode: str
    critical_id: int = -1
    critical_class: str = ''
    cpa: float = float('inf')
    tcpa: float = float('inf')
    situation: str = 'none'


def classify(o, x, y, psi, u):
    """COLREGs situation of obstacle o seen from own ship at (x, y), heading psi, speed u."""
    sp = math.hypot(o.vx, o.vy)
    if o.cls not in VESSELS or sp < STATIC_SPEED:
        return 'static' if sp < STATIC_SPEED else 'none'
    beta = wrap(math.atan2(o.y - y, o.x - x) - psi)          # relative bearing, + = port side
    dcourse = wrap(math.atan2(o.vy, o.vx) - psi)
    if abs(beta) < math.radians(15) and abs(dcourse) > math.radians(160):
        return 'head_on'
    if abs(dcourse) < math.radians(30) and abs(beta) < math.radians(67.5) and sp < u:
        return 'overtaking'
    if -math.radians(112.5) < beta < -math.radians(5):
        return 'crossing_give_way'
    if math.radians(5) < beta < math.radians(112.5):
        return 'crossing_stand_on'
    return 'none'


class VOPlanner:
    def __init__(self, own_radius=2.5, horizon=90.0, margins=None, span_deg=100, step_deg=5,
                 speed_factors=(1.0, 0.6, 0.3, 0.0), w_heading=1.0, w_speed=2.0, w_risk=12.0, w_colreg=3.0,
                 w_change=1.2, w_side=2.0, person_slow_radius=60.0):
        self.own_radius, self.horizon = own_radius, horizon
        self.margins = dict(MARGIN, **(margins or {}))
        self.offsets = [math.radians(d) for d in range(-span_deg, span_deg + 1, step_deg)]
        self.span = math.radians(span_deg)
        self.speed_factors = speed_factors
        self.w = dict(heading=w_heading, speed=w_speed, risk=w_risk, colreg=w_colreg, change=w_change, side=w_side)
        self.side = {}            # obstacle id -> side we committed to pass it on (+1 port / -1 starboard)
        self.person_slow = person_slow_radius
        self.prev = None

    def _risk(self, o, x, y, vx, vy):
        """Collision risk of own velocity (vx, vy) against obstacle o: 0 = safe, larger = sooner and deeper."""
        R = self.own_radius + o.radius + self.margins.get(o.cls, 15.0)
        px, py = o.x - x, o.y - y
        rvx, rvy = o.vx - vx, o.vy - vy
        d0 = math.hypot(px, py)
        vv = rvx * rvx + rvy * rvy
        closing = -(px * rvx + py * rvy)                         # > 0 when the distance shrinks
        tc = 0.0 if vv < 1e-9 else max(0.0, min(self.horizon, closing / vv))
        dc = math.hypot(px + rvx * tc, py + rvy * tc)
        if d0 < R:                                               # inside the safety circle: never close in further
            return (2.0 + (R - d0) / R if closing > 1e-3 else 0.0), dc, tc
        if dc >= R:
            return 0.0, dc, tc
        return (1.0 - tc / self.horizon) * (1.0 + (R - dc) / R), dc, tc

    def _side(self, o, x, y, vx, vy):
        """+1 if the obstacle stays on our port (left) side along velocity (vx, vy), -1 starboard, 0 if stopped."""
        if vx * vx + vy * vy < 1e-6:
            return 0
        return 1 if (vx * (o.y - y) - vy * (o.x - x)) > 0 else -1

    def _near(self, o, x, y):
        return math.hypot(o.x - x, o.y - y) < 4 * (self.own_radius + o.radius + self.margins.get(o.cls, 15.0))

    def decide(self, x, y, psi, u_nom, chi_d, obstacles):
        if self.prev is None:
            self.prev = chi_d
        obstacles = [o if math.hypot(o.vx, o.vy) >= STATIC_SPEED else Obstacle(o.id, o.cls, o.x, o.y, 0.0, 0.0, o.radius)
                     for o in obstacles]
        ids = {o.id for o in obstacles}
        self.side = {k: v for k, v in self.side.items() if k in ids}
        # slow down near a person in the water (prudent seamanship, and less wash)
        for o in obstacles:
            if o.cls == 'person_in_water':
                d = math.hypot(o.x - x, o.y - y)
                u_nom = min(u_nom, u_nom * max(0.4, min(1.0, d / self.person_slow)))
        sit = {o.id: classify(o, x, y, psi, u_nom) for o in obstacles}
        # COLREGs only matter for vessels that are a risk on the planned (LOS) velocity
        at_risk = {o.id for o in obstacles
                   if self._risk(o, x, y, u_nom * math.cos(chi_d), u_nom * math.sin(chi_d))[0] > 0}
        best = None
        for off in self.offsets:
            chi = wrap(chi_d + off)
            turn_port = wrap(chi - psi) > math.radians(3)
            for f in self.speed_factors:
                u = u_nom * f
                vx, vy = u * math.cos(chi), u * math.sin(chi)
                risk, pen, pen_side = 0.0, 0.0, False
                worst, nearest = None, (None, float('inf'), float('inf'))
                for o in obstacles:
                    r, dc, tc = self._risk(o, x, y, vx, vy)
                    if r > risk:
                        risk, worst = r, (o, dc, tc)
                    if dc < nearest[1]:
                        nearest = (o, dc, tc)
                    s = sit[o.id]
                    if o.id in at_risk and s in ('head_on', 'crossing_give_way') and turn_port:
                        pen = 1.0                               # Rules 14/15: alter course to starboard
                    if o.id in at_risk and s == 'crossing_stand_on' and r == 0.0 and (abs(off) > 0 or f < 1.0):
                        pen = max(pen, 0.3)                     # Rule 17: stand on while it is safe to do so
                    sd = self.side.get(o.id)
                    if sd and self._near(o, x, y) and self._side(o, x, y, vx, vy) == -sd:
                        pen_side = True                         # keep passing on the side we chose (no weaving)
                cost = (self.w['heading'] * abs(off) / self.span + self.w['speed'] * (1.0 - f)
                        + self.w['risk'] * risk + self.w['colreg'] * pen
                        + self.w['change'] * abs(wrap(chi - self.prev)) / math.pi
                        + (self.w['side'] if pen_side else 0.0))
                crit, cpa, tcpa = worst if worst is not None else nearest
                if best is None or cost < best[0]:
                    best = (cost, chi, u, off, f, crit, cpa, tcpa, risk)
        cost, chi, u, off, f, crit, cpa, tcpa, risk = best
        self.prev = chi
        vx, vy = u * math.cos(chi), u * math.sin(chi)
        for o in obstacles:                     # commit to a passing side for obstacles we are dealing with
            if o.id in at_risk and self._near(o, x, y) and o.id not in self.side:
                sd = self._side(o, x, y, vx, vy)
                if sd:
                    self.side[o.id] = sd
            ahead = (o.x - x) * math.cos(psi) + (o.y - y) * math.sin(psi) > 0
            if o.id in self.side and not ahead and not self._near(o, x, y):
                del self.side[o.id]
        mode = 'TRANSIT' if abs(off) < 1e-6 and f == 1.0 else ('STOP' if u == 0.0 else 'AVOID')
        return Decision(chi, u, mode, crit.id if crit else -1, crit.cls if crit else '', cpa, tcpa,
                        sit.get(crit.id, 'none') if crit else 'none')


def heading_control(chi_cmd, psi, u_cmd, k_p=0.8, max_yaw_rate=0.35):
    """-> (forward speed m/s, yaw rate rad/s): P control on the heading error, slower while turning hard."""
    err = wrap(chi_cmd - psi)
    r = max(-max_yaw_rate, min(max_yaw_rate, k_p * err))
    return u_cmd * max(0.3, math.cos(err)) if abs(err) < math.pi / 2 else u_cmd * 0.3, r
