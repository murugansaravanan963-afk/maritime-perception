"""Multi-object tracker for obstacles on the sea surface.

Each track is a constant-velocity Kalman filter with state [x, y, vx, vy] in the map frame. Measurements from
obstacle_ranger come with their own position covariance (large along the line of sight for far objects).
Association: Mahalanobis gating (chi-square, 2 dof) and the Hungarian algorithm on the gated distances, with
class consistency (vessel classes may swap with each other at a small penalty, as the detector sometimes does).
Track management: tentative until `confirm_hits` detections, deleted after `max_age` s without a detection.
"""
import itertools
import math

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:                     # greedy fallback
    linear_sum_assignment = None

VESSELS = {'powered_vessel', 'sailboat', 'small_craft'}
MIN_RADIUS = {'powered_vessel': 4.0, 'sailboat': 2.5, 'small_craft': 1.5, 'navigation_marker': 0.6,
              'person_in_water': 0.4, 'other_obstacle': 0.5}


class Track:
    _ids = itertools.count(1)

    def __init__(self, m, t, init_vel_std):
        self.id = next(self._ids)
        self.x = np.array([m.x, m.y, 0.0, 0.0])
        self.P = np.zeros((4, 4))
        self.P[:2, :2] = m.cov
        self.P[2:, 2:] = np.eye(2) * init_vel_std ** 2
        self.votes = {m.class_name: m.score}
        self.score_sum, self.hits = m.score, 1
        self.radius = max(m.width / 2, MIN_RADIUS.get(m.class_name, 0.5))
        self.t = self.first_t = self.last_hit = t
        self.confirmed = False
        self.range, self.bearing = m.range, m.bearing

    @property
    def class_name(self):
        return max(self.votes, key=self.votes.get)

    @property
    def score(self):
        return self.score_sum / self.hits


def _F(dt):
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    return F


def _Q(dt, accel_std):
    q = accel_std ** 2
    g = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * q
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = g
    Q[np.ix_([1, 3], [1, 3])] = g
    return Q


H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])


class Tracker:
    def __init__(self, accel_std=0.25, gate_chi2=13.8, confirm_hits=3, max_age=20.0, tentative_age=3.0,
                 init_vel_std=3.0, max_speed=15.0):
        self.accel_std, self.gate, self.confirm_hits = accel_std, gate_chi2, confirm_hits
        self.max_age, self.tentative_age, self.init_vel_std, self.max_speed = max_age, tentative_age, init_vel_std, max_speed
        self.tracks = []

    def _predict(self, tr, t):
        dt = t - tr.t
        if dt <= 0:
            return
        F = _F(dt)
        tr.x = F @ tr.x
        tr.P = F @ tr.P @ F.T + _Q(dt, self.accel_std)
        tr.t = t

    def update(self, t, measurements):
        for tr in self.tracks:
            self._predict(tr, t)
        n, m = len(self.tracks), len(measurements)
        BIG = 1e6
        cost = np.full((n, m), BIG)
        for i, tr in enumerate(self.tracks):
            for j, z in enumerate(measurements):
                same = z.class_name == tr.class_name
                if not same and not (z.class_name in VESSELS and tr.class_name in VESSELS):
                    continue
                S = H @ tr.P @ H.T + z.cov
                r = np.array([z.x, z.y]) - tr.x[:2]
                d2 = float(r @ np.linalg.solve(S, r))
                if d2 <= self.gate:
                    cost[i, j] = d2 + (0.0 if same else 2.0)
        pairs = []
        if n and m:
            if linear_sum_assignment is not None:
                rows, cols = linear_sum_assignment(cost)
                pairs = [(i, j) for i, j in zip(rows, cols) if cost[i, j] < BIG]
            else:
                used_i, used_j = set(), set()
                for c, i, j in sorted((cost[i, j], i, j) for i in range(n) for j in range(m) if cost[i, j] < BIG):
                    if i not in used_i and j not in used_j:
                        pairs.append((i, j)); used_i.add(i); used_j.add(j)
        matched_m = set()
        for i, j in pairs:
            tr, z = self.tracks[i], measurements[j]
            S = H @ tr.P @ H.T + z.cov
            Kg = tr.P @ H.T @ np.linalg.inv(S)
            tr.x = tr.x + Kg @ (np.array([z.x, z.y]) - tr.x[:2])
            tr.P = (np.eye(4) - Kg @ H) @ tr.P
            sp = math.hypot(tr.x[2], tr.x[3])
            if sp > self.max_speed:                    # physically implausible: clamp
                tr.x[2:] *= self.max_speed / sp
            tr.votes[z.class_name] = tr.votes.get(z.class_name, 0.0) + z.score
            tr.score_sum += z.score
            tr.hits += 1
            tr.last_hit = t
            tr.range, tr.bearing = z.range, z.bearing
            r_new = max(z.width / 2, MIN_RADIUS.get(tr.class_name, 0.5))
            tr.radius = 0.7 * tr.radius + 0.3 * r_new
            if tr.hits >= self.confirm_hits:
                tr.confirmed = True
            matched_m.add(j)
        for j, z in enumerate(measurements):
            if j not in matched_m:
                self.tracks.append(Track(z, t, self.init_vel_std))
        self.tracks = [tr for tr in self.tracks
                       if t - tr.last_hit <= (self.max_age if tr.confirmed else self.tentative_age)]

    def snapshot(self, t):
        """Tracks predicted to time t (the filter state itself is not changed)."""
        out = []
        for tr in self.tracks:
            dt = max(0.0, t - tr.t)
            F = _F(dt)
            x = F @ tr.x
            P = F @ tr.P @ F.T + _Q(dt, self.accel_std)
            out.append(dict(id=tr.id, class_name=tr.class_name, score=tr.score, x=x[0], y=x[1], vx=x[2], vy=x[3],
                            radius=tr.radius, cov=P[:2, :2], hits=tr.hits, confirmed=tr.confirmed,
                            range=tr.range, bearing=tr.bearing, age=t - tr.last_hit))
        return out
