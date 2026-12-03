"""Monocular ranging of objects on the sea surface.

A detected object floats on the water, so the bottom edge of its box is where it touches the sea. The ray
from the camera through that pixel, rotated into the map frame with the camera pose from tf (which already
contains the boat's pitch and roll on the waves), is intersected with the mean sea surface z = 0.
This is the flat-sea ranging used on small surface vessels; it needs only the camera intrinsics and pose.

Range uncertainty grows quickly with distance: at a shallow depression angle theta a pixel error moves the
hit point by r * dtheta / (sin(theta) cos(theta)), and an error in the camera height (waves, heave) scales
the range by dh / h. Both are propagated into a 2x2 covariance for the tracker.
"""
import math
from dataclasses import dataclass, field

import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def quat_to_rot(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_from_quat(x, y, z, w):
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def pixel_ray(u, v, fx, fy, cx, cy):
    """Unit ray in the camera optical frame (x right, y down, z forward)."""
    d = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    return d / np.linalg.norm(d)


def ray_to_water(origin, direction, water_z=0.0):
    """Intersection of a map-frame ray with the plane z = water_z, or None if the ray points at or above the horizon."""
    if direction[2] > -1e-6:
        return None
    t = (water_z - origin[2]) / direction[2]
    if t <= 0:
        return None
    return origin + t * direction


@dataclass
class Measurement:
    class_name: str
    class_id: int
    score: float
    x: float
    y: float
    range: float
    bearing: float
    width: float
    cov: np.ndarray = field(default_factory=lambda: np.eye(2))


def range_detection(box, K, R_map_cam, t_map_cam, class_name='', class_id=-1, score=1.0,
                    water_z=0.0, max_range=1500.0, sigma_px=2.0, sigma_height=0.15):
    """box: (x1, y1, x2, y2) in pixels. K: (fx, fy, cx, cy). R_map_cam, t_map_cam: camera optical frame pose in the map.
    Returns a Measurement, or None if the box bottom is at or above the horizon or beyond max_range."""
    fx, fy, cx, cy = K
    x1, y1, x2, y2 = box
    v = y2                                         # waterline of the object
    o = np.asarray(t_map_cam, float)
    R = np.asarray(R_map_cam, float)
    d = R @ pixel_ray((x1 + x2) / 2, v, fx, fy, cx, cy)
    p = ray_to_water(o, d, water_z)
    if p is None:
        return None
    dx, dy = p[0] - o[0], p[1] - o[1]
    rng = math.hypot(dx, dy)
    if rng > max_range or rng < 0.5:
        return None
    pl, pr = ray_to_water(o, R @ pixel_ray(x1, v, fx, fy, cx, cy), water_z), ray_to_water(o, R @ pixel_ray(x2, v, fx, fy, cx, cy), water_z)
    width = float(np.linalg.norm((pr - pl)[:2])) if pl is not None and pr is not None else 0.0
    bearing = math.atan2(dy, dx)
    h = max(0.2, o[2] - water_z)                   # camera height above the water
    theta = max(1e-4, -math.asin(max(-1.0, min(1.0, d[2]))))   # depression angle of the ray
    s_theta = sigma_px / fy
    s_range = math.hypot(rng * s_theta / max(1e-4, math.sin(theta) * math.cos(theta)), rng * sigma_height / h) + 0.3
    s_cross = rng * sigma_px / fx + 0.3
    c, s = math.cos(bearing), math.sin(bearing)
    Rb = np.array([[c, -s], [s, c]])
    cov = Rb @ np.diag([s_range ** 2, s_cross ** 2]) @ Rb.T
    return Measurement(class_name, class_id, float(score), float(p[0]), float(p[1]), rng, bearing, width, cov)
