"""Unit tests of the ROS-free core: ranging, tracking, guidance and collision avoidance.
Run:  python -m pytest test/   (or colcon test --packages-select maritime_autonomy)"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from maritime_autonomy.geometry import Measurement, pixel_ray, range_detection, wrap          # noqa: E402
from maritime_autonomy.planner import LOSGuidance, Obstacle, VOPlanner, classify, heading_control  # noqa: E402
from maritime_autonomy.tracker import Tracker                                                   # noqa: E402

K = (914.0, 914.0, 640.0, 360.0)            # 1280x720, 70 deg horizontal field of view


def camera_pose(h=2.2, yaw=math.pi / 2, pitch=0.0):
    """Optical frame (x right, y down, z forward) looking along yaw (ENU), tilted down by pitch."""
    f = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), -math.sin(pitch)])
    r = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    d = np.cross(f, r)
    return np.column_stack([r, d, f]), np.array([0.0, 0.0, h])


def project(R, t, p):
    pc = R.T @ (np.asarray(p, float) - t)
    return K[0] * pc[0] / pc[2] + K[2], K[1] * pc[1] / pc[2] + K[3]


def test_ranging_recovers_position_and_width():
    R, t = camera_pose(pitch=math.radians(2))
    for x, y, w in ((5.0, 80.0, 6.0), (-20.0, 200.0, 10.0), (0.0, 30.0, 1.0)):
        ul, v = project(R, t, (x - w / 2, y, 0))
        ur, _ = project(R, t, (x + w / 2, y, 0))
        m = range_detection((ul, v - 40, ur, v), K, R, t, 'small_craft', 2, 0.9)
        assert m is not None
        assert abs(m.x - x) < 0.05 and abs(m.y - y) < 0.05
        assert abs(m.width - w) < 0.05
        sr = math.sqrt(m.cov[1, 1])
        assert sr > 0.3                       # uncertainty is reported


def test_ranging_rejects_sky():
    R, t = camera_pose()
    assert range_detection((600, 100, 680, 300), K, R, t) is None   # box bottom above the horizon


def test_tracker_estimates_velocity():
    trk = Tracker()
    for k in range(30):
        t = k * 0.5
        trk.update(t, [Measurement('powered_vessel', 0, 0.8, 100 + 3.0 * t, 200 - 1.0 * t, 200, 1.0, 10, np.eye(2) * 4)])
    s = trk.snapshot(15.0)
    assert len(s) == 1 and s[0]['confirmed']
    assert abs(s[0]['vx'] - 3.0) < 0.4 and abs(s[0]['vy'] + 1.0) < 0.4


def test_tracker_keeps_two_objects_apart():
    trk = Tracker()
    for k in range(10):
        t = k * 0.5
        trk.update(t, [Measurement('person_in_water', 4, 0.6, 50, 60, 70, 1.0, 1, np.eye(2)),
                       Measurement('navigation_marker', 3, 0.7, 80, 60, 90, 1.0, 1, np.eye(2))])
    assert len(trk.snapshot(5.0)) == 2


def test_los_follows_route():
    g = LOSGuidance(lookahead=20, accept_radius=10, loop=False)
    g.set_route([(0, 100), (100, 100)], 0, 0)
    chi, i, e = g.step(5.0, 50.0)             # right of the northbound leg -> steer left (west of north)
    assert i == 0 and e < 0 and chi > math.pi / 2
    chi, i, e = g.step(0.0, 95.0)             # within the acceptance radius -> next leg (east)
    assert i == 1 and abs(chi) < 0.3


def test_static_obstacle_on_route_is_avoided():
    vo = VOPlanner()
    d0 = vo.decide(0, 0, math.pi / 2, 2.0, math.pi / 2, [])
    assert d0.mode == 'TRANSIT'
    vo = VOPlanner()
    d = vo.decide(0, 0, math.pi / 2, 2.0, math.pi / 2, [Obstacle(1, 'other_obstacle', 0, 60, 0, 0, 1.0)])
    assert d.mode in ('AVOID', 'STOP')
    vx, vy = d.speed * math.cos(d.heading), d.speed * math.sin(d.heading)
    tc = max(0.0, (60 * vy) / max(1e-9, vx * vx + vy * vy))
    cpa = math.hypot(-vx * tc, 60 - vy * tc)
    assert cpa >= 2.5 + 1.0 + 10.0 - 1e-6     # clears own radius + obstacle radius + margin


def test_head_on_turns_to_starboard():
    o = Obstacle(2, 'powered_vessel', 0, 400, 0, -4.0, 5.0)
    assert classify(o, 0, 0, math.pi / 2, 2.0) == 'head_on'
    d = VOPlanner().decide(0, 0, math.pi / 2, 2.0, math.pi / 2, [o])
    assert wrap(d.heading - math.pi / 2) < 0      # negative = clockwise = starboard


def test_crossing_from_starboard_gives_way_to_starboard():
    o = Obstacle(3, 'powered_vessel', 150, 150, -3.0, 0.0, 5.0)    # comes from the right (east), heading west
    assert classify(o, 0, 0, math.pi / 2, 3.0) == 'crossing_give_way'
    d = VOPlanner().decide(0, 0, math.pi / 2, 3.0, math.pi / 2, [o])
    assert d.mode in ('AVOID', 'STOP') and wrap(d.heading - math.pi / 2) <= 1e-6


def test_slows_near_person():
    d = VOPlanner().decide(0, 0, math.pi / 2, 2.0, math.pi / 2, [Obstacle(4, 'person_in_water', 40, 20, 0, 0, 0.5)])
    assert d.speed < 2.0


def test_heading_control_saturates():
    u, r = heading_control(math.pi / 2, 0.0, 2.0, 0.8, 0.35)
    assert abs(r - 0.35) < 1e-9 and 0 < u < 2.0
