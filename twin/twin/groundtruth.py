"""Exact ground truth from the 3D scene: object boxes, horizon line, sea state."""
import math

from panda3d.core import LPoint2f, LPoint3f


def project(cam_np, lens, render, p, w, h):
    """World point -> pixel (x, y) in a w x h frame, or None if behind the camera."""
    pc = cam_np.get_relative_point(render, LPoint3f(p))
    if pc.y <= 0.1:
        return None
    film = LPoint2f()
    lens.project(pc, film)       # returns False outside the frustum, but the film point is still valid
    return ((film.x + 1) * 0.5 * w, (1 - film.y) * 0.5 * h)


def object_boxes(objects, cam_np, lens, render, w, h, min_px=6, max_dist=2500.0):
    """List of dicts: cls, name, box (x1,y1,x2,y2) clipped to the frame, distance, truncated flag."""
    cam = cam_np.get_pos(render)
    out = []
    for o in objects:
        dist = math.hypot(o.x - cam.x, o.y - cam.y)
        if dist > max_dist:
            continue
        pts = [project(cam_np, lens, render, c, w, h) for c in o.corners_world(cam)]
        if any(p is None for p in pts):
            continue
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if cx2 - cx1 < 1 or cy2 - cy1 < 1:
            continue
        visible_frac = (cx2 - cx1) * (cy2 - cy1) / max(1e-6, (x2 - x1) * (y2 - y1))
        if min(cx2 - cx1, cy2 - cy1) < min_px or visible_frac < 0.4:
            continue
        out.append({'cls': o.cls, 'name': o.name, 'box': [cx1, cy1, cx2, cy2], 'dist': dist,
                    'truncated': visible_frac < 0.999})
    return out


def horizon_line(cam_np, lens, render, w, h):
    """Image line of the far sea horizon: (y at x=0, y at x=w-1), or None if the horizon is out of view."""
    cam = cam_np.get_pos(render)
    fwd = render.get_relative_vector(cam_np, (0, 1, 0))
    yaw = math.atan2(fwd.y, fwd.x)
    pts = []
    for da in (-0.25, 0.25):
        a = yaw + da
        p = project(cam_np, lens, render, (cam.x + 1e6 * math.cos(a), cam.y + 1e6 * math.sin(a), 0.0), w, h)
        if p is not None:
            pts.append(p)
    if len(pts) < 2 or abs(pts[1][0] - pts[0][0]) < 1e-3:
        return None
    (xa, ya), (xb, yb) = pts
    slope = (yb - ya) / (xb - xa)
    return (ya - slope * xa, ya + slope * (w - 1 - xa))
