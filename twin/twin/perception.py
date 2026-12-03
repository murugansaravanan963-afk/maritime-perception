"""Perception core shared by the laptop (ONNX) and the Raspberry Pi (Hailo-8L, optional FPGA).

process(frame_bgr) runs the four networks on one camera frame and returns plain Python data:
  detections (frame pixels, after the horizon gate), horizon line, water mask (small), sea state, timings.
The post-processing is the same code that was validated on the Pi: maritime_post.decode for the detector
(or the FPGA via Mode B), scene_common for the water mask, horizon line, sea-state patch and gate.
"""
import time

import cv2
import numpy as np

from . import maritime_post as mp
from . import scene_common as sc

SEA_GROUP = ['calm', 'calm', 'moderate', 'moderate', 'rough', 'rough', 'rough', 'rough']


def horizon_agreement(mask, line, tol=30):
    water = mask == 1
    cols = np.nonzero(water.any(0))[0]
    if len(cols) < sc.W * 0.2:
        return 0.0
    top = water[:, cols].argmax(0)
    y_left, y_right = line
    pred = y_left + (y_right - y_left) * cols / (sc.W - 1)
    return float((np.abs(top - pred) <= tol).mean())


def compare_boxes(b1, s1, c1, b2, s2, c2, iou_thr=0.9):
    """Agreement of two detection sets on the same frame (CPU vs FPGA post-processing), in letterbox pixels.
    Greedy one-to-one matching by IoU within the same class."""
    b1, b2 = np.asarray(b1, np.float32).reshape(-1, 4), np.asarray(b2, np.float32).reshape(-1, 4)
    c1, c2 = np.asarray(c1).reshape(-1), np.asarray(c2).reshape(-1)
    s1, s2 = np.asarray(s1, np.float32).reshape(-1), np.asarray(s2, np.float32).reshape(-1)
    used, ious, dscore, dpx = set(), [], [], []
    for i in np.argsort(-s1):
        best, bj = 0.0, -1
        for j in range(len(b2)):
            if j in used or c2[j] != c1[i]:
                continue
            ix = max(0.0, min(b1[i, 2], b2[j, 2]) - max(b1[i, 0], b2[j, 0]))
            iy = max(0.0, min(b1[i, 3], b2[j, 3]) - max(b1[i, 1], b2[j, 1]))
            inter = ix * iy
            u = (b1[i, 2] - b1[i, 0]) * (b1[i, 3] - b1[i, 1]) + (b2[j, 2] - b2[j, 0]) * (b2[j, 3] - b2[j, 1]) - inter
            v = inter / u if u > 0 else 0.0
            if v > best:
                best, bj = v, j
        if bj >= 0 and best >= iou_thr:
            used.add(bj)
            ious.append(best)
            dscore.append(abs(float(s1[i]) - float(s2[bj])))
            dpx.append(float(np.abs(b1[i] - b2[bj]).max()))
    m = len(ious)
    return {'n_cpu': int(len(b1)), 'n_fpga': int(len(b2)), 'matched': m,
            'identical_set': bool(m == len(b1) == len(b2)),
            'mean_iou': float(np.mean(ious)) if m else None, 'max_box_diff_px': float(max(dpx)) if m else None,
            'max_score_diff': float(max(dscore)) if m else None}


class Perception:
    """runners: object with det(rgb960) -> (bbox (N,64) float, score (N,6) float, bq uint8|None, sq uint8|None),
    water(rgb640x384) -> logits, horizon(rgb640x384) -> (2,), seastate(rgb224) -> (8,).
    fpga: optional callable(bq_uint8, sq_uint8) -> (boxes xyxy in 960 letterbox px, scores 0-1, classes, info)."""

    def __init__(self, runners, fpga=None, conf=0.25, iou=0.45, gate=True, gate_margin=20.0, mirror_sea=True, post=None):
        self.r, self.fpga = runners, fpga
        self.conf, self.iou, self.gate, self.gate_margin, self.mirror_sea = conf, iou, gate, gate_margin, mirror_sea
        # detector post-processing: 'cpu' (decode + NMS in Python), 'fpga' (DE10-Lite over SPI), or 'both'
        # (A/B on the same detector output: both run, the FPGA result is used, the two are compared)
        self.post = post or ('fpga' if fpga is not None else 'cpu')

    def process(self, frame_bgr):
        t = {}
        h, w = frame_bgr.shape[:2]
        t0 = time.perf_counter()
        rgb, r, pad = sc.letterbox(frame_bgr)
        mask = sc.water_mask(self.r.water(rgb))
        t1 = time.perf_counter(); t['water'] = (t1 - t0) * 1e3
        line, y_at = sc.horizon_line(self.r.horizon(rgb), r, pad)
        agree = horizon_agreement(mask, line)
        t2 = time.perf_counter(); t['horizon'] = (t2 - t1) * 1e3
        patch, patch_xy, frac = sc.sea_patch(frame_bgr, mask, r, pad, y_at)
        sea = None
        if patch is not None:
            z = np.asarray(self.r.seastate(patch), np.float32).reshape(-1)[:8]
            if self.mirror_sea:
                z = (z + np.asarray(self.r.seastate(np.ascontiguousarray(patch[:, ::-1])), np.float32).reshape(-1)[:8]) / 2
            probs, level = sc.sea_state(z)
            sea = {'probs': [float(p) for p in probs], 'beaufort': level,
                   'category': sc.SEA_CLASSES[int(np.argmax(probs))], 'patch': list(patch_xy)}
        t3 = time.perf_counter(); t['seastate'] = (t3 - t2) * 1e3
        drgb, dr, dpad = mp.letterbox(frame_bgr)
        bbox, score, bq, sq = self.r.det(drgb)
        t4 = time.perf_counter(); t['detector'] = (t4 - t3) * 1e3
        fpga_info, compare = None, None
        post = self.post if self.fpga is not None and bq is not None else 'cpu'
        if post in ('cpu', 'both'):
            tc = time.perf_counter()
            bc, scc, ccc = mp.decode(bbox, score, self.conf, self.iou)
            t['post_cpu'] = (time.perf_counter() - tc) * 1e3
            b, s, c = bc, scc, ccc
        if post in ('fpga', 'both'):
            tf = time.perf_counter()
            b, s, c, fpga_info = self.fpga(bq, sq)
            t['post_fpga'] = (time.perf_counter() - tf) * 1e3
        if post == 'both':
            compare = compare_boxes(bc, scc, ccc, b, s, c)
        b = mp.unletterbox(np.asarray(b, np.float32).reshape(-1, 4), dr, dpad, w, h)
        gate_on = self.gate and agree >= 0.5
        keep = sc.gate_detections(b, y_at, self.gate_margin) if gate_on else np.ones(len(b), bool)
        t5 = time.perf_counter(); t['post'] = (t5 - t4) * 1e3; t['total'] = (t5 - t0) * 1e3
        dets = [{'cls': int(ci), 'name': mp.NAMES[int(ci)], 'score': float(si), 'box': [float(v) for v in bi],
                 'kept': bool(k)} for bi, si, ci, k in zip(b, s, c, keep)]
        small = cv2.resize(mask, (160, 96), interpolation=cv2.INTER_NEAREST)
        return {'detections': dets,
                'horizon': {'y_left': float(y_at(0)), 'y_right': float(y_at(w - 1)), 'agreement': agree, 'gate_on': gate_on},
                'sea': sea, 'water_mask': small, 'mask_box': [pad[0], pad[1], r], 'timing_ms': t,
                'fpga': fpga_info, 'frame_size': [w, h], 'post_mode': post, 'compare': compare}
