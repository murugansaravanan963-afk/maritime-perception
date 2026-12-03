"""Live scoring of perception results against the twin's exact ground truth."""
import json
from collections import defaultdict

from .maritime_post import NAMES        # (not .objects: that would load Panda3D)

SEA_GROUP = {1: 'calm', 2: 'calm', 3: 'moderate', 4: 'moderate', 5: 'rough', 6: 'rough', 7: 'rough', 8: 'rough'}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match(gts, dets, thr=0.5):
    """Greedy same-class matching by score. Returns (tp list of (gt, det)), fp dets, fn gts."""
    dets = sorted([d for d in dets if d['kept']], key=lambda d: -d['score'])
    used, tp, fp = set(), [], []
    for d in dets:
        best, bi = 0.0, None
        for i, g in enumerate(gts):
            if i in used or g['cls'] != d['cls']:
                continue
            v = iou(g['box'], d['box'])
            if v > best:
                best, bi = v, i
        if bi is not None and best >= thr:
            used.add(bi); tp.append((gts[bi], d))
        else:
            fp.append(d)
    fn = [g for i, g in enumerate(gts) if i not in used]
    return tp, fp, fn


class Scoreboard:
    def __init__(self):
        self.reset()

    def reset(self):
        self.tp, self.fp, self.fn = defaultdict(int), defaultdict(int), defaultdict(int)
        self.frames = 0
        self.horizon_err = []
        self.sea_ok = self.sea_n = 0
        self.latency = []
        self.gated_true = 0          # detections the horizon gate removed although they matched a real object

    def add(self, gts, res, horizon_gt, beaufort):
        self.frames += 1
        tp, fp, fn = match(gts, res['detections'])
        for g, _ in tp:
            self.tp[g['cls']] += 1
        for d in fp:
            self.fp[d['cls']] += 1
        for g in fn:
            self.fn[g['cls']] += 1
        dropped = [d for d in res['detections'] if not d['kept']]
        if dropped:
            t2, _, _ = match(gts, [dict(d, kept=True) for d in dropped])
            self.gated_true += len(t2)
        h = res.get('horizon')
        if horizon_gt is not None and h is not None and res['horizon'].get('agreement', 0) >= 0.5:
            self.horizon_err.append((abs(h['y_left'] - horizon_gt[0]) + abs(h['y_right'] - horizon_gt[1])) / 2)
        if res.get('sea'):
            self.sea_n += 1
            self.sea_ok += res['sea']['category'] == SEA_GROUP[beaufort]
        if 'latency_ms' in res:
            self.latency.append(res['latency_ms'])

    def summary(self):
        per = {}
        for c, n in enumerate(NAMES):
            tp, fp, fn = self.tp[c], self.fp[c], self.fn[c]
            per[n] = {'tp': tp, 'fp': fp, 'fn': fn,
                      'recall': tp / (tp + fn) if tp + fn else None,
                      'precision': tp / (tp + fp) if tp + fp else None}
        TP, FP, FN = sum(self.tp.values()), sum(self.fp.values()), sum(self.fn.values())
        lat = sorted(self.latency)
        return {'frames': self.frames, 'recall': TP / (TP + FN) if TP + FN else None,
                'precision': TP / (TP + FP) if TP + FP else None, 'per_class': per,
                'horizon_error_px': sum(self.horizon_err) / len(self.horizon_err) if self.horizon_err else None,
                'sea_state_accuracy': self.sea_ok / self.sea_n if self.sea_n else None,
                'latency_ms_median': lat[len(lat) // 2] if lat else None,
                'true_objects_removed_by_gate': self.gated_true}

    def save(self, path, extra=None):
        json.dump(dict(self.summary(), **(extra or {})), open(path, 'w'), indent=1)
