"""Cut real objects out of the detector's TRAINING images to use as sprites in the digital twin.

For every class, boxes that are large enough are cropped with a margin and segmented with GrabCut
(initialised with the box), so the object keeps its real appearance but loses its background.
Only the train split is used, so the twin never shows test-set objects.

  python twin/build_sprites.py --data releases/maritime6_demo_d2 --out twin/assets/sprites --per-class 40

Writes <out>/<class>/<n>.png (RGBA) and <out>/sprites.json with, per sprite, the tight alpha box
(used for exact ground-truth boxes in the twin) and the aspect ratio.
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

NAMES = ['powered_vessel', 'sailboat', 'small_craft', 'navigation_marker', 'person_in_water', 'other_obstacle']


def grabcut_sprite(img, box, margin=0.15, iters=4):
    """img BGR, box (x1,y1,x2,y2) in pixels -> RGBA crop with soft alpha, or None if segmentation fails."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    mx, my = int(bw * margin) + 2, int(bh * margin) + 2
    cx1, cy1, cx2, cy2 = max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)
    crop = img[cy1:cy2, cx1:cx2].copy()
    if crop.shape[0] < 24 or crop.shape[1] < 24:
        return None
    mask = np.zeros(crop.shape[:2], np.uint8)
    rect = (x1 - cx1, y1 - cy1, max(1, bw), max(1, bh))
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(crop, mask, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    # keep the largest connected blob, close small holes, feather the edge
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fg = np.where(lab == big, 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    frac = fg[rect[1]:rect[1] + rect[3], rect[0]:rect[0] + rect[2]].mean() / 255
    if not 0.12 <= frac <= 0.97:
        return None
    alpha = cv2.GaussianBlur(fg, (5, 5), 0)
    rgba = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = alpha
    ys, xs = np.nonzero(alpha > 128)
    if len(xs) == 0:
        return None
    tight = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    rgba = rgba[tight[1]:tight[3], tight[0]:tight[2]]
    return rgba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=Path('releases/maritime6_demo_d2'))
    ap.add_argument('--out', type=Path, default=Path('twin/assets/sprites'))
    ap.add_argument('--per-class', type=int, default=40)
    ap.add_argument('--min-px', type=int, default=48, help='minimum box side in pixels')
    a = ap.parse_args()
    rng = random.Random(0)
    cands = {c: [] for c in range(len(NAMES))}
    for lf in sorted((a.data / 'labels' / 'train').glob('*.txt')):
        for line in open(lf):
            p = line.split()
            if len(p) >= 5:
                cands[int(p[0])].append((lf.stem, *map(float, p[1:5])))
    images = {p.stem: p for p in (a.data / 'images' / 'train').iterdir()}
    meta = []
    for c, name in enumerate(NAMES):
        rng.shuffle(cands[c])
        out = a.out / name
        out.mkdir(parents=True, exist_ok=True)
        kept = 0
        for stem, xc, yc, bw, bh in cands[c]:
            if kept >= a.per_class:
                break
            if stem not in images:
                continue
            img = cv2.imread(str(images[stem]))
            if img is None:
                continue
            H, W = img.shape[:2]
            x1, y1 = int((xc - bw / 2) * W), int((yc - bh / 2) * H)
            x2, y2 = int((xc + bw / 2) * W), int((yc + bh / 2) * H)
            if min(x2 - x1, y2 - y1) < a.min_px:
                continue
            spr = grabcut_sprite(img, (x1, y1, x2, y2))
            if spr is None:
                continue
            fn = out / f'{kept:03d}.png'
            cv2.imwrite(str(fn), spr)
            meta.append({'class': c, 'name': name, 'file': f'{name}/{fn.name}',
                         'w': int(spr.shape[1]), 'h': int(spr.shape[0]), 'source': stem})
            kept += 1
        print(f'{name:18s} {kept} sprites', flush=True)
    json.dump({'names': NAMES, 'sprites': meta}, open(a.out / 'sprites.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
