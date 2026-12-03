"""Hardware-in-the-loop benchmark: Raspberry Pi CPU vs Raspberry Pi + DE10-Lite FPGA on the same simulator frames.

Step 1, make a fixed frame set from the digital twin (laptop, once):
    python twin/benchmark_hil.py make-frames --out bench/frames
Step 2, start the Pi server WITH the FPGA (it can then do CPU, FPGA or both per frame):
    python3 ~/twin/pi/twin_pi_server.py --models ~/scene_models --det-hef ~/maritime6_pi/maritime6_960.hef --fpga ...
Step 3, replay the identical frames in each mode and write the comparison (laptop):
    python twin/benchmark_hil.py run --frames bench/frames --pi <Pi address>

Modes
  cpu   detector decode + NMS on the Raspberry Pi CPU (Python / NumPy)
  fpga  Pi prefilter + Mode B packet -> SPI -> DE10-Lite DFL + decode + NMS -> RESULT_READY -> SPI read
  both  both on every frame from the same Hailo-8L output; boxes compared one by one (agreement check).
        Latency numbers of 'both' include both paths, so take latency from the cpu and fpga runs.
Everything else (JPEG frames, Hailo-8L networks, thresholds, horizon gate) is identical between the modes.
Output: bench/results/<time>/ frames_<mode>.csv, summary.json, report.md
"""
import argparse
import csv
import json
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from twin.backends import ping_pi, recv_msg, send_msg   # noqa: E402
from twin.metrics import Scoreboard                     # noqa: E402

SETTINGS = dict(conf=0.25, iou=0.45, gate=True, gate_margin=20.0, mirror_sea=True)   # = the FPGA build's thresholds
SEA_GROUPS = {'calm': (1, 2), 'moderate': (3, 4), 'rough': (5, 6, 7, 8)}   # Beaufort levels per group
SCENARIOS = ['all_classes', 'open_sea_traffic', 'search_and_rescue', 'storm_dusk', 'sea_state_sweep']


# ------------------------------------------------------------------ step 1: frames
def make_frames(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for scn in a.scenarios:
        dur = a.seconds * (8 if scn == 'sea_state_sweep' else 1)    # the sweep visits Beaufort 1..8
        print(f'[frames] {scn}: {dur:.0f} s simulated, {a.rate} frames/s', flush=True)
        cmd = [sys.executable, str(HERE / 'app.py'), '--headless', '--no-gui', '--backend', 'none', '--scenario', scn,
               '--duration', str(dur), '--record', '--rate', str(a.rate), '--seed', str(a.seed), '--out', str(out)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    n = sum(1 for d in out.iterdir() if d.is_dir() for _ in open(d / 'meta.jsonl'))
    print(f'[frames] {n} frames with exact ground truth in {out}')


def load_frames(root):
    frames = []
    for d in sorted(p for p in Path(root).iterdir() if (p / 'meta.jsonl').exists()):
        for line in open(d / 'meta.jsonl'):
            m = json.loads(line)
            m['path'] = d / m['image']
            frames.append(m)
    return frames


# ------------------------------------------------------------------ step 3: replay
def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))] if v else None


def stats(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    return {'mean': statistics.fmean(v), 'median': statistics.median(v), 'p95': pct(v, 0.95), 'max': max(v), 'n': len(v)}


def sea_group(b):
    return next(g for g, levels in SEA_GROUPS.items() if int(b) in levels)


def run_mode(host, port, frames, mode, warmup=5, det_log=None):
    s = socket.create_connection((host, port), timeout=30)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    settings = dict(SETTINGS, post=mode)
    jpgs = [f['path'].read_bytes() for f in frames]
    for j in jpgs[:warmup]:                                        # warm up caches, Hailo scheduler, SPI
        send_msg(s, {'cmd': 'frame', 'settings': settings}, j)
        recv_msg(s)
    rows, board = [], Scoreboard()
    boards = {g: Scoreboard() for g in SEA_GROUPS}
    t_start = time.perf_counter()
    for i, (f, j) in enumerate(zip(frames, jpgs)):
        t0 = time.perf_counter()
        send_msg(s, {'cmd': 'frame', 'settings': settings}, j)
        r, _ = recv_msg(s)
        e2e = (time.perf_counter() - t0) * 1e3
        if 'error' in r:
            rows.append(dict(frame=i, scenario=f['scenario'], beaufort=f['beaufort'], mode=mode, error=r['error']))
            continue
        tm, fp, cmp_ = r.get('timing_ms', {}), r.get('fpga') or {}, r.get('compare') or {}
        r['latency_ms'] = e2e
        board.add(f['gt'], r, f['horizon'], f['beaufort'])
        boards[sea_group(f['beaufort'])].add(f['gt'], r, f['horizon'], f['beaufort'])
        if det_log is not None:
            det_log.write(json.dumps({'frame': i, 'image': str(f['path']), 'beaufort': f['beaufort'], 'mode': mode,
                                      'detections': r['detections'], 'horizon': r.get('horizon'), 'sea': r.get('sea'),
                                      'gt': f['gt'], 'horizon_gt': f['horizon']}) + '\n')
        rows.append(dict(frame=i, scenario=f['scenario'], beaufort=f['beaufort'], sea=sea_group(f['beaufort']), mode=mode,
                         used=r.get('post_mode'),
                         e2e_ms=e2e, server_ms=tm.get('server_total'), network_ms=e2e - (tm.get('server_total') or 0),
                         water_ms=tm.get('water'), horizon_ms=tm.get('horizon'), seastate_ms=tm.get('seastate'),
                         detector_ms=tm.get('detector'), post_cpu_ms=tm.get('post_cpu'), post_fpga_ms=tm.get('post_fpga'),
                         fpga_pack_ms=fp.get('pack_ms'), fpga_spi_ms=fp.get('spi_ms'), fpga_us=fp.get('fpga_us'),
                         candidates=fp.get('candidates'), fpga_ok=fp.get('ok'), fpga_error=fp.get('error'),
                         n_det=len(r['detections']), n_kept=sum(d['kept'] for d in r['detections']),
                         identical=cmp_.get('identical_set'), n_cpu=cmp_.get('n_cpu'), n_fpga=cmp_.get('n_fpga'),
                         mean_iou=cmp_.get('mean_iou'), max_box_diff_px=cmp_.get('max_box_diff_px'),
                         max_score_diff=cmp_.get('max_score_diff'), error=None))
        if (i + 1) % 50 == 0:
            print(f'  [{mode}] {i + 1}/{len(frames)} frames, last {e2e:.0f} ms', flush=True)
    wall = time.perf_counter() - t_start
    s.close()
    return rows, board.summary(), wall, {g: b.summary() for g, b in boards.items()}


def summarize(mode, rows, score, wall, group_scores=None):
    ok = [r for r in rows if not r.get('error')]
    post = 'post_cpu_ms' if mode == 'cpu' else 'post_fpga_ms'
    models = [sum(r[k] or 0 for k in ('water_ms', 'horizon_ms', 'seastate_ms', 'detector_ms')) for r in ok]
    out = {'mode': mode, 'frames': len(rows), 'errors': len(rows) - len(ok),
           'fpga_errors': sum(1 for r in ok if r.get('fpga_ok') is False),
           'measured_fps': len(ok) / wall if wall > 0 else None,
           'e2e_ms': stats([r['e2e_ms'] for r in ok]), 'server_ms': stats([r['server_ms'] for r in ok]),
           'network_ms': stats([r['network_ms'] for r in ok]), 'hailo_models_ms': stats(models),
           'detector_ms': stats([r['detector_ms'] for r in ok]), 'post_ms': stats([r[post] for r in ok]),
           'post_cpu_ms': stats([r['post_cpu_ms'] for r in ok]), 'post_fpga_ms': stats([r['post_fpga_ms'] for r in ok]),
           'fpga_pack_ms': stats([r['fpga_pack_ms'] for r in ok]), 'fpga_spi_ms': stats([r['fpga_spi_ms'] for r in ok]),
           'fpga_us': stats([r['fpga_us'] for r in ok]), 'candidates': stats([r['candidates'] for r in ok]),
           'score': {k: score[k] for k in ('frames', 'recall', 'precision', 'horizon_error_px', 'sea_state_accuracy')}}
    by_b = {}
    for b in sorted({r['beaufort'] for r in ok}):
        sel = [r for r in ok if r['beaufort'] == b]
        by_b[b] = {'frames': len(sel), 'post_ms': stats([r[post] for r in sel]), 'e2e_ms': stats([r['e2e_ms'] for r in sel]),
                   'candidates': stats([r['candidates'] for r in sel])}
    out['by_beaufort'] = by_b
    by_sea = {}
    for g, levels in SEA_GROUPS.items():
        sel = [r for r in ok if int(r['beaufort']) in levels]
        if not sel:
            continue
        sc = (group_scores or {}).get(g) or {}
        by_sea[g] = {'beaufort': list(levels), 'frames': len(sel), 'post_ms': stats([r[post] for r in sel]),
                     'fpga_us': stats([r['fpga_us'] for r in sel]), 'candidates': stats([r['candidates'] for r in sel]),
                     'server_ms': stats([r['server_ms'] for r in sel]), 'e2e_ms': stats([r['e2e_ms'] for r in sel]),
                     'detections_kept': stats([r['n_kept'] for r in sel]),
                     'score': {k: sc.get(k) for k in ('frames', 'recall', 'precision', 'horizon_error_px', 'sea_state_accuracy')}}
    out['by_sea'] = by_sea
    if mode == 'both':
        both = [r for r in ok if r['identical'] is not None]
        out['agreement'] = {'frames': len(both), 'identical_frames': sum(r['identical'] for r in both),
                            'cpu_boxes': sum(r['n_cpu'] or 0 for r in both), 'fpga_boxes': sum(r['n_fpga'] or 0 for r in both),
                            'mean_iou': stats([r['mean_iou'] for r in both]),
                            'max_box_diff_px': max([r['max_box_diff_px'] for r in both if r['max_box_diff_px'] is not None], default=None),
                            'max_score_diff': max([r['max_score_diff'] for r in both if r['max_score_diff'] is not None], default=None)}
    return out


def report(summ, info, frames_root, n_frames):
    f = lambda v, p=1: '-' if v is None else f'{v:.{p}f}'
    g = lambda m, k, q='mean', p=1: f(((summ.get(m) or {}).get(k) or {}).get(q), p)
    modes = [m for m in ('cpu', 'fpga') if m in summ]
    name = {'cpu': 'Pi 5 CPU', 'fpga': 'Pi 5 + DE10-Lite FPGA'}
    L = ['# Hardware-in-the-loop benchmark: Raspberry Pi CPU vs FPGA post-processing', '',
         f'Frames: {n_frames} digital-twin frames ({frames_root}), identical JPEGs replayed in every mode. '
         f'Pi server: post-processing {"FPGA over SPI available" if info.get("fpga") else "CPU only"}. '
         f'Thresholds conf {SETTINGS["conf"]}, NMS IoU {SETTINGS["iou"]} (fixed in the RTL build).', '',
         '## Latency and throughput', '', '| | ' + ' | '.join(name[m] for m in modes) + ' |', '|---|' + '---|' * len(modes)]
    rows = [('Detector post-processing, mean (ms)', 'post_ms', 'mean', 2), ('Detector post-processing, median (ms)', 'post_ms', 'median', 2),
            ('Detector post-processing, p95 (ms)', 'post_ms', 'p95', 2), ('Detector post-processing, max (ms)', 'post_ms', 'max', 2),
            ('  of which Pi prefilter + packet (ms)', 'fpga_pack_ms', 'mean', 2), ('  of which SPI + wait for RESULT_READY (ms)', 'fpga_spi_ms', 'mean', 2),
            ('FPGA compute, mean (µs)', 'fpga_us', 'mean', 1), ('Candidates per frame, mean', 'candidates', 'mean', 0),
            ('Hailo-8L, 4 networks (ms)', 'hailo_models_ms', 'mean', 1), ('Pi server total, mean (ms)', 'server_ms', 'mean', 1),
            ('Pi server total, p95 (ms)', 'server_ms', 'p95', 1), ('End-to-end twin → Pi → twin, mean (ms)', 'e2e_ms', 'mean', 1),
            ('End-to-end, p95 (ms)', 'e2e_ms', 'p95', 1)]
    for label, k, q, p in rows:
        L.append(f'| {label} | ' + ' | '.join(g(m, k, q, p) for m in modes) + ' |')
    L.append('| Measured frames per second | ' + ' | '.join(f(summ[m]['measured_fps'], 2) for m in modes) + ' |')
    L.append('| Errors (server / FPGA) | ' + ' | '.join(f"{summ[m]['errors']} / {summ[m]['fpga_errors']}" for m in modes) + ' |')
    L += ['', '## Accuracy against the twin\'s exact ground truth', '', '| | ' + ' | '.join(name[m] for m in modes) + ' |',
          '|---|' + '---|' * len(modes)]
    for label, k, p in (('Recall (IoU ≥ 0.5)', 'recall', 3), ('Precision', 'precision', 3), ('Horizon error (px)', 'horizon_error_px', 1),
                        ('Sea-state accuracy', 'sea_state_accuracy', 3)):
        L.append(f'| {label} | ' + ' | '.join(f(summ[m]['score'][k], p) for m in modes) + ' |')
    if 'both' in summ:
        ag = summ['both']['agreement']
        L += ['', '## CPU vs FPGA on the same Hailo output (mode both)', '',
              f'- Frames with identical detection sets: **{ag["identical_frames"]} / {ag["frames"]}**',
              f'- Boxes: CPU {ag["cpu_boxes"]}, FPGA {ag["fpga_boxes"]}; mean IoU of matched boxes {f((ag["mean_iou"] or {}).get("mean"), 4)}',
              f'- Largest box difference {f(ag["max_box_diff_px"], 2)} px, largest score difference {f(ag["max_score_diff"], 3)}',
              '- The FPGA uses fixed-point DFL (exp LUT) and 1/16 px coordinates, so differences of a fraction of a pixel are expected.']
    L += ['', '## By sea state: calm (B1-2), moderate (B3-4), rough (B5-8)', '',
          '| Sea state | Frames | Candidates / frame | Post-proc. Pi CPU (ms) | Post-proc. Pi + FPGA (ms) | FPGA compute (µs) | '
          'Pi server CPU / FPGA (ms) | End-to-end CPU / FPGA (ms) | Recall | Precision | Horizon err (px) | Sea-state acc |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for gname in SEA_GROUPS:
        c, fg = (summ.get('cpu') or {}).get('by_sea', {}).get(gname), (summ.get('fpga') or {}).get('by_sea', {}).get(gname)
        if not c and not fg:
            continue
        a = fg or c
        sc = a['score']
        mean = lambda d, k, p=2: f(((d or {}).get(k) or {}).get('mean'), p)
        L.append(f'| {gname} | {a["frames"]} | {mean(fg, "candidates", 1)} | {mean(c, "post_ms")} | {mean(fg, "post_ms")} | '
                 f'{mean(fg, "fpga_us", 1)} | {mean(c, "server_ms", 1)} / {mean(fg, "server_ms", 1)} | '
                 f'{mean(c, "e2e_ms", 1)} / {mean(fg, "e2e_ms", 1)} | {f(sc["recall"], 3)} | {f(sc["precision"], 3)} | '
                 f'{f(sc["horizon_error_px"], 1)} | {f(sc["sea_state_accuracy"], 3)} |')
    if 'cpu' in summ and 'fpga' in summ:
        same = all((summ['cpu']['by_sea'].get(gn) or {}).get('score') == (summ['fpga']['by_sea'].get(gn) or {}).get('score')
                   for gn in SEA_GROUPS)
        L.append('')
        L.append('Accuracy columns are from the FPGA run; ' + ('the Pi CPU run gave exactly the same values.' if same else
                 'the Pi CPU run differs slightly, see summary.json.'))
    L += ['', '## Post-processing time by Beaufort level', '', '| Beaufort | ' + ' | '.join(f'{name[m]} (ms)' for m in modes) + ' | Candidates |',
          '|---|' + '---|' * (len(modes) + 1)]
    bs = sorted({b for m in modes for b in summ[m]['by_beaufort']}, key=int)
    for b in bs:
        cells = [f(((summ[m]['by_beaufort'].get(b) or {}).get('post_ms') or {}).get('mean'), 2) for m in modes]
        cand = next((summ[m]['by_beaufort'][b]['candidates'] for m in modes if b in summ[m]['by_beaufort'] and summ[m]['by_beaufort'][b]['candidates']), None)
        L.append(f'| B{b} | ' + ' | '.join(cells) + f' | {f((cand or {}).get("mean"), 0)} |')
    return '\n'.join(L) + '\n'


def run(a):
    frames = load_frames(a.frames)
    if a.limit:
        frames = frames[:a.limit]
    if not frames:
        sys.exit(f'no frames in {a.frames}; run make-frames first')
    info = ping_pi(a.pi, a.port)
    print(f'[bench] Pi server reachable ({info["rtt_ms"]:.0f} ms), FPGA {"available" if info.get("fpga") else "NOT available"}; '
          f'{len(frames)} frames', flush=True)
    modes = [m for m in a.modes if m == 'cpu' or info.get('fpga')]
    if modes != a.modes:
        print(f'[bench] skipping {set(a.modes) - set(modes)}: start the server with --fpga', flush=True)
    out = Path(a.out) / time.strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=True)
    summ = {}
    for mode in modes:
        print(f'[bench] mode {mode}', flush=True)
        try:
            with open(out / f'detections_{mode}.jsonl', 'w') as det_log:
                rows, score, wall, group_scores = run_mode(a.pi, a.port, frames, mode, det_log=det_log)
        except (ConnectionError, OSError) as e:
            print(f'[bench] mode {mode} stopped: {type(e).__name__}: {e}. Is the Pi server still running? '
                  f'Finished modes are saved in {out}', flush=True)
            break
        with open(out / f'frames_{mode}.csv', 'w', newline='') as fh:
            fields = max((list(r.keys()) for r in rows), key=len)          # error rows carry fewer columns
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
        summ[mode] = summarize(mode, rows, score, wall, group_scores)
        s = summ[mode]
        print(f'[bench] {mode}: post {s["post_ms"]["mean"]:.2f} ms mean, server {s["server_ms"]["mean"]:.1f} ms, '
              f'end-to-end {s["e2e_ms"]["mean"]:.1f} ms, {s["measured_fps"]:.2f} FPS, errors {s["errors"]}/{s["fpga_errors"]}', flush=True)
        # save after every mode, so a lost connection later does not lose the finished modes
        json.dump({'server': info, 'settings': SETTINGS, 'frames': len(frames), 'summary': summ}, open(out / 'summary.json', 'w'), indent=1)
        if any(m in summ for m in ('cpu', 'fpga')):
            (out / 'report.md').write_text(report(summ, info, a.frames, len(frames)), encoding='utf-8')
    print(f'[bench] report: {out / "report.md"}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('make-frames', help='record a fixed frame set from the twin')
    m.add_argument('--out', default=str(HERE / 'bench' / 'frames'))
    m.add_argument('--scenarios', nargs='+', default=SCENARIOS)
    m.add_argument('--seconds', type=float, default=40.0, help='simulated seconds per scenario (x8 for the sweep)')
    m.add_argument('--rate', type=float, default=2.0, help='frames saved per simulated second')
    m.add_argument('--seed', type=int, default=0)
    r = sub.add_parser('run', help='replay the frames to the Pi in each mode')
    r.add_argument('--frames', default=str(HERE / 'bench' / 'frames'))
    r.add_argument('--pi', required=True)
    r.add_argument('--port', type=int, default=5600)
    r.add_argument('--modes', nargs='+', default=['cpu', 'fpga', 'both'], choices=['cpu', 'fpga', 'both'])
    r.add_argument('--limit', type=int, default=0, help='use only the first N frames')
    r.add_argument('--out', default=str(HERE / 'bench' / 'results'))
    a = ap.parse_args()
    make_frames(a) if a.cmd == 'make-frames' else run(a)


if __name__ == '__main__':
    main()
