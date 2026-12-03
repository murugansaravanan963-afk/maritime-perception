#!/usr/bin/env python3
"""Raspberry Pi side of the digital twin: real hardware in the loop.

The twin on the laptop streams its robot-camera frames (JPEG) over the network; this server runs the four
networks on the Hailo-8L, optionally sends the detector's candidates to the DE10-Lite FPGA over SPI for
DFL + decode + NMS, applies the horizon gate, and returns the results to the twin.

  python3 twin_pi_server.py --models ~/scene_models --det-hef ~/maritime6_pi/maritime6_960.hef
  python3 twin_pi_server.py --models ~/scene_models --det-hef ~/maritime6_pi/maritime6_960.hef --fpga \
          --fpga-code ~/maritime6_pi/mode_b_spi           # teammates' protocol with RESULT_READY support

--models holds water.hef, horizon.hef, seastate.hef. Listens on TCP 5600 (one twin at a time).
"""
import argparse
import contextlib
import importlib
import socket
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # the 'twin' package next to this folder

from twin.backends import pack_result, recv_msg, send_msg   # noqa: E402
from twin.perception import Perception                     # noqa: E402


class HailoRunners:
    """All four HEFs on one Hailo-8L through the HailoRT round-robin scheduler (no manual activation)."""

    def __init__(self, model_dir, det_hef):
        from hailo_platform import (HEF, VDevice, HailoSchedulingAlgorithm, ConfigureParams, HailoStreamInterface,
                                    InputVStreamParams, OutputVStreamParams, FormatType, InferVStreams)
        self.stack = contextlib.ExitStack()
        p = VDevice.create_params()
        p.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        vdev = self.stack.enter_context(VDevice(p))
        paths = {n: Path(model_dir) / f'{n}.hef' for n in ('water', 'horizon', 'seastate')}
        paths['detector'] = Path(det_hef)
        self.pipes, self.inp, self.outs = {}, {}, {}
        for name, path in paths.items():
            hef = HEF(str(path))
            ng = vdev.configure(hef, ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe))[0]
            ip = InputVStreamParams.make(ng, format_type=FormatType.UINT8)
            # the detector stays uint8 so the same tensors can go to the FPGA bit-exactly
            op = OutputVStreamParams.make(ng, format_type=FormatType.UINT8 if name == 'detector' else FormatType.FLOAT32)
            self.pipes[name] = self.stack.enter_context(InferVStreams(ng, ip, op))
            self.inp[name] = hef.get_input_vstream_infos()[0].name
            self.outs[name] = hef.get_output_vstream_infos()
            print(f'[pi] {name}: {path.name}  outputs ' + ', '.join(f'{o.name}{tuple(o.shape)}' for o in self.outs[name]), flush=True)
        det = self.outs['detector']
        # anchor order: stride 8 grid first (largest grid), then 16, then 32; row-major inside each grid
        self.det_order = sorted(det, key=lambda o: -int(o.shape[0]))
        b = next(o for o in det if int(o.shape[-1]) == 64)
        s = next(o for o in det if int(o.shape[-1]) == 6)
        self.quant = dict(bbox_scale=float(b.quant_info.qp_scale), bbox_zp=float(b.quant_info.qp_zp),
                          score_scale=float(s.quant_info.qp_scale), score_zp=float(s.quant_info.qp_zp), qbits=8, sbits=8)

    def _infer(self, name, x):
        return self.pipes[name].infer({self.inp[name]: np.ascontiguousarray(x[None])})

    def _first(self, name, x):
        return np.asarray(next(iter(self._infer(name, x).values())), np.float32)

    def water(self, rgb):
        return self._first('water', rgb)

    def horizon(self, rgb):
        return self._first('horizon', rgb)

    def seastate(self, rgb):
        return self._first('seastate', rgb)

    def det(self, rgb960):
        res = self._infer('detector', rgb960)
        bq, sq, bf, sf = [], [], [], []
        for o in self.det_order:
            c = int(o.shape[-1])
            a = np.asarray(res[o.name]).reshape(-1, c)
            deq = (a.astype(np.float32) - o.quant_info.qp_zp) * o.quant_info.qp_scale
            (bq if c == 64 else sq).append(a)
            (bf if c == 64 else sf).append(deq)
        return np.concatenate(bf), np.concatenate(sf), np.concatenate(bq).astype(np.uint8), np.concatenate(sq).astype(np.uint8)

    def close(self):
        self.stack.close()


class FpgaPostProcessor:
    """Detector post-processing on the DE10-Lite over SPI (Mode B): Pi prefilter -> packet -> FPGA -> boxes."""

    def __init__(self, quant, spi='0.0', hz=20_000_000, ready_gpio=25, ready_timeout_ms=50, fclk_mhz=100.0,
                 conf=0.25, iou=0.45, code_dir=None):
        if code_dir:
            sys.path.insert(0, str(code_dir))
            self.pb, self.gm = importlib.import_module('mode_b_protocol'), importlib.import_module('golden_model')
        else:
            from twin import golden_model as gm, mode_b_protocol as pb
            self.pb, self.gm = pb, gm
        import spidev
        prm = self.gm.make_params(quant, conf, iou)
        if (prm['q_thr'], prm['iou_num'], prm['iou_den']) != (self.pb.SCORE_Q_THR, self.pb.IOU_NUM, self.pb.IOU_DEN):
            raise SystemExit(f"threshold {prm['q_thr']} / IoU {prm['iou_num']}/{prm['iou_den']} do not match the RTL build")
        self.q_thr, self.fclk = prm['q_thr'], fclk_mhz
        bus, dev = (int(v) for v in spi.split('.'))
        self.spi = spidev.SpiDev()
        self.spi.open(bus, dev)
        self.spi.mode, self.spi.max_speed_hz, self.spi.bits_per_word, self.spi.lsbfirst = 0, hz, 8, False
        self.ready = None
        if ready_gpio >= 0 and hasattr(self.pb, 'ReadyPin'):
            self.ready = self.pb.ReadyPin(ready_gpio)
        self.timeout = ready_timeout_ms / 1e3
        self.fid, self.ok, self.err = 0, 0, 0
        print(f'[pi] FPGA on /dev/spidev{spi} at {hz / 1e6:g} MHz, ' + (f'RESULT_READY GPIO{ready_gpio}' if self.ready else 'fixed wait'), flush=True)

    def __call__(self, bq, sq):
        pb = self.pb
        fid = self.fid & 0xFFFF
        self.fid += 1
        tp = time.perf_counter()
        packet, n = pb.build_packet(bq, sq, fid, self.q_thr)        # Pi side: prefilter + packet (+ CRC)
        t0 = time.perf_counter()
        try:
            if self.ready is not None and hasattr(pb, 'read_bytes_for'):
                raw, times = pb.spi_exchange(self.spi, packet, 0.005, self.ready, self.timeout, pb.read_bytes_for(n))
            else:
                raw, times = pb.spi_exchange(self.spi, packet, 0.002)
            rep = pb.parse_reply(raw)
            if rep['frame_id'] != fid or 'ok' not in rep['flags']:
                raise ValueError(f"reply frame {rep['frame_id']} flags {rep['flags']}")
            self.ok += 1
            d = np.array(rep['dets'], np.float32).reshape(-1, 7)
            info = {'ok': True, 'candidates': int(n), 'packet_bytes': len(packet), 'n_det': int(rep['n_det']),
                    'fpga_us': rep['cycles_last'] / self.fclk, 'pack_ms': (t0 - tp) * 1e3,
                    'spi_ms': (time.perf_counter() - t0) * 1e3, 'replies_ok': self.ok, 'errors': self.err}
            return d[:, :4] / 16, d[:, 5] / 255, d[:, 4].astype(int), info
        except Exception as e:
            self.err += 1
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), {'ok': False, 'error': f'{type(e).__name__}: {e}',
                                                                      'replies_ok': self.ok, 'errors': self.err}


SETTING_KEYS = ('conf', 'iou', 'gate', 'gate_margin', 'mirror_sea', 'post')   # conf/iou: CPU post-processing only
POST_MODES = ('cpu', 'fpga', 'both')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', required=True, help='folder with water.hef, horizon.hef, seastate.hef')
    ap.add_argument('--det-hef', required=True)
    ap.add_argument('--port', type=int, default=5600)
    ap.add_argument('--fpga', action='store_true', help='detector post-processing on the DE10-Lite over SPI')
    ap.add_argument('--spi', default='0.0')
    ap.add_argument('--spi-hz', type=int, default=20_000_000)
    ap.add_argument('--ready-gpio', type=int, default=25)
    ap.add_argument('--fpga-code', default=None, help="folder with the teammates' mode_b_protocol.py / golden_model.py")
    ap.add_argument('--no-gate', action='store_true')
    a = ap.parse_args()
    runners = HailoRunners(a.models, a.det_hef)
    fpga = FpgaPostProcessor(runners.quant, a.spi, a.spi_hz, a.ready_gpio, code_dir=a.fpga_code) if a.fpga else None
    engine = Perception(runners, fpga=fpga, gate=not a.no_gate)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(('0.0.0.0', a.port))
    srv.listen(1)
    print(f'[pi] twin server listening on port {a.port}' + ('  (FPGA post-processing)' if fpga else '  (CPU post-processing)'), flush=True)
    try:
        while True:
            conn, addr = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f'[pi] twin connected from {addr[0]}', flush=True)
            n, t_start = 0, time.perf_counter()
            with conn:
                while True:
                    try:
                        header, payload = recv_msg(conn)
                    except (ConnectionError, OSError):
                        break
                    if header.get('cmd') == 'ping':          # "Test link" in the twin's interface
                        send_msg(conn, {'ok': True, 'server': 'twin_pi_server', 'fpga': fpga is not None,
                                        'fpga_mode': getattr(fpga, 'mode', None) if fpga else None,
                                        'models': ['detector', 'water', 'horizon', 'seastate'],
                                        'settings': {k: getattr(engine, k) for k in SETTING_KEYS}})
                        continue
                    for k, v in (header.get('settings') or {}).items():   # thresholds set in the interface
                        if k == 'post':
                            engine.post = v if v in POST_MODES and (fpga is not None or v == 'cpu') else 'cpu'
                        elif k in SETTING_KEYS:
                            setattr(engine, k, type(getattr(engine, k))(v))
                    t0 = time.perf_counter()
                    img = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        send_msg(conn, {'error': 'could not decode the frame'})
                        continue
                    res = engine.process(img)
                    res['timing_ms']['server_total'] = (time.perf_counter() - t0) * 1e3
                    hdr, png = pack_result(res)
                    send_msg(conn, hdr, png)
                    n += 1
                    if n % 50 == 0:
                        fps = n / (time.perf_counter() - t_start)
                        print(f'[pi] {n} frames, {fps:.1f} FPS, last {res["timing_ms"]["server_total"]:.0f} ms', flush=True)
            print(f'[pi] twin disconnected after {n} frames', flush=True)
    finally:
        runners.close()


if __name__ == '__main__':
    main()
