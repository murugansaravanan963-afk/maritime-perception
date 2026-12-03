"""Perception backends for the twin: run on the laptop (ONNX) or on the Raspberry Pi over the network.

Both run in a background thread and always work on the newest camera frame (older frames are dropped),
as a real robot would. Results come back with the id and capture time of the frame they belong to, so the
app can score them against the ground truth of that exact frame and report the real latency.
"""
import base64
import json
import socket
import struct
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import maritime_post as mp
from . import scene_common as sc
from .perception import Perception


# ------------------------------------------------------------------ wire format (shared with the Pi server)
def send_msg(sock, header, payload=b''):
    hb = json.dumps(header).encode()
    sock.sendall(struct.pack('>II', len(hb), len(payload)) + hb + payload)


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError('connection closed')
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(sock):
    hl, pl = struct.unpack('>II', _recv_exact(sock, 8))
    header = json.loads(_recv_exact(sock, hl))
    return header, (_recv_exact(sock, pl) if pl else b'')


def pack_result(res):
    """Perception result -> (json header, payload) for the network: the water mask travels as PNG."""
    out = dict(res)
    ok, png = cv2.imencode('.png', res['water_mask'])
    out.pop('water_mask')
    return out, png.tobytes()


def unpack_result(header, payload):
    res = dict(header)
    res['water_mask'] = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED) if payload else None
    return res


# ------------------------------------------------------------------ laptop: ONNX Runtime
class OnnxRunners:
    def __init__(self, model_dir):
        import onnxruntime as ort
        d = Path(model_dir)
        prov = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if 'CUDAExecutionProvider' in ort.get_available_providers() else ['CPUExecutionProvider']
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        self.s = {n: ort.InferenceSession(str(d / f'{n}.onnx'), so, providers=prov) for n in ('water', 'horizon', 'seastate', 'detector')}

    def _scene(self, name, rgb):
        return self.s[name].run(None, {'images': sc.to_onnx_input(rgb)})[0]

    def water(self, rgb):
        return self._scene('water', rgb)

    def horizon(self, rgb):
        return self._scene('horizon', rgb)

    def seastate(self, rgb):
        return self._scene('seastate', rgb)

    def det(self, rgb960):
        x = np.ascontiguousarray((rgb960.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
        sess = self.s['detector']
        outs = sess.run(None, {sess.get_inputs()[0].name: x})
        by_ch = {o.shape[1]: o for o in outs}
        bbox = mp.channel_major_to_anchor_major(by_ch[64], 64)
        score = mp.channel_major_to_anchor_major(by_ch[6], 6)
        return bbox, score, None, None


class _Worker:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None          # (frame_id, capture_time, bgr)
        self.result = None         # latest result dict (with frame_id, capture_time, latency)
        self.error = None
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, frame_id, t_capture, bgr):
        with self.lock:
            self.frame = (frame_id, t_capture, bgr)

    def latest(self):
        with self.lock:
            return self.result

    def _take(self):
        with self.lock:
            f, self.frame = self.frame, None
            return f

    def _loop(self):
        while self.running:
            f = self._take()
            if f is None:
                time.sleep(0.003)
                continue
            fid, tc, bgr = f
            try:
                res = self.run(bgr)
                res['frame_id'], res['capture_time'] = fid, tc
                res['latency_ms'] = (time.perf_counter() - tc) * 1e3
                with self.lock:
                    self.result, self.error = res, None
            except Exception as e:                      # keep the sim running, show the error in the HUD
                with self.lock:
                    self.error = f'{type(e).__name__}: {e}'
                time.sleep(0.5)

    def stop(self):
        self.running = False


class LocalBackend(_Worker):
    label = 'local (laptop ONNX)'

    def __init__(self, model_dir, **kw):
        self.p = Perception(OnnxRunners(model_dir), **kw)
        super().__init__()

    def run(self, bgr):
        return self.p.process(bgr)


class PiBackend(_Worker):
    """Sends JPEG frames to twin_pi_server.py on the Raspberry Pi (Hailo-8L, optional FPGA) and gets results back."""

    def __init__(self, host, port=5600, jpeg_quality=90, timeout=20.0):
        self.host, self.port, self.q, self.timeout = host, port, jpeg_quality, timeout
        self.sock = None
        self.settings = {}             # perception thresholds from the interface, sent with every frame
        self.server_info = None
        self.label = f'Raspberry Pi {host}:{port}'
        super().__init__()

    def _connect(self):
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def run(self, bgr):
        if self.sock is None:
            self._connect()
        ok, jpg = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, self.q])
        t0 = time.perf_counter()
        try:
            send_msg(self.sock, {'cmd': 'frame', 'w': bgr.shape[1], 'h': bgr.shape[0], 'settings': self.settings}, jpg.tobytes())
            header, payload = recv_msg(self.sock)
            if 'error' in header:
                raise RuntimeError(f'Pi server: {header["error"]}')
        except Exception:
            try:
                self.sock.close()
            finally:
                self.sock = None
            raise
        res = unpack_result(header, payload)
        res['network_ms'] = (time.perf_counter() - t0) * 1e3 - res.get('timing_ms', {}).get('server_total', 0.0)
        return res


def ping_pi(host, port=5600, timeout=3.0):
    """'Test link': connect to twin_pi_server.py, ask what it runs (FPGA on/off, thresholds) and measure the round trip."""
    t0 = time.perf_counter()
    with socket.create_connection((host, int(port)), timeout=timeout) as s:
        s.settimeout(timeout)
        send_msg(s, {'cmd': 'ping'})
        header, _ = recv_msg(s)
    header['rtt_ms'] = (time.perf_counter() - t0) * 1e3
    return header
