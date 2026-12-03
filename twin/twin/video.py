"""Video recording of the whole simulator window: the interface panels and the 3D view.

The panels are captured from the window itself (PrintWindow, so the window may be covered by other windows) and
the 3D view from Panda3D's own frame buffer (an OpenGL child window does not show up in PrintWindow); the two are
combined into one frame and written as MP4 by a background thread. Windows only.
"""
import ctypes
import queue
import threading
import time
from ctypes import wintypes

import cv2
import numpy as np

user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
PW_CLIENTONLY, PW_RENDERFULLCONTENT = 1, 2


class _BIH(ctypes.Structure):
    _fields_ = [('biSize', ctypes.c_uint32), ('biWidth', ctypes.c_int32), ('biHeight', ctypes.c_int32),
                ('biPlanes', ctypes.c_uint16), ('biBitCount', ctypes.c_uint16), ('biCompression', ctypes.c_uint32),
                ('biSizeImage', ctypes.c_uint32), ('biXPelsPerMeter', ctypes.c_int32), ('biYPelsPerMeter', ctypes.c_int32),
                ('biClrUsed', ctypes.c_uint32), ('biClrImportant', ctypes.c_uint32)]


class VideoRecorder:
    def __init__(self, root, view, app, path, fps=12.0):
        self.root, self.view, self.app, self.path, self.fps = root, view, app, str(path), fps
        self.hwnd = user32.GetParent(root.winfo_id()) or root.winfo_id()
        self.size = None                     # (w, h) of the video, fixed at the first frame
        self.frames = self.dropped = 0
        self.t0 = time.perf_counter()
        self.next_t = self.t0
        self.q = queue.Queue(maxsize=48)
        self.writer = None
        self.running = True
        self.thread = threading.Thread(target=self._write_loop, daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------ capture (main thread)
    def _grab_window(self):
        r = wintypes.RECT()
        user32.GetClientRect(self.hwnd, ctypes.byref(r))
        w, h = r.right - r.left, r.bottom - r.top
        if w < 16 or h < 16:
            return None
        hdc = user32.GetWindowDC(self.hwnd)
        mdc = gdi32.CreateCompatibleDC(hdc)
        bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
        gdi32.SelectObject(mdc, bmp)
        user32.PrintWindow(self.hwnd, mdc, PW_CLIENTONLY | PW_RENDERFULLCONTENT)
        bi = _BIH(ctypes.sizeof(_BIH), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
        buf = np.empty((h, w, 4), np.uint8)
        gdi32.GetDIBits(mdc, bmp, 0, h, buf.ctypes.data_as(ctypes.c_void_p), ctypes.byref(bi), 0)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mdc)
        user32.ReleaseDC(self.hwnd, hdc)
        return np.ascontiguousarray(buf[:, :, :3])

    def _grab_3d(self):
        tex = self.app.win.get_screenshot()
        if tex is None:
            return None
        raw = tex.get_ram_image_as('BGR')
        w, h = tex.get_x_size(), tex.get_y_size()
        if len(raw) != w * h * 3:
            return None
        return np.frombuffer(raw, np.uint8).reshape(h, w, 3)[::-1]

    def capture(self):
        """Call often (every GUI tick); records at the configured frame rate in wall-clock time."""
        now = time.perf_counter()
        if not self.running or now < self.next_t:
            return
        self.next_t = max(self.next_t + 1.0 / self.fps, now - 0.5)
        frame = self._grab_window()
        img3d = self._grab_3d()
        if frame is None:
            return
        if img3d is not None:
            x = self.view.winfo_rootx() - self.root.winfo_rootx()
            y = self.view.winfo_rooty() - self.root.winfo_rooty()
            vw, vh = self.view.winfo_width(), self.view.winfo_height()
            if (img3d.shape[1], img3d.shape[0]) != (vw, vh):
                img3d = cv2.resize(img3d, (vw, vh))
            h, w = frame.shape[:2]
            x1, y1 = min(w, x + vw), min(h, y + vh)
            if x1 > x and y1 > y:
                frame[y:y1, x:x1] = img3d[:y1 - y, :x1 - x]
        if self.size is None:
            self.size = (frame.shape[1] // 2 * 2, frame.shape[0] // 2 * 2)
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        self._stamp(frame, now - self.t0)
        try:
            self.q.put_nowait(np.ascontiguousarray(frame))
            self.frames += 1
        except queue.Full:
            self.dropped += 1

    def _stamp(self, frame, t):
        txt = f'REC {int(t // 60):02d}:{t % 60:04.1f}'
        cv2.putText(frame, txt, (frame.shape[1] - 170, frame.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(frame, txt, (frame.shape[1] - 170, frame.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 255), 1)

    # ------------------------------------------------------------------ writer (background thread)
    def _write_loop(self):
        while self.running or not self.q.empty():
            try:
                f = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            if self.writer is None:
                self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (f.shape[1], f.shape[0]))
            self.writer.write(f)
        if self.writer is not None:
            self.writer.release()

    def stop(self):
        self.running = False
        self.thread.join(timeout=15)
        return self.path, self.frames, self.dropped, time.perf_counter() - self.t0
