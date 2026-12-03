"""Match local testbed luma frames by RTP timestamp and measure block SSIM."""
from collections import OrderedDict
from pathlib import Path
import time

import gi
gi.require_version('GstVideo', '1.0')
from gi.repository import Gst, GstVideo
import numpy as np


def luma(pad, buffer):
    info = GstVideo.VideoInfo.new_from_caps(pad.get_current_caps())
    meta = GstVideo.buffer_get_video_meta(buffer)
    offset = meta.offset[0] if meta else info.offset[0]
    stride = meta.stride[0] if meta else info.stride[0]
    raw = buffer.extract_dup(offset, stride * info.height)
    return np.frombuffer(raw, np.uint8).reshape(info.height, stride)[:, :info.width]


def running_time(pad, buffer):
    event = pad.get_sticky_event(Gst.EventType.SEGMENT, 0)
    return event.parse_segment().to_running_time(Gst.Format.TIME, buffer.pts) if event else buffer.pts


def block_ssim(a, b):
    """Mean of non-overlapping 8×8 SSIM blocks, on 8-bit luma."""
    def blocks(image):
        h, w = (size // 8 for size in image.shape)
        return image[:h*8, :w*8].reshape(h, 8, w, 8).astype(np.float32)

    x, y = blocks(a), blocks(b)
    axis = (1, 3)
    mx, my = x.mean(axis), y.mean(axis)
    vx, vy = (x*x).mean(axis) - mx*mx, (y*y).mean(axis) - my*my
    covariance = (x*y).mean(axis) - mx*my
    c1, c2 = (0.01*255)**2, (0.03*255)**2
    return float(np.mean((2*mx*my+c1)*(2*covariance+c2) /
                         ((mx*mx+my*my+c1)*(vx+vy+c2))))


def remember(entries, key, value, limit):
    entries[key] = value
    if len(entries) > limit:
        entries.popitem(last=False)


class SenderReferences:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.images = OrderedDict()
        self.files = OrderedDict()
        self.last_sample = -Gst.SECOND

    def capture(self, pad, probe):
        buffer = probe.get_buffer()
        t = running_time(pad, buffer)
        if t != Gst.CLOCK_TIME_NONE and t - self.last_sample >= Gst.SECOND // 5:
            self.last_sample = t
            remember(self.images, t, luma(pad, buffer), 12)
        return Gst.PadProbeReturn.OK

    def publish(self, pad, buffer):
        image = self.images.pop(running_time(pad, buffer), None)
        if image is None or buffer.get_size() < 12:
            return
        ts = int.from_bytes(buffer.extract_dup(4, 4), 'big')
        path = self.folder / f'{ts}.npy'
        temp = path.with_suffix('.tmp')
        with temp.open('wb') as f:
            np.save(f, image, allow_pickle=False)
        temp.replace(path)
        self.files[ts] = path
        if len(self.files) > 30:
            self.files.popitem(last=False)[1].unlink(missing_ok=True)


class ReceiverQuality:
    def __init__(self, folder, writer, log):
        self.folder = Path(folder)
        self.keys = OrderedDict()
        self.writer = writer
        self.log = log

    def identify(self, _pad, probe):
        buffer = probe.get_buffer()
        if buffer.get_size() >= 12:
            header = buffer.extract_dup(0, 12)
            ts = int.from_bytes(header[4:8], 'big')
            if (self.folder / f'{ts}.npy').is_file():
                remember(self.keys, buffer.pts, ts, 60)
        return Gst.PadProbeReturn.OK

    def measure(self, sink):
        sample = sink.emit('pull-sample')
        buffer = sample.get_buffer()
        ts = self.keys.pop(buffer.pts, None)
        if ts is None:
            return Gst.FlowReturn.OK
        try:
            reference = np.load(self.folder / f'{ts}.npy', allow_pickle=False)
        except FileNotFoundError:
            return Gst.FlowReturn.OK
        image = luma(sink.get_static_pad('sink'), buffer)
        if reference.shape == image.shape:
            self.writer.writerow([f'{time.time():.3f}', f'{block_ssim(reference, image):.5f}'])
            self.log.flush()
        return Gst.FlowReturn.OK
