#!/usr/bin/env python3
"""Receive and display H.264/RTP UDP video, showing decoded FPS.

Also sends feedback for sender.py (--mode dqn / fixed). The sender probes
--feedback-port; each probe is echoed for the RTT, and from then on the
receiver pushes a report every --report-ms (default 20 ms) to the address the
probes come from:

    probe reply  "P:<seq>:<receiver time>"
    report       "R:<receiver time>:<RTP bytes received>:<fps>:<rtp loss %>:<frames>"
    frames       "<rtp timestamp>@<arrival time>,..."  for every frame completed
                 in the last 0.5 s (last packet arrived, no packet of it missing)

The sender turns the reports into the DQN's state, the same quantities as in
simulator.py: per-frame delay and deadline misses, received bits per decision.
Use --no-feedback for the original behaviour.
"""
import argparse
import collections
import csv
import socket
import threading
import time

import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib

Gst.init(None)

import mjpeg  # noqa: E402  (testbed/mjpeg.py)

REPORT_WINDOW = 0.5   # seconds of completed frames repeated in each report


class FrameTracker:
    """Pad probe on udpsrc: RTP bytes, sequence gaps and complete frames."""

    def __init__(self):
        self.lock = threading.Lock()
        self.bytes_total = 0                # + 28 B IP/UDP header per packet
        self.frames = collections.deque()   # (arrival, rtp timestamp)
        self.last_seq = None
        self.packets_in_frame = 0           # since the previous marker packet
        self.seq_after_marker = None        # seq number that should start this frame
        self.loss_pkts = self.loss_expected = 0
        self.loss_pct = 0.0
        self.fps = 0.0

    def on_buffer(self, _pad, info):
        buf = info.get_buffer()
        size = buf.get_size()
        now = time.time()
        if size < 12:
            return Gst.PadProbeReturn.OK
        header = buf.extract_dup(0, 12)
        marker = bool(header[1] & 0x80)
        seq = int.from_bytes(header[2:4], 'big')
        ts = int.from_bytes(header[4:8], 'big')
        with self.lock:
            self.bytes_total += size + 28
            self.loss_pkts += 1
            if self.last_seq is None:
                self.loss_expected += 1
            else:
                gap = (seq - self.last_seq) % 65536
                if 0 < gap < 1000:          # ignore reordering / restarts
                    self.loss_expected += gap
            self.last_seq = seq
            if self.seq_after_marker is None:
                self.seq_after_marker = seq
            self.packets_in_frame += 1
            if marker:
                expected = (seq - self.seq_after_marker) % 65536 + 1
                if self.packets_in_frame == expected:     # nothing missing
                    self.frames.append((now, ts))
                self.packets_in_frame = 0
                self.seq_after_marker = (seq + 1) % 65536
            while self.frames and self.frames[0][0] < now - REPORT_WINDOW:
                self.frames.popleft()
        return Gst.PadProbeReturn.OK

    def roll_loss(self):
        with self.lock:
            e = self.loss_expected
            self.loss_pct = 100.0 * max(e - self.loss_pkts, 0) / e if e else 0.0
            self.loss_pkts = self.loss_expected = 0
        return True

    def report(self):
        with self.lock:
            frames = ','.join(f'{ts}@{t:.6f}' for t, ts in self.frames)
            return (f'R:{time.time():.6f}:{self.bytes_total}:{self.fps:.1f}:'
                    f'{self.loss_pct:.2f}:{frames}')


def feedback_server(port, tracker, report_s):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(('0.0.0.0', port))
    sock.settimeout(report_s)
    sender = None
    next_report = time.time()
    while True:
        try:
            data, addr = sock.recvfrom(2048)
            seq = data.decode().split(':')[0]
            sender = addr
            sock.sendto(f'P:{seq}:{time.time():.6f}'.encode(), addr)
        except (socket.timeout, UnicodeDecodeError):
            pass
        except OSError:
            continue
        now = time.time()
        if sender and now >= next_report:
            try:
                sock.sendto(tracker.report().encode(), sender)
            except OSError:
                pass
            next_report = now + report_s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=1234)
    parser.add_argument('--feedback-port', type=int, default=5005,
                        help='UDP port the sender probes for RTT and reports')
    parser.add_argument('--report-ms', type=float, default=20)
    parser.add_argument('--no-feedback', action='store_true')
    parser.add_argument('--no-display', action='store_true', help='decode without a window')
    parser.add_argument('--view-port', type=int, default=8062,
                        help='MJPEG stream of the received video for monitor.py (0 = off)')
    parser.add_argument('--verbose', action='store_true', help='print stats every second')
    parser.add_argument('--quality-dir', help='local directory containing sender reference frames')
    parser.add_argument('--quality-log', help='CSV for matched-frame SSIM samples')
    args = parser.parse_args()
    if bool(args.quality_dir) != bool(args.quality_log):
        parser.error('--quality-dir and --quality-log must be provided together')

    video_sink = 'fakesink' if args.no_display else 'autovideosink'
    preview = f't. ! {mjpeg.branch("view")} ' if args.view_port else ''
    quality = ('t. ! queue leaky=downstream max-size-buffers=2 ! '
               'video/x-raw,format=I420 ! appsink name=quality emit-signals=true '
               'sync=false max-buffers=1 drop=true ') if args.quality_dir else ''
    branches = f'tee name=t {preview}{quality}t. ! queue ! ' if preview or quality else ''
    pipeline = Gst.parse_launch(
        f'udpsrc name=src port={args.port} buffer-size=2000000 '
        f'caps="application/x-rtp,media=video,clock-rate=90000,encoding-name=H264,payload=96" ! '
        f'rtpjitterbuffer name=jitter latency=100 ! rtph264depay ! h264parse ! '
        f'avdec_h264 ! videoconvert ! '
        + ('video/x-raw,format=I420 ! ' if quality else '') + branches +
        f'fpsdisplaysink name=fps video-sink={video_sink} text-overlay=true sync=false '
        f'signal-fps-measurements=true fps-update-interval=1000'
    )
    if args.view_port:
        mjpeg.MjpegServer(args.view_port).attach(pipeline, 'view')
        print(f'Received video for the monitor: http://localhost:{args.view_port}/stream.mjpg')
    if quality:
        from quality import ReceiverQuality
        log = open(args.quality_log, 'w', newline='')
        writer = csv.writer(log)
        writer.writerow(['wall_time', 'ssim'])
        log.flush()
        metric = ReceiverQuality(args.quality_dir, writer, log)
        pipeline.get_by_name('jitter').get_static_pad('src').add_probe(
            Gst.PadProbeType.BUFFER, metric.identify)
        pipeline.get_by_name('quality').connect('new-sample', metric.measure)
    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()

    def on_bus_message(_bus, message):
        if message.type == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            print(f'GStreamer error: {err}\n{debug}', flush=True)
            loop.quit()
        elif message.type == Gst.MessageType.EOS:
            loop.quit()

    bus.connect('message', on_bus_message)

    if not args.no_feedback:
        tracker = FrameTracker()
        pipeline.get_by_name('src').get_static_pad('src').add_probe(
            Gst.PadProbeType.BUFFER, tracker.on_buffer)

        def on_fps(_sink, fps, _droprate, _avgfps):
            tracker.fps = fps
        pipeline.get_by_name('fps').connect('fps-measurements', on_fps)

        state = {'bytes': 0, 't': time.time()}

        def tick():
            tracker.roll_loss()
            if args.verbose:
                now = time.time()
                mbps = (tracker.bytes_total - state['bytes']) * 8 / 1e6 / (now - state['t'])
                state.update(bytes=tracker.bytes_total, t=now)
                print(f'recv {mbps:6.2f} Mbps | {tracker.fps:5.1f} fps | '
                      f'loss {tracker.loss_pct:5.2f} %', flush=True)
            return True
        GLib.timeout_add(1000, tick)
        threading.Thread(target=feedback_server,
                         args=(args.feedback_port, tracker, args.report_ms / 1000),
                         daemon=True).start()
        print(f'Feedback on UDP port {args.feedback_port}')

    print(f'Listening for H.264/RTP video on UDP port {args.port}')
    if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
        print('Could not start receiver pipeline.')
        pipeline.set_state(Gst.State.NULL)
        return
    try:
        loop.run()
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.set_state(Gst.State.NULL)


if __name__ == '__main__':
    main()
