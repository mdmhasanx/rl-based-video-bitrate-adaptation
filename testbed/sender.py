#!/usr/bin/env python3
"""Preview a local video and stream H.264/RTP over UDP with adjustable bitrate.

Bitrate control (--mode):
    manual  type a bitrate in kbps (the original behaviour, default)
    dqn     the trained SB3 model (weights/<experiment>/seed_<n>/best.zip) picks
            a bitrate every decision_seconds (0.1 s), as in simulator.py
    fixed   constant --bitrate, logged the same way (baseline)

In dqn / fixed mode the sender probes receiver.py on --feedback-port, and the
receiver reports every 20 ms which frames arrived complete and when. From that
the sender builds the simulator's observation (StreamingEnv._observation):

    queue      bits of frames sent, not arrived and still within deadline
    age        how long the oldest of those frames has been waiting
    prev rate  the last selected bitrate
    rates      bits received per decision interval, last `history` intervals
    misses     fraction of frames that missed the deadline, last `history` intervals
    delay      mean frame delay (first packet send -> arrival) of frames reported in the last
               interval, and whether there was one (delay_feedback)

Frame delay starts at the first RTP packet send. Upstream capture and encoding
time are excluded. Everything is known
only up to the newest receiver report, so the state is up to one report
(20 ms) plus the one-way feedback delay old.

Receiver times are converted to the sender clock. On one machine (the
emulator setup) the clocks are the same. On two machines use NTP/chrony and
--clock same, or --clock probe to estimate the offset from the probes
(assumes a symmetric path).

    python3 sender.py --mode dqn --model ../weights/dqn_packet_traces/seed_0/best.zip \\
        --port 6000 --feedback-port 6005 --loop --log sender_dqn.csv
    python3 sender.py --mode fixed --bitrate 4000 --port 6000 --feedback-port 6005 --loop
"""
import argparse
import bisect
import collections
import csv
import json
import math
import socket
import threading
import time
from pathlib import Path

import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib

Gst.init(None)

import mjpeg  # noqa: E402  (testbed/mjpeg.py)

# Defaults for fixed mode without a model (config.py environment).
DEFAULT_ENVIRONMENT = {'decision_seconds': 0.1, 'deadline_seconds': 0.1, 'fps': 30.0,
                       'history': 4, 'bitrates_mbps': [2.0, 4.0, 9.0, 16.0], 'beta': 2.0,
                       'switching_weight': 0.1, 'delay_feedback': True}


def rtp_packets(info):
    if info.type & Gst.PadProbeType.BUFFER_LIST:
        buffers = info.get_buffer_list()
        return tuple(buffers.get(i) for i in range(buffers.length()))
    return (info.get_buffer(),)


SEND_RATE_WINDOW_SECONDS = 0.100


class SentFrames:
    """Track RTP frame send times and count outgoing bytes."""

    def __init__(self, references=None):
        self.references = references
        self.lock = threading.Lock()
        self.frames = collections.OrderedDict()  # RTP timestamp -> [first send time, bytes]
        self.send_samples = collections.deque()

    def on_buffers(self, pad, info):
        packets = rtp_packets(info)
        if self.references and packets:
            self.references.publish(pad, packets[0])
        now = time.time()
        with self.lock:
            sent_at = time.monotonic()
            total_bytes = 0
            for buf in packets:
                size = buf.get_size() + 28
                total_bytes += size
                if buf.get_size() < 12:
                    continue
                ts = int.from_bytes(buf.extract_dup(4, 4), 'big')
                frame = self.frames.setdefault(ts, [now, 0])
                frame[1] += size
            self.send_samples.append((sent_at, total_bytes))

        return Gst.PadProbeReturn.OK

    def sent_mbps(self):
        with self.lock:
            cutoff = time.monotonic() - SEND_RATE_WINDOW_SECONDS
            while self.send_samples and self.send_samples[0][0] <= cutoff:
                self.send_samples.popleft()
            sent_bytes = sum(size for _, size in self.send_samples)
        return sent_bytes * 8 / (1e6 * SEND_RATE_WINDOW_SECONDS)


class Feedback:
    """Probes for the RTT, and the receiver's reports of arrived frames."""

    def __init__(self, host, port, clock, probe_s=0.1):
        self.addr = (host, port)
        self.probe_s = probe_s
        self.clock = clock
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(0.01)
        self.lock = threading.Lock()
        self.rtts = collections.deque(maxlen=100)   # (rtt s, offset estimate s)
        self.offset = 0.0                           # receiver clock - sender clock
        self.arrivals = {}                          # rtp ts -> arrival (sender clock)
        self.reports = collections.deque(maxlen=500)  # (receiver time, bytes received), sender clock
        self.fps = 0.0
        self.loss_pct = 0.0
        threading.Thread(target=self._run, daemon=True).start()

    def last_rtt_ms(self):
        with self.lock:
            return 1000 * self.rtts[-1][0] if self.rtts else math.nan

    def report_time(self):
        with self.lock:
            return self.reports[-1][0] if self.reports else None

    def _run(self):
        sent, seq, next_probe = {}, 0, time.time()
        while True:
            now = time.time()
            if now >= next_probe:
                sent[seq] = now
                try:
                    self.sock.sendto(f'{seq}:{now:.6f}'.encode(), self.addr)
                except OSError:
                    pass
                seq += 1
                next_probe += self.probe_s
                for s in [s for s, t in sent.items() if now - t > 2]:
                    del sent[s]                     # lost probe
            try:
                data, _ = self.sock.recvfrom(65535)
            except (socket.timeout, ConnectionRefusedError, OSError):
                continue
            t = time.time()
            p = data.decode(errors='replace').split(':')
            try:
                if p[0] == 'P' and int(p[1]) in sent:
                    t0 = sent.pop(int(p[1]))
                    with self.lock:
                        self.rtts.append((t - t0, float(p[2]) - (t0 + t) / 2))
                        if self.clock == 'probe':   # offset from the fastest probe
                            self.offset = min(self.rtts)[1]
                elif p[0] == 'R':
                    t_r = float(p[1]) - self.offset
                    frames = [f.split('@') for f in p[5].split(',') if f]
                    with self.lock:
                        if self.reports and t_r <= self.reports[-1][0]:
                            continue                # reordered report
                        self.reports.append((t_r, int(p[2])))
                        self.fps, self.loss_pct = float(p[3]), float(p[4])
                        for ts, arr in frames:
                            self.arrivals.setdefault(int(ts), float(arr) - self.offset)
            except (IndexError, ValueError):
                pass

    def received_bits(self, start, end):
        """Bits that arrived between start and end (receiver reports, interpolated)."""
        with self.lock:
            reps = list(self.reports)
        if len(reps) < 2:
            return 0.0

        def at(t):
            if t <= reps[0][0]:
                return reps[0][1]
            for (t0, b0), (t1, b1) in zip(reps, reps[1:]):
                if t0 <= t <= t1:
                    return b0 + (b1 - b0) * (t - t0) / max(t1 - t0, 1e-9)
            return reps[-1][1]
        return 8 * max(0.0, at(end) - at(start))


class Controller:
    """Builds StreamingEnv's observation from real measurements and keeps the
    simulator's metrics (reward per decision with the same formula)."""

    def __init__(self, env, sent, feedback, policy, levels_mbps):
        self.env, self.sent, self.fb, self.policy = env, sent, feedback, policy
        self.levels = [b * 1e6 for b in levels_mbps]          # action -> bitrate
        bitrates = [b * 1e6 for b in env['bitrates_mbps']]    # normalisation, utility
        self.max = max(bitrates)
        reference = env.get('utility_reference_mbps')
        self.utility_reference = self.max if reference is None else reference * 1e6
        self.min = min(bitrates)
        self.dt, self.deadline = env['decision_seconds'], env['deadline_seconds']
        h = env['history']
        self.previous_rate = self.min
        self.rates = collections.deque([0.] * h, maxlen=h)
        self.misses = collections.deque([0.] * h, maxlen=h)
        self.latest_delay, self.delay_valid = 0., 0.
        self.horizon = None                       # sender time covered by reports
        self.classified = set()
        self.reported = set()
        self.decision_starts = []                 # start time of each decision
        self.decisions = []                       # dicts: rate, frames, delivered, ...
        self.frames_total = self.frames_missed = 0
        self.on_time_deadlines = collections.deque()

    def utility(self, rate):
        return math.log1p(rate / self.min) / math.log1p(self.utility_reference / self.min)

    def decision_of(self, t_send):
        k = bisect.bisect_right(self.decision_starts, t_send) - 1
        return k if k >= 0 else None

    def observe(self, now):
        horizon = self.fb.report_time()
        if horizon is None:
            horizon = now - self.dt
        horizon = min(horizon, now)
        previous = self.horizon if self.horizon is not None else horizon - self.dt
        with self.sent.lock:
            frames = list(self.sent.frames.items())
        arrivals = self.fb.arrivals

        # Frames whose deadline is now covered by the reports: on time or missed.
        due = missed = 0
        delays = []
        for ts, (t_send, size) in frames:
            arrival = arrivals.get(ts)
            if arrival is not None and ts not in self.reported and arrival <= horizon:
                self.reported.add(ts)
                delays.append(arrival - t_send)
            if ts in self.classified or t_send + self.deadline > horizon:
                continue
            self.classified.add(ts)
            on_time = arrival is not None and arrival - t_send < self.deadline
            due += 1
            missed += not on_time
            if on_time:
                self.on_time_deadlines.append(t_send + self.deadline)
            k = self.decision_of(t_send)
            if k is not None:
                d = self.decisions[k]
                d['frames'] += 1
                d['on_time'] += on_time
                d['bits'] += 8 * size
        while self.on_time_deadlines and self.on_time_deadlines[0] <= horizon - 1:
            self.on_time_deadlines.popleft()
        self.frames_total += due
        self.frames_missed += missed

        # Queue: sent, not yet arrived or expired at the report time.
        pending = [(t_send, size) for ts, (t_send, size) in frames
                   if t_send <= horizon < t_send + self.deadline
                   and not (ts in arrivals and arrivals[ts] <= horizon)]
        queue_bits = 8 * sum(s for _, s in pending)
        age = horizon - min(t for t, _ in pending) if pending else 0.

        self.rates.append(self.fb.received_bits(previous, horizon) / max(horizon - previous, 1e-3))
        self.misses.append(missed / due if due else 0.)
        self.latest_delay = sum(delays) / len(delays) if delays else 0.
        self.delay_valid = float(bool(delays))
        self.horizon = horizon

        obs = [queue_bits / (self.max * self.deadline), age / self.deadline,
               self.previous_rate / self.max, *[r / self.max for r in self.rates],
               *self.misses]
        if self.env['delay_feedback']:
            obs += [self.latest_delay / self.deadline, self.delay_valid]
        return obs, dict(queue_mbit=queue_bits / 1e6, age_ms=1000 * age,
                         recv_mbps=self.rates[-1] / 1e6, miss=self.misses[-1],
                         delay_ms=1000 * self.latest_delay if delays else math.nan,
                         report_lag_ms=1000 * (now - horizon))

    def decide(self, now):
        obs, info = self.observe(now)
        action = self.policy(obs)
        rate = self.levels[action]
        first = not self.decisions
        switch = 0. if first else self.env['switching_weight'] * abs(
            self.utility(rate) - self.utility(self.previous_rate))
        self.decision_starts.append(now)
        self.decisions.append({'rate': rate, 'switch': switch, 'frames': 0,
                               'on_time': 0, 'bits': 0})
        self.previous_rate = rate
        return action, rate, obs, info

    def reward(self, d):
        """simulator.py's reward: p*utility(encoded rate) - beta*(1-p) - switching."""
        p = d['on_time'] / d['frames']
        encoded = min(self.max, d['bits'] * self.env['fps'] / d['frames'])   # measured bitrate
        return p * self.utility(encoded) - self.env['beta'] * (1 - p) - d['switch'], p

    def finalized(self):
        """Decisions whose frames are all classified since the last call:
        [(decision start time, selected bitrate, reward, on-time fraction)]."""
        done = []
        k = getattr(self, '_next_final', 0)
        while (k + 1 < len(self.decisions) and self.horizon is not None
               and self.decision_starts[k + 1] + self.deadline <= self.horizon):
            d = self.decisions[k]
            if d['frames']:
                r, p = self.reward(d)
                done.append((self.decision_starts[k], d['rate'], r, p))
            k += 1
        self._next_final = k
        return done

    def summary(self, duration):
        """Same columns as evaluate.py's summary (decisions with classified frames)."""
        rewards = [self.reward(d)[0] for d in self.decisions if d['frames']]
        switches = sum(a['rate'] != b['rate'] for a, b in zip(self.decisions, self.decisions[1:]))
        return {
            'Reward/decision': sum(rewards) / len(rewards) if rewards else math.nan,
            'Deadline misses (%)': 100 * self.frames_missed / max(self.frames_total, 1),
            'Frames': self.frames_total,
            'Mean bitrate (Mbps)': (sum(d['rate'] for d in self.decisions)
                                    / max(len(self.decisions), 1) / 1e6),
            'Switches/s': switches / max(duration, 1e-9),
        }


def load_policy(model_path):
    """SB3 checkpoint + the environment settings saved next to it by train.py."""
    import sys
    import numpy as np
    from stable_baselines3 import DQN

    # The checkpoint pickles references to the project's modules (simulator, dqn).
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    model_path = Path(model_path).expanduser()
    settings = json.loads((model_path.parent / 'settings.json').read_text())
    model = DQN.load(model_path, device='cpu', custom_objects={
        'learning_rate': 0.0, 'lr_schedule': lambda _: 0.0, 'exploration_schedule': lambda _: 0.0})

    def policy(obs):
        return int(model.predict(np.asarray(obs, dtype=np.float32), deterministic=True)[0])
    environment = settings['environment']
    if model.action_space.n != len(environment['bitrates_mbps']):
        raise ValueError(f"Checkpoint action count does not match settings.json: {model_path}")
    return environment, policy


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--video', default='capture4k_30fps_Aug_07_2026.mkv')
    parser.add_argument('--host', default='127.0.0.1', help='Receiver computer IP')
    parser.add_argument('--port', type=int, default=1234)
    parser.add_argument('--bitrate', type=int, default=2000,
                        help='Initial bitrate in kbps (fixed mode: the bitrate)')
    parser.add_argument('--mode', choices=['manual', 'dqn', 'fixed'], default='manual')
    parser.add_argument('--model', help='SB3 checkpoint, e.g. weights/<experiment>/seed_0/best.zip')
    parser.add_argument('--feedback-port', type=int, default=5005)
    parser.add_argument('--clock', choices=['same', 'probe'], default='same',
                        help='same: sender and receiver clocks agree (one machine, or NTP); '
                             'probe: estimate the offset from the probes')
    parser.add_argument('--log', default='sender_log.csv')
    parser.add_argument('--duration', type=float, default=0, help='stop after N s (0 = no limit)')
    parser.add_argument('--loop', action='store_true', help='restart the video at the end')
    parser.add_argument('--no-preview', action='store_true')
    parser.add_argument('--view-port', type=int, default=8061,
                        help='MJPEG stream of the source video for monitor.py (0 = off)')
    parser.add_argument('--x264', default='intra-refresh=true',
                        help='extra x264enc properties (dqn/fixed modes). intra-refresh spreads '
                             'the I-frame over many frames; a full I-frame every second is several '
                             'times a normal frame and would miss the 100 ms deadline. "" for plain x264.')
    parser.add_argument('--quality-dir', help='local reference-frame directory for SSIM')
    args = parser.parse_args()
    if args.mode == 'dqn' and not args.model:
        parser.error('--mode dqn needs --model')

    video = Path(args.video).expanduser().resolve()
    if not video.is_file():
        parser.error(f'Video not found: {video}')

    env, policy = dict(DEFAULT_ENVIRONMENT), None
    if args.mode == 'dqn':
        env, policy = load_policy(args.model)
        levels = env['bitrates_mbps']
    elif args.mode == 'fixed':
        levels = [args.bitrate / 1000]
        policy = lambda obs: 0   # noqa: E731
    fps = int(round(env['fps']))
    start_kbps = args.bitrate if args.mode != 'dqn' else int(min(env['bitrates_mbps']) * 1000)
    x264 = args.x264 if args.mode != 'manual' else ''

    # The local preview is decoded source video, BEFORE H.264 compression.
    # Both preview and network stream are paced to 30 FPS.
    preview = '' if args.no_preview else 't. ! queue ! videoconvert ! autovideosink sync=true '
    view = f't. ! {mjpeg.branch("view")} ' if args.view_port else ''
    pipeline = Gst.parse_launch(
        f'filesrc location="{video}" ! decodebin ! videoconvert ! '
        f'videoscale ! videorate ! '
        f'video/x-raw,format=I420,width=1280,height=720,framerate={fps}/1 ! '
        f'tee name=t '
        f'{preview}'
        f'{view}'
        f't. ! queue ! x264enc name=encoder tune=zerolatency '
        f'speed-preset=ultrafast key-int-max={fps} bitrate={start_kbps} {x264} ! '
        f'h264parse ! rtph264pay pt=96 config-interval=1 ! '
        # identity does the real-time pacing (instead of udpsink sync=true), so
        # the probe on its src pad sees the time each packet is actually sent
        f'identity name=paced sync=true ! '
        f'udpsink name=sink host={args.host} port={args.port} sync=false async=false'
    )
    encoder = pipeline.get_by_name('encoder')
    if args.view_port:
        mjpeg.MjpegServer(args.view_port).attach(pipeline, 'view')
        print(f'Sender video for the monitor: http://localhost:{args.view_port}/stream.mjpg', flush=True)
    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()

    def on_bus_message(_bus, message):
        if message.type == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            print(f'GStreamer error: {err}\n{debug}', flush=True)
            loop.quit()
        elif message.type == Gst.MessageType.EOS:
            print('End of video.', flush=True)
            loop.quit()
        elif message.type == Gst.MessageType.SEGMENT_DONE:
            # --loop: jump back to the start WITHOUT flushing, so running time
            # keeps counting and the identity keeps pacing at real time.
            pipeline.seek(1.0, Gst.Format.TIME, Gst.SeekFlags.SEGMENT,
                          Gst.SeekType.SET, 0, Gst.SeekType.NONE, -1)

    bus.connect('message', on_bus_message)

    logf = controller = None
    if args.mode == 'manual':
        def input_loop():
            while True:
                try:
                    value = input('Enter bitrate (kbps), e.g. 500, 1000, 2000, 4000: ').strip()
                except (EOFError, KeyboardInterrupt):
                    break
                try:
                    bitrate = int(value)
                    if not 100 <= bitrate <= 20000:
                        raise ValueError()
                except ValueError:
                    print('Enter a whole number between 100 and 20000.')
                    continue

                # Apply the change on the GStreamer main-loop thread.
                def update():
                    encoder.set_property('bitrate', bitrate)
                    print(f'Encoder target bitrate: {bitrate} kbps', flush=True)
                    return False
                GLib.idle_add(update)

        threading.Thread(target=input_loop, daemon=True).start()
    else:
        references = None
        if args.quality_dir:
            from quality import SenderReferences
            references = SenderReferences(args.quality_dir)
            encoder.get_static_pad('sink').add_probe(Gst.PadProbeType.BUFFER, references.capture)
        sent = SentFrames(references)
        pipeline.get_by_name('paced').get_static_pad('src').add_probe(
            Gst.PadProbeType.BUFFER | Gst.PadProbeType.BUFFER_LIST,
            sent.on_buffers)
        fb = Feedback(args.host, args.feedback_port, args.clock)
        controller = Controller(env, sent, fb, policy, levels)
        logf = open(args.log, 'w', newline='')
        log = csv.writer(logf)
        log.writerow(['wall_time', 'action', 'bitrate_mbps', 'sent_mbps', 'recv_mbps',
                      'queue_mbit', 'age_ms', 'miss_fraction', 'delay_ms', 'rtt_ms',
                      'report_lag_ms', 'fps', 'rtp_loss_pct', 'mode', 'observation', 'on_time_fps'])
        # Rewards arrive once all of a decision's frames have passed their deadline
        # (about decision_seconds + deadline_seconds + the report lag later).
        rewardf = open(Path(args.log).with_suffix('.rewards.csv'), 'w', newline='')
        rewards_log = csv.writer(rewardf)
        rewards_log.writerow(['decision_time', 'bitrate_mbps', 'reward', 'on_time_fraction'])
        state = {'t_start': None, 'printed': 0.}
        print(f"mode={args.mode} bitrates (Mbps): {env['bitrates_mbps']}, "
              f"decision every {env['decision_seconds']} s", flush=True)

        def control():
            now = time.time()
            if state['t_start'] is None:
                if not sent.frames:
                    return True                     # wait for the first frame
                state['t_start'] = now
            sent_mbps = sent.sent_mbps()
            action, rate, obs, info = controller.decide(now)
            encoder.set_property('bitrate', int(rate / 1000))
            log.writerow([f'{now:.3f}', action, rate / 1e6, f'{sent_mbps:.3f}',
                          f"{info['recv_mbps']:.3f}", f"{info['queue_mbit']:.4f}",
                          f"{info['age_ms']:.1f}", f"{info['miss']:.3f}", f"{info['delay_ms']:.1f}",
                          f'{fb.last_rtt_ms():.1f}', f"{info['report_lag_ms']:.1f}",
                          f'{fb.fps:.1f}', f'{fb.loss_pct:.2f}', args.mode,
                          ' '.join(f'{v:.4f}' for v in obs), len(controller.on_time_deadlines)])
            logf.flush()
            for t, b, r, p in controller.finalized():
                rewards_log.writerow([f'{t:.3f}', b / 1e6, f'{r:.4f}', f'{p:.3f}'])
            rewardf.flush()
            if now - state['printed'] >= 1:
                state['printed'] = now
                print(f"bitrate {rate / 1e6:5.1f} | sent {sent_mbps:6.2f} | recv "
                      f"{info['recv_mbps']:6.2f} Mbps | miss {100 * info['miss']:5.1f} % | "
                      f"delay {info['delay_ms']:6.1f} ms | {fb.fps:4.1f} fps", flush=True)
            # forget old frames
            with sent.lock:
                while sent.frames and next(iter(sent.frames.values()))[0] < now - 5:
                    ts, _ = sent.frames.popitem(last=False)
                    controller.classified.discard(ts)
                    controller.reported.discard(ts)
                    fb.arrivals.pop(ts, None)
            if args.duration and now - state['t_start'] >= args.duration:
                loop.quit()
            return True

        GLib.timeout_add(int(round(env['decision_seconds'] * 1000)), control)

    print(f'Streaming {video.name} to {args.host}:{args.port}')
    if args.loop:
        # Segment seek: the demuxer posts SEGMENT_DONE instead of EOS at the end.
        # The sinks don't preroll (async=false), so wait in PAUSED until data
        # reaches the pacing identity (decodebin is linked by then), then seek.
        first = threading.Event()

        def on_first(_pad, _info):
            first.set()
            return Gst.PadProbeReturn.REMOVE
        pipeline.get_by_name('paced').get_static_pad('sink').add_probe(
            Gst.PadProbeType.BUFFER | Gst.PadProbeType.BUFFER_LIST, on_first)
        pipeline.set_state(Gst.State.PAUSED)
        first.wait(10)
        if not pipeline.seek(1.0, Gst.Format.TIME, Gst.SeekFlags.FLUSH | Gst.SeekFlags.SEGMENT,
                             Gst.SeekType.SET, 0, Gst.SeekType.NONE, -1):
            print('Warning: segment seek failed, the video will not loop.', flush=True)
    if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
        print('Could not start sender pipeline.')
        pipeline.set_state(Gst.State.NULL)
        return
    try:
        loop.run()
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.set_state(Gst.State.NULL)
        if logf:
            logf.close()
            rewardf.close()
        if controller and state['t_start']:
            summary = controller.summary(time.time() - state['t_start'])
            summary['Deadline starts at'] = 'first RTP packet send'
            print('\n' + '\n'.join(f'{k:>22}: {v:.3f}' if isinstance(v, float) else
                                   f'{k:>22}: {v}' for k, v in summary.items()))
            Path(args.log).with_suffix('.summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
