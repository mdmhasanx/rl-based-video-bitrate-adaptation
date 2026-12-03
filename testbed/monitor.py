#!/usr/bin/env python3
"""Live web page with the bitrate, the capacity and the reward while a controller runs.

Open http://localhost:8050 in a browser. The page refreshes twice a second.

Watch the real stream (sender.py --log, link_emulator.py --log):

    python3 testbed/monitor.py --sender-log sender_dqn.csv --emulator-log emu_dqn.csv

    video     sender.py and receiver.py serve their video as MJPEG on ports 8061
              and 8062 (--view-port); the page shows both next to each other

    capacity  link_emulator.py log (rate_mbps every 0.1 s); without it, no capacity line
    bitrate   sender.py log: selected bitrate, and the bits received per decision
    reward    sender_dqn.rewards.csv, written by sender.py with simulator.py's
              formula once each decision's frames have passed their deadline
    delay     sender.py log: frame delay (send -> arrival) and deadline misses

Or watch a simulated episode in real time (no GStreamer needed):

    python3 testbed/monitor.py --simulate test/lg50_04.txt \\
        --model weights/dqn_packet_traces/seed_0/best.zip [--speed 2]
    python3 testbed/monitor.py --simulate test/lg50_04.txt --controller "2 Mbps"

The simulation uses the environment and network settings saved next to the
model (settings.json), the same as evaluate().
"""
import argparse
import csv
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


class Store:
    """Time series the page polls: decisions, capacity and rewards."""

    def __init__(self, title):
        self.lock = threading.Lock()
        self.title = title
        self.decisions = []   # [t, selected Mbps, received Mbps, delay ms or None, miss fraction]
        self.capacity = []    # [t, Mbps]
        self.quality = []    # [time, luma SSIM]
        self.rewards = []     # [t, reward]
        self.t0 = None
        self.run_settings = None
        self.start_from_trace = False
        self.deadline_ms = 100.0
        self.done = False
        self.video = {}       # {'sender': url or port, 'receiver': ...}; empty = no panels

    def rel(self, t):
        if self.t0 is None:
            self.t0 = t
        return round(t - self.t0, 3)

    def since(self, d, c, r, q=0):
        with self.lock:
            return {'title': self.title, 'deadline_ms': self.deadline_ms, 'done': self.done,
                    'video': self.video, 'started_at': self.t0, 'run_settings': self.run_settings,
                    'decisions': self.decisions[d:], 'capacity': self.capacity[c:],
                    'rewards': self.rewards[r:], 'quality': self.quality[q:]}


def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


class Tail:
    """Read the rows appended to a CSV since the last call."""

    def __init__(self, path):
        self.path, self.pos, self.header, self.partial = Path(path), 0, None, ''

    def rows(self):
        if not self.path.is_file():
            return []
        if self.path.stat().st_size < self.pos:          # file restarted
            self.pos, self.header, self.partial = 0, None, ''
        with self.path.open() as f:
            f.seek(self.pos)
            text = self.partial + f.read()
            self.pos = f.tell()
        lines = text.split('\n')
        self.partial = lines.pop()                        # incomplete last line
        out = []
        for row in csv.reader(lines):
            if not row:
                continue
            if self.header is None:
                self.header = row
                continue
            out.append(dict(zip(self.header, row)))
        return out


def follow_logs(store, sender_log, emulator_log, finished=None):
    """Testbed mode: poll the sender, reward and emulator logs."""
    sender = Tail(sender_log)
    rewards = Tail(Path(sender_log).with_suffix('.rewards.csv'))
    quality = Tail(Path(sender_log).with_suffix('.quality.csv'))
    emulator = Tail(emulator_log) if emulator_log else None
    pending_capacity = []
    while True:
        final_read = finished is not None and finished.is_set()
        new_c = emulator.rows() if emulator else []
        trace_ready = not store.start_from_trace or store.t0 is not None or bool(new_c)
        new_d = sender.rows() if trace_ready else []
        new_r = rewards.rows() if trace_ready else []
        new_q = quality.rows() if trace_ready else []
        with store.lock:
            if store.start_from_trace and store.t0 is None and new_c:
                store.t0 = number(new_c[0].get('wall_time'))
            for row in new_d:
                t = number(row.get('wall_time'))
                if t is None:
                    continue
                store.decisions.append([store.rel(t), number(row['bitrate_mbps']),
                                        number(row['recv_mbps']), number(row['delay_ms']),
                                        number(row['miss_fraction']), number(row.get('sent_mbps')), number(row.get('on_time_fps'))])
            if store.t0 is not None:
                for row in new_q:
                    t = number(row.get('wall_time'))
                    score = number(row.get('ssim'))
                    if t is not None and score is not None and t >= store.t0:
                        store.quality.append([store.rel(t), score])
                for row in new_r:
                    t = number(row.get('decision_time'))
                    if t is not None:
                        store.rewards.append([store.rel(t), number(row['reward'])])
            # The emulator usually starts first: keep only its rows from the
            # sender's first decision on, so both share the time axis.
            pending_capacity += new_c
            if store.t0 is not None:
                for row in pending_capacity:
                    t = number(row.get('wall_time'))
                    if t is not None and t >= store.t0 - 1:
                        store.capacity.append([store.rel(t), number(row['rate_mbps'])])
                pending_capacity = []
        if final_read:
            return
        if finished is None:
            time.sleep(0.25)
        else:
            finished.wait(0.25)


def simulate(store, trace_name, model_path, controller, speed, frame_seed):
    """Simulation mode: step StreamingEnv at real time (times --speed)."""
    sys.path.insert(0, str(PROJECT))
    import numpy as np
    from controllers import choose_action, make_oracle
    from simulator import StreamingEnv
    from utils import load_trace, trace_path

    settings_path = Path(model_path).parent / 'settings.json' if model_path else \
        PROJECT / 'weights' / 'dqn_packet_traces' / 'seed_0' / 'settings.json'
    cfg = json.loads(settings_path.read_text())
    cfg['data']['trace_directory'] = str(PROJECT / cfg['data'].get('root', cfg['data']['trace_directory']))
    path = Path(trace_name)
    if not path.is_file():
        path = trace_path(cfg, trace_name)
    trace = load_trace(cfg, path)
    model = None
    if controller == 'DQN':
        from stable_baselines3 import DQN
        model = DQN.load(model_path, device='cpu', custom_objects={
            'learning_rate': 0.0, 'lr_schedule': lambda _: 0.0,
            'exploration_schedule': lambda _: 0.0})
    env = StreamingEnv(trace, **cfg['environment'])
    oracle = make_oracle(env, cfg['oracle']) if controller == 'Current-capacity planning oracle' else None
    obs, _ = env.reset(seed=frame_seed)
    store.deadline_ms = 1000 * env.deadline
    store.t0 = 0.0
    start = time.time()
    while True:
        t = env.step_index * env.dt
        action = choose_action(controller, env, obs, model, oracle)
        obs, _, done, _, info = env.step(action)
        d = info['diagnostics']
        with store.lock:
            store.capacity.append([round(t, 3), trace.rate(t) / 1e6])
            store.decisions.append([round(t, 3), d['selected_bitrate_bps'] / 1e6,
                                    d['received_bits'] / env.dt / 1e6,
                                    1000 * env.latest_delay if env.delay_valid else None,
                                    info['missed_frames'] / info['due_frames'] if info['due_frames'] else 0.])
            for r in info['finalized_rewards']:
                store.rewards.append([round(r['decision_id'] * env.dt, 3), r['reward']])
        if done:
            store.done = True
            return
        wait = start + (t + env.dt) / speed - time.time()
        if wait > 0:
            time.sleep(wait)


class Handler(BaseHTTPRequestHandler):
    store = None

    def log_message(self, *args):
        pass

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == '/data':
            q = parse_qs(url.query)
            get = lambda k: int(q.get(k, ['0'])[0])   # noqa: E731
            body = json.dumps(self.store.since(get('d'), get('c'), get('r'), get('q'))).encode()
            kind = 'application/json'
        elif url.path in ('/', '/index.html'):
            body = (HERE / 'monitor.html').read_bytes()
            kind = 'text/html; charset=utf-8'
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sender-log', help='sender.py --log file (testbed mode)')
    ap.add_argument('--emulator-log', help='link_emulator.py --log file, for the capacity')
    ap.add_argument('--simulate', metavar='TRACE', help='e.g. test/lg50_04.txt (simulation mode)')
    ap.add_argument('--model', default=str(PROJECT / 'weights/dqn_packet_traces/seed_0/best.zip'))
    ap.add_argument('--controller', default='DQN',
                    help='simulation: DQN, "2 Mbps", "16 Mbps" or "Current-capacity planning oracle"')
    ap.add_argument('--speed', type=float, default=1.0, help='simulation: times real time')
    ap.add_argument('--frame-seed', type=int, default=5280)
    ap.add_argument('--port', type=int, default=8050)
    ap.add_argument('--sender-view', default='8061',
                    help='testbed: sender.py video stream, a port on this host or a full URL; "" = none')
    ap.add_argument('--receiver-view', default='8062',
                    help='testbed: receiver.py video stream, a port or a full URL '
                         '(e.g. http://192.168.1.13:8062/stream.mjpg); "" = none')
    ap.add_argument('--host', default='127.0.0.1', help='0.0.0.0 to view from another computer')
    a = ap.parse_args()
    if bool(a.sender_log) == bool(a.simulate):
        ap.error('give either --sender-log (testbed) or --simulate TRACE')

    if a.simulate:
        title = f'Simulation · {a.controller} · {Path(a.simulate).stem}'
        store = Store(title)
        target = lambda: simulate(store, a.simulate, a.model if a.controller == 'DQN' else None,   # noqa: E731
                                  a.controller, a.speed, a.frame_seed)
    else:
        title = f'Testbed · {Path(a.sender_log).stem}'
        store = Store(title)
        target = lambda: follow_logs(store, a.sender_log, a.emulator_log)   # noqa: E731
        store.video = {k: v for k, v in (('sender', a.sender_view),
                                         ('receiver', a.receiver_view)) if v}
    threading.Thread(target=target, daemon=True).start()

    Handler.store = store
    server = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f'{title}\nOpen http://localhost:{a.port}  (Ctrl-C to stop)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
