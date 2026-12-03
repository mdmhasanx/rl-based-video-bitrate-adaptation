#!/usr/bin/env python3
"""
Userspace link emulator that replays a capacity trace AND a packet trace
(per-packet delay and loss from packet_trace.py), Mahimahi-style. No sudo, no tc.

It sits between sender.py and receiver.py as a UDP relay:

    sender.py --host <emulator> --port 6000 --feedback-port 6005
        |  video (RTP) and latency probes
        v
    link_emulator.py   (bottleneck queue at C(t), drop-tail at --latency ms,
        |               then radio delay + loss from the packet trace)
        v
    receiver.py        (video on 1234, probe replies on 5005)

Probe replies from receiver.py are sent straight back to the sender. Because the
probes go through the same queue as the video, the RTT the DQN sees includes
the queuing delay plus the measured radio delay, as in StreamingEnv.

Per packet (size B bytes, arriving at time a):
    start   = max(a, link busy until)
    depart  = start + (B + 28) * 8 / C(start)          bottleneck, FIFO
    depart - a > latency          -> dropped (queue full, like tbf)
    lost with the bin's loss rate -> dropped (radio loss)
    deliver = depart + radio delay, kept in order       (RLC in-order delivery)

Radio delay and loss come from the packet trace on the capacity trace's time
axis (t_s), so both stay aligned:
    --packets <run>_packets.csv : empirical: each packet gets the delay of a
                                  random delivered probe packet from the same bin,
                                  and is lost with the probe loss rate over a
                                  1 s window around it (--loss-window)
    --bins <run>_bins.csv       : each packet gets the bin's mean delay and loss rate
    neither                     : capacity only

    python3 link_emulator.py --trace traces_100ms/test/lg100_04.txt \
        --packets packet_traces_100ms/lg100_04_packets.csv --loop
    python3 receiver.py
    python3 sender.py --mode dqn --model ../weights/dqn_packet_traces/seed_0/best.zip --port 6000 --feedback-port 6005 --loop

On two machines run the emulator on the sender and point --dst-host at the receiver.
"""
import argparse
import csv
import heapq
import os
import random
import select
import signal
import socket
import time

import numpy as np

HDR = 28  # IP + UDP header bytes, so capacity is comparable to tc / the traces


def load_capacity(path, scale):
    d = np.loadtxt(path)
    t, c = d[:, 0], d[:, 1] * scale
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.1
    return t[0], dt, np.maximum(c, 0.01)


class RadioTrace:
    """Per-bin delay samples and loss rate, indexed like the capacity trace."""

    def __init__(self, t0, dt, n, bins=None, packets=None, loss_window=1.0):
        self.t0, self.dt, self.n = t0, dt, n
        self.loss = np.zeros(n)
        self.delays = [None] * n
        if packets:
            rows = list(csv.DictReader(open(packets)))
            per_bin = [[] for _ in range(n)]
            sent, lost = np.zeros(n), np.zeros(n)
            for r in rows:
                k = int((float(r['t_s']) - t0) // dt)
                if 0 <= k < n:
                    sent[k] += 1
                    if r['lost'] in ('1', '1.0', 'True'):
                        lost[k] += 1
                    elif r['delay_ms'] not in ('', 'nan'):
                        # a few runs have small negative one-way delays (clock offset
                        # between the NLMT client and server); clamp them to 0
                        per_bin[k].append(max(0.0, float(r['delay_ms'])))
            self.sent_lost = (sent, lost)
            self.delays = [np.array(v) if v else None for v in per_bin]
        elif bins:
            rows = list(csv.DictReader(open(bins)))
            sent, lost = np.zeros(n), np.zeros(n)
            for r in rows:
                k = int(round((float(r['t_s']) - t0) / dt))
                if 0 <= k < n:
                    sent[k] += float(r['sent'] or 0)
                    lost[k] += float(r['lost'] or 0)
                    if r['d_mean_ms'] not in ('', 'nan'):
                        self.delays[k] = np.array([float(r['d_mean_ms'])])
            self.sent_lost = (sent, lost)
        if packets or bins:
            # loss rate over a sliding window (default 1 s): with one probe per
            # 100 ms, a single lost probe would otherwise drop a whole 0.1 s of video
            sent, lost = self.sent_lost
            w = max(1, int(round(loss_window / dt)))
            ss = np.convolve(sent, np.ones(w), 'same')
            ll = np.convolve(lost, np.ones(w), 'same')
            mean_loss = lost.sum() / max(sent.sum(), 1)
            # time where the probe sender was not running: the run's mean loss
            self.loss = np.where(ss > 0, ll / np.maximum(ss, 1), mean_loss)
        # bins without any delivered probe reuse the nearest earlier bin (or later at the start)
        last = next((d for d in self.delays if d is not None), np.array([0.0]))
        for k in range(n):
            if self.delays[k] is None:
                self.delays[k] = last
            else:
                last = self.delays[k]

    def sample(self, k):
        d = self.delays[k]
        delay = d[random.randrange(len(d))] if len(d) > 1 else d[0]
        return delay / 1000.0, random.random() < self.loss[k]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trace', required=True, help='capacity trace (time s, Mbps)')
    ap.add_argument('--packets', help='<run>_packets.csv from packet_trace.py (empirical delay/loss)')
    ap.add_argument('--bins', help='<run>_bins.csv from packet_trace.py (per-bin mean delay/loss)')
    ap.add_argument('--loss-window', type=float, default=1.0,
                    help='seconds over which probe losses are averaged into a loss rate')
    ap.add_argument('--no-radio', action='store_true', help='ignore delay/loss, capacity only')
    ap.add_argument('--latency', type=float, default=300, help='queue limit in ms (training: 300)')
    ap.add_argument('--scale', type=float, default=1.0, help='multiply the capacity')
    ap.add_argument('--loop', action='store_true', help='repeat the trace')
    ap.add_argument('--start-on-video', action='store_true', help='start the trace with the first video packet')
    ap.add_argument('--hold-final', action='store_true', help='keep the final capacity after the trace ends')
    ap.add_argument('--listen', default='0.0.0.0')
    ap.add_argument('--video-port', type=int, default=6000)
    ap.add_argument('--probe-port', type=int, default=6005)
    ap.add_argument('--dst-host', default='127.0.0.1', help='receiver.py host')
    ap.add_argument('--dst-video-port', type=int, default=1234)
    ap.add_argument('--dst-probe-port', type=int, default=5005)
    ap.add_argument('--log', default='emulator_log.csv')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)

    t_first, dt, cap = load_capacity(a.trace, a.scale)
    n = len(cap)
    radio = None
    if not a.no_radio and (a.packets or a.bins):
        radio = RadioTrace(t_first, dt, n, bins=a.bins, packets=a.packets,
                           loss_window=a.loss_window)
    latency = a.latency / 1000.0

    vin = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    vin.bind((a.listen, a.video_port))
    pin = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    pin.bind((a.listen, a.probe_port))
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)     # video + probes to receiver
    out.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 << 20)
    for s in (vin, pin, out):
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        s.setblocking(False)
    video_dst = (a.dst_host, a.dst_video_port)
    probe_dst = (a.dst_host, a.dst_probe_port)
    probe_client = None                                        # where replies go back to

    src = 'packets' if a.packets else 'bins' if a.bins else 'none'
    print(f'emulating {os.path.basename(a.trace)}: {n} x {dt:.3f} s, mean {cap.mean():.2f} Mbps, '
          f'queue {a.latency:.0f} ms, radio delay/loss: {src if radio else "off"}', flush=True)
    if radio:
        dmean = np.mean([d.mean() for d in radio.delays])
        print(f'  radio: mean delay {dmean:.1f} ms, mean loss {100 * radio.loss.mean():.2f} %',
              flush=True)
    print(f'  sender -> :{a.video_port} (video), :{a.probe_port} (probes); '
          f'receiver at {a.dst_host}:{a.dst_video_port}/{a.dst_probe_port}', flush=True)

    logf = open(a.log, 'w', newline='')
    log = csv.writer(logf)
    log.writerow(['wall_time', 'trace_time', 'rate_mbps', 'in_pkts', 'out_pkts',
                  'queue_drops', 'radio_losses', 'queue_delay_ms', 'radio_delay_ms'])
    stat = dict(inp=0, out=0, qd=0, rl=0, qsum=0.0, rsum=0.0, nd=0)

    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    t0 = time.monotonic()
    wall0 = time.time()
    busy_until = t0
    last_deliver = t0
    heap = []                                                  # (deliver_time, seq, data, dst)
    seq = 0
    started = not a.start_on_video
    next_log = t0 + dt if started else float("inf")

    def bin_at(t):
        k = int((t - t0) / dt)
        if not a.loop and k >= n:
            return n - 1 if a.hold_final else None
        return k % n

    try:
        while True:
            now = time.monotonic()
            # ---- deliver what is due
            while heap and heap[0][0] <= now:
                _, _, data, dst = heapq.heappop(heap)
                try:
                    out.sendto(data, dst)
                except BlockingIOError:
                    pass
                stat['out'] += 1
            # ---- periodic log
            if now >= next_log:
                k = bin_at(now - 1e-9)
                if k is None:
                    break
                nd = max(stat['nd'], 1)
                log.writerow([f'{wall0 + (now - t0):.3f}', f'{t_first + k * dt:.3f}',
                              f'{cap[k]:.4f}', stat['inp'], stat['out'], stat['qd'], stat['rl'],
                              f"{1000 * stat['qsum'] / nd:.2f}", f"{1000 * stat['rsum'] / nd:.2f}"])
                logf.flush()
                stat.update(inp=0, out=0, qd=0, rl=0, qsum=0.0, rsum=0.0, nd=0)
                next_log += dt
            # ---- wait for packets or the next event
            wake = min(heap[0][0] if heap else now + 0.01, next_log)
            r, _, _ = select.select([vin, pin, out], [], [], max(0.0, min(wake - now, 0.01)))
            now = time.monotonic()
            for sock in r:
                while True:
                    try:
                        data, addr = sock.recvfrom(65535)
                    except BlockingIOError:
                        break
                    if sock is out:                          # probe reply from receiver
                        if probe_client:
                            pin.sendto(data, probe_client)
                        continue
                    if sock is pin:
                        probe_client = addr
                    if not started:
                        if sock is pin:
                            out.sendto(data, probe_dst)
                            continue
                        t0 = busy_until = last_deliver = now
                        wall0 = time.time()
                        next_log = now
                        started = True
                    dst = video_dst if sock is vin else probe_dst
                    stat['inp'] += 1
                    k = bin_at(now)
                    if k is None:
                        continue
                    start = max(now, busy_until)
                    ks = bin_at(start)
                    c = cap[ks if ks is not None else k]
                    depart = start + (len(data) + HDR) * 8 / (c * 1e6)
                    if depart - now > latency:
                        stat['qd'] += 1                      # queue full: drop-tail
                        continue
                    busy_until = depart
                    rdelay, lost = (0.0, False)
                    if radio:
                        kd = bin_at(depart)
                        rdelay, lost = radio.sample(kd if kd is not None else k)
                    if lost:
                        stat['rl'] += 1
                        continue
                    deliver = max(depart + rdelay, last_deliver)  # in order
                    last_deliver = deliver
                    stat['qsum'] += depart - now
                    stat['rsum'] += rdelay
                    stat['nd'] += 1
                    seq += 1
                    heapq.heappush(heap, (deliver, seq, data, dst))
    except KeyboardInterrupt:
        pass
    finally:
        logf.close()
        print('\nemulator stopped', flush=True)


if __name__ == '__main__':
    main()
