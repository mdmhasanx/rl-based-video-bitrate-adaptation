"""Local dashboard for restarting the testbed with a selected controller."""
import argparse
import json
from urllib.parse import urlparse, parse_qs
import os
import signal
import subprocess
import threading
from pathlib import Path
from tempfile import mkdtemp

from monitor import Handler, PROJECT, Store, ThreadingHTTPServer, follow_logs

MODES = dict(dqn="DQN (switch penalty 0.1)", dqn03="DQN (switch penalty 0.3)", dqn7="DQN (7 actions, switch penalty 0.6)", fixed2000="Fixed 2 Mbps", fixed4000="Fixed 4 Mbps",
             fixed9000="Fixed 9 Mbps", fixed16000="Fixed 16 Mbps")


SEVEN_ACTION_CHECKPOINT = PROJECT / "weights/dqn_100ms_7actions_switching_06/seed_0/best.zip"

TRACE_DIR = PROJECT / "data/traces_sampled_capacity_every_100ms/test"

DEMO_DIR = TRACE_DIR.parent / "demo"

def traces():
    return {p.stem: p for folder in (DEMO_DIR, TRACE_DIR) for p in sorted(folder.glob("*.txt"))}


class LiveHandler(Handler):
    lock = threading.Lock()
    process = None
    logfile = None

    @classmethod
    def stop(cls):
        if cls.process is not None:
            if cls.process.poll() is None:
                try:
                    os.killpg(cls.process.pid, signal.SIGTERM)
                    cls.process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    os.killpg(cls.process.pid, signal.SIGKILL)
                    cls.process.wait()
                except ProcessLookupError:
                    pass
            cls.process = None
        if cls.logfile:
            cls.logfile.close()
            cls.logfile = None

    @classmethod
    def start(cls, mode, trace="lg50_04", duration=60, loop=False):
        cls.stop()
        output = Path(mkdtemp(prefix="live_run.", dir=PROJECT / "testbed_runs"))
        cls.logfile = (output / "run.log").open("w")
        cls.process = subprocess.Popen(
            ["bash", str(PROJECT / "run_testbed.sh"), trace, mode],
            env={**os.environ, "OUT": str(output), "MONITOR": "0", "DURATION": str(0 if loop else duration),
                 "LOOP_DEMO_TRACE": str(int(loop))},
            stdout=cls.logfile, stderr=subprocess.STDOUT, start_new_session=True,
        )
        store = Store(f"Live testbed · {MODES[mode]} · {trace}")
        store.video = {"sender": "8061", "receiver": "8062"}
        store.start_from_trace = traces()[trace].parent == DEMO_DIR
        store.run_settings = {"duration": duration, "loop": loop}
        cls.store = store
        tag = f"{mode}_{trace}"
        finished = threading.Event()
        log_reader = threading.Thread(target=follow_logs, args=(
            store, output / f"tx_{tag}.csv", output / f"emu_{tag}.csv", finished
        ), daemon=True)
        log_reader.start()

        def watch(process):
            code = process.wait()
            finished.set()
            log_reader.join()
            with store.lock:
                store.done = True
                if code:
                    store.title = f"{MODES[mode]} stopped (exit {code}) · {output.name}/run.log"

        threading.Thread(target=watch, args=(cls.process,), daemon=True).start()

    def do_GET(self):
        url = urlparse(self.path)
        if url.path != "/traces":
            return super().do_GET()
        available = traces()
        trace = parse_qs(url.query).get("trace", [None])[0]
        if trace is None:
            data = list(available)
        elif trace in available:
            points = [list(map(float, line.split())) for line in available[trace].read_text().splitlines() if line.strip()]
            data = points
        else:
            return self.send_error(404)
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.headers.get("Origin") != "http://localhost:8050" or self.headers.get("X-Testbed-Control") != "1":
            return self.send_error(403)
        url = urlparse(self.path)
        mode = url.path.removeprefix("/run/")
        trace = parse_qs(url.query).get("trace", ["lg50_04"])[0]
        if not self.path.startswith("/run/") or mode not in MODES or trace not in traces():
            return self.send_error(400, "Unknown controller")
        if mode == "dqn7" and not (
            SEVEN_ACTION_CHECKPOINT.is_file()
            and SEVEN_ACTION_CHECKPOINT.with_name("settings.json").is_file()
        ):
            message = b"Train the 7-action model and copy best.zip and settings.json into V3 first."
            self.send_response(409)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(message)))
            self.end_headers()
            self.wfile.write(message)
            return
        query = parse_qs(url.query)
        duration = query.get("duration", ["60"])[0]
        if trace == "baseline_20s":
            duration = "20"
        if duration not in ("20", "30", "60", "180"):
            return self.send_error(400, "Invalid run duration")
        loop = query.get("loop", ["0"])[0] == "1"
        with self.lock:
            self.start(mode, trace, int(duration), loop)
        self.send_response(204)
        self.end_headers()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", choices=MODES, default="dqn")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", 8050), LiveHandler)
    try:
        LiveHandler.start(args.initial)
        print("http://localhost:8050", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        LiveHandler.stop()
        server.server_close()
