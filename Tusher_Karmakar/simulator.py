"""Event-time FIFO service with action-attributed, asynchronously finalized rewards."""
from __future__ import annotations

import csv
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import simpy
from gymnasium import spaces

EPS = 1e-10


@dataclass(frozen=True)
class CapacityTrace:
    rates_bps: tuple[float, ...]
    bin_seconds: float = 0.5
    name: str = "constant"

    def __post_init__(self):
        if not self.rates_bps or self.bin_seconds <= 0:
            raise ValueError("Trace must contain rates and a positive bin duration")
        if any(not math.isfinite(x) or x < 0 for x in self.rates_bps):
            raise ValueError("Service rates must be finite and nonnegative")

    @property
    def duration(self):
        return len(self.rates_bps) * self.bin_seconds

    def rate(self, time):
        # Explicit final-frame tail assumption: hold the last rate after recording ends.
        index = min(int(math.floor((time + EPS) / self.bin_seconds)), len(self.rates_bps) - 1)
        return self.rates_bps[index]

    def next_boundary(self, time):
        index = int(math.floor((time + EPS) / self.bin_seconds)) + 1
        return index * self.bin_seconds if index < len(self.rates_bps) else math.inf

    @classmethod
    def from_csv(cls, path):
        """Load a capacity trace from CSV or two-column TXT."""

        path = Path(path)

        if path.suffix.lower() == ".txt":
            # TXT columns: time in seconds, capacity in Mbps.
            values = np.loadtxt(path, ndmin=2)

            if values.shape[1] != 2:
                raise ValueError(
                    f"{path.name}: expected two columns "
                    "(time_seconds, capacity_Mbps)"
                )

            times = values[:, 0]
            capacities_mbps = values[:, 1]

        elif path.suffix.lower() == ".csv":
            with path.open() as handle:
                reader = csv.DictReader(handle)

                required = {"t_s", "C_mbps"}
                if not required.issubset(reader.fieldnames or []):
                    raise ValueError(
                        f"{path.name}: CSV requires t_s and C_mbps columns"
                    )

                rows = list(reader)

            times = np.array(
                [float(row["t_s"]) for row in rows]
            )
            capacities_mbps = np.array(
                [float(row["C_mbps"]) for row in rows]
            )

        else:
            raise ValueError("Supported trace formats are .txt and .csv")

        if len(times) < 2:
            raise ValueError(
                f"{path.name}: at least two samples are required"
            )

        if (
            not np.isfinite(times).all()
            or not np.isfinite(capacities_mbps).all()
            or np.any(capacities_mbps < 0)
        ):
            raise ValueError(
                f"{path.name}: timestamps and capacities must be finite, "
                "and capacities must be nonnegative"
            )

        spacing = float(times[1] - times[0])

        if spacing <= 0 or not np.allclose(
            np.diff(times),
            spacing,
            rtol=0,
            atol=1e-7,
        ):
            raise ValueError(
                f"{path.name}: timestamps must be uniformly spaced "
                "and increasing"
            )

        # CapacityTrace starts at simulation time zero.
        # The spacing determines each capacity bin's duration.
        return cls(
            rates_bps=tuple(capacities_mbps * 1e6),
            bin_seconds=spacing,
            name=path.stem,
        )


@dataclass
class Frame:
    id: int
    decision: int
    generated: float
    deadline: float
    size: float
    remaining: float
    status: str = "pending"
    completion: float | None = None


class StreamingEnv(gym.Env):
    """Gym-compatible dynamics; step reward is a placeholder, NOT the learning reward.

    Authoritative rewards are in info['finalized_rewards']. Use the collector below.
    No SB3 model.learn() should be attached directly to this environment.
    """
    metadata = {"render_modes": []}

    def __init__(self, trace: CapacityTrace, *, decision_seconds=0.1,
                 deadline_seconds=0.1, fps=30., history=4,
                 bitrates_mbps=(2., 4., 9., 16.), beta=2., switching_weight=0.1,
                 max_decisions=None, delay_feedback=False,
                 frame_std_fraction=0.105, frame_min_fraction=0.5, frame_max_fraction=1.5):
        super().__init__()
        self.trace = trace
        self.dt, self.deadline, self.fps = decision_seconds, deadline_seconds, fps
        self.history = history
        self.delay_feedback = delay_feedback
        if not (frame_std_fraction > 0 and 0 < frame_min_fraction < 1 < frame_max_fraction):
            raise ValueError("Invalid frame-size distribution parameters")
        self.frame_std_fraction = frame_std_fraction
        self.frame_min_fraction = frame_min_fraction
        self.frame_max_fraction = frame_max_fraction
        self.bitrates = np.array(bitrates_mbps, dtype=float) * 1e6
        if any(not math.isfinite(v) or v <= 0 for v in (self.dt, self.deadline, self.fps)):
            raise ValueError("Timing parameters must be finite and positive")
        if history < 1 or len(self.bitrates) < 1 or np.any(~np.isfinite(self.bitrates)) or np.any(self.bitrates <= 0):
            raise ValueError("Invalid history or bitrates")
        if not math.isclose(self.dt*self.fps, round(self.dt*self.fps), abs_tol=1e-8):
            raise ValueError("This version requires an integer number of frames per decision")
        if beta < 0 or switching_weight < 0:
            raise ValueError("Reward weights must be nonnegative")
        self.beta, self.switching_weight = beta, switching_weight
        available = int(math.floor((trace.duration + EPS) / self.dt))
        self.total_decisions = available if max_decisions is None else min(max_decisions, available)
        if self.total_decisions < 1:
            raise ValueError("Episode requires at least one decision")
        self.action_space = spaces.Discrete(len(self.bitrates))
        self.observation_space = spaces.Box(0, np.inf, shape=(3+2*history+(2 if delay_feedback else 0),), dtype=np.float32)
        self._ended = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.clock = simpy.Environment()
        self.queue = deque()
        self.frames = []
        self.decisions = {}
        self.unresolved_decisions = {}
        self.step_index = 0
        self.next_frame_id = 0
        self._deadline_cursor = 0
        self.previous_rate = float(min(self.bitrates))
        self.rates = deque([0.]*self.history, maxlen=self.history)
        self.misses = deque([0.]*self.history, maxlen=self.history)
        self.received_bits = 0.
        self._reported_delays = []
        self.latest_delay = 0.
        self.delay_valid = 0.
        self._new_rewards = []
        self._ended = False
        self.interval_diagnostics = []
        self._diag = None
        return self._observation(), {"trace": self.trace.name, "history_entries_available": 0}

    def _utility(self, rate):
        return math.log1p(rate/min(self.bitrates))/math.log1p(max(self.bitrates)/min(self.bitrates))

    def _sample_size(self, mean):
        while True:
            multiplier = self.np_random.normal(1., self.frame_std_fraction)
            if self.frame_min_fraction <= multiplier <= self.frame_max_fraction:
                return mean * multiplier

    def _measure_queue(self):
        if self._diag is None:
            return
        q = sum(f.remaining for f in self.queue)
        age = self.clock.now-self.queue[0].generated if self.queue else 0.
        self._diag["peak_backlog_bits"] = max(self._diag["peak_backlog_bits"], q)
        self._diag["max_oldest_age_seconds"] = max(self._diag["max_oldest_age_seconds"], age)

    def _generate(self, decision, rate):
        now = self.clock.now
        size = float(self._sample_size(rate/self.fps))
        frame = Frame(self.next_frame_id, decision, now, now+self.deadline, size, size)
        self.frames.append(frame)
        self.queue.append(frame)
        self.decisions[decision]["frames"].append(frame)
        self.next_frame_id += 1
        self._measure_queue()

    def _resolve(self):
        now = self.clock.now
        self._measure_queue()  # Includes urgency just BEFORE expiry removes a frame.
        # Strict deadline: expiry wins a tie with completion.
        while self.queue:
            head = self.queue[0]
            if head.deadline <= now + EPS:
                head.status = "expired"
                self.queue.popleft()
            elif head.remaining <= 1e-6:
                head.remaining = 0.
                head.status = "delivered"
                head.completion = now
                self._reported_delays.append(now-head.generated)
                self.queue.popleft()
            else:
                break
        for index, rec in list(self.unresolved_decisions.items()):
            if rec["closed"] and not rec["finalized"] and all(f.status != "pending" for f in rec["frames"]):
                on = sum(f.status == "delivered" for f in rec["frames"])
                p = on / len(rec["frames"])
                reward = p*self._utility(rec["rate"]) - self.beta*(1-p) - rec["switch_penalty"]
                rec["finalized"] = True
                del self.unresolved_decisions[index]
                self._new_rewards.append({"decision_id": index, "reward": reward,
                    "on_time_fraction": p, "frames": len(rec["frames"]),
                    "finalized_at": now})

    def _advance(self, until, generation_decision=None, rate=None):
        """A SimPy process; stops exactly at a decision boundary before new arrivals."""
        while self.clock.now < until - EPS:
            now = self.clock.now
            self._resolve()
            if generation_decision is not None:
                arrival = self.next_frame_id / self.fps
                if arrival <= now + EPS:
                    self._generate(generation_decision, rate)
            cap = self.trace.rate(now)
            completion = now + self.queue[0].remaining/cap if self.queue and cap > 0 else math.inf
            expiry = self.queue[0].deadline if self.queue else math.inf
            arrival = self.next_frame_id/self.fps if generation_decision is not None else math.inf
            end = min(until, completion, expiry, arrival, self.trace.next_boundary(now))
            if end <= now + 1e-13:
                raise RuntimeError("Event scheduler failed to advance")
            backlog_before = sum(f.remaining for f in self.queue)
            served = 0.
            if self.queue:
                if end == completion:
                    # This event completes the frame, so serve its remainder exactly.
                    served = self.queue[0].remaining
                else:
                    served = min(
                        self.queue[0].remaining,
                        cap * (end - now),
                    )

                self.queue[0].remaining -= served
                self.received_bits += served
            if self._diag is not None:
                self._diag["backlog_bit_seconds"] += (backlog_before-served/2)*(end-now)
            yield self.clock.timeout(end-now)
            self._resolve()

    def _run_until(self, until, decision=None, rate=None):
        if until > self.clock.now + EPS:
            event = self.clock.process(self._advance(until, decision, rate))
            self.clock.run(until=event)

    def _observation(self):
        q = sum(f.remaining for f in self.queue)
        age = self.clock.now-self.queue[0].generated if self.queue else 0.
        maximum = max(self.bitrates)
        values = [q/(maximum*self.deadline), age/self.deadline,
            self.previous_rate/maximum, *[r/maximum for r in self.rates], *self.misses]
        if self.delay_feedback:
            values.extend([self.latest_delay/self.deadline, self.delay_valid])
        return np.array(values, dtype=np.float32)

    def step(self, action):
        if self._ended:
            raise RuntimeError("Call reset before stepping a finished episode")
        if not self.action_space.contains(action):
            raise ValueError("Action must be a valid bitrate index")
        index = self.step_index
        start, end = index*self.dt, (index+1)*self.dt
        rate = float(self.bitrates[action])
        penalty = 0. if index == 0 else self.switching_weight*abs(self._utility(rate)-self._utility(self.previous_rate))
        self.decisions[index] = {"rate": rate, "frames": [], "closed": False,
            "finalized": False, "switch_penalty": penalty}
        self.unresolved_decisions[index] = self.decisions[index]
        before = self.received_bits
        delay_start = len(self._reported_delays)
        self._diag = {"start_seconds": start, "end_seconds": end,
                      "selected_bitrate_bps": rate, "peak_backlog_bits": 0.,
                      "max_oldest_age_seconds": 0., "backlog_bit_seconds": 0.}
        self._measure_queue()
        self._run_until(end, index, rate)
        self.decisions[index]["closed"] = True
        self._resolve()
        # Deadline cohorts are (start, end], giving finalized feedback at end.
        due = []
        while self._deadline_cursor < len(self.frames) and self.frames[self._deadline_cursor].deadline <= end+EPS:
            due.append(self.frames[self._deadline_cursor])
            self._deadline_cursor += 1
        missed = sum(f.status == "expired" for f in due)
        self.rates.append((self.received_bits-before)/self.dt)
        self.misses.append(missed/len(due) if due else 0.)
        interval_delays = self._reported_delays[delay_start:]
        self.latest_delay = float(np.mean(interval_delays)) if interval_delays else 0.
        self.delay_valid = float(bool(interval_delays))
        self.previous_rate = rate
        self.step_index += 1
        observation = self._observation()  # Snapshot BEFORE terminal drain.
        diagnostics = dict(self._diag)
        diagnostics.update({"end_backlog_bits": sum(f.remaining for f in self.queue),
            "end_oldest_age_seconds": self.clock.now-self.queue[0].generated if self.queue else 0.,
            "mean_backlog_bits": diagnostics["backlog_bit_seconds"]/self.dt,
            "expired_frames": missed, "due_frames": len(due),
            "received_bits": self.received_bits-before})
        self.interval_diagnostics.append(diagnostics)
        self._diag = None  # Terminal drain is deliberately excluded from decision-interval diagnostics.
        terminal = self.step_index == self.total_decisions
        info = {"decision_id": index, "decision_time": start, "observation_time": end,
            "history_entries_available": min(self.step_index, self.history),
            "due_frames": len(due), "missed_frames": missed,
            "reward_is_placeholder": True, "diagnostics": diagnostics}
        if terminal:
            # No further actions or arrivals. Last trace rate is held if tail exceeds trace.
            self._run_until(max(f.deadline for f in self.frames))
            self._resolve()
            self._ended = True
        info["finalized_rewards"] = self._new_rewards
        self._new_rewards = []
        info["pending_rewards"] = len(self.unresolved_decisions)
        info["outcomes_resolved_through"] = self.clock.now
        if terminal:
            info["episode_metrics"] = self.metrics()
        return observation, 0., terminal, False, info

    def metrics(self):
        delivered = [f for f in self.frames if f.status == "delivered"]
        expired = [f for f in self.frames if f.status == "expired"]
        delays = [f.completion-f.generated for f in delivered]
        return {"frames": len(self.frames), "delivered": len(delivered), "expired": len(expired),
            "pending": sum(f.status == "pending" for f in self.frames),
            "on_time_fraction": len(delivered)/len(self.frames) if self.frames else 0.,
            "received_bits": self.received_bits,
            "wasted_bits": sum(f.size-f.remaining for f in expired),
            "mean_successful_delay_seconds": float(np.mean(delays)) if delays else None,
            "peak_backlog_bits": max((d["peak_backlog_bits"] for d in self.interval_diagnostics), default=0.),
            "max_oldest_age_seconds": max((d["max_oldest_age_seconds"] for d in self.interval_diagnostics), default=0.),
            "mean_backlog_bits": sum(d["backlog_bit_seconds"] for d in self.interval_diagnostics)/(self.step_index*self.dt) if self.step_index else 0.,
            "bitrate_switches": sum(self.decisions[i]["rate"] != self.decisions[i-1]["rate"] for i in range(1,self.step_index)),
            "mean_selected_bitrate_mbps": float(np.mean([d["rate"] for d in self.decisions.values()]))/1e6 if self.decisions else 0.,
            "mean_selected_utility": float(np.mean([self._utility(d["rate"]) for d in self.decisions.values()])) if self.decisions else 0.,
            "mean_timely_utility": sum(self._utility(self.decisions[f.decision]["rate"]) for f in delivered)/len(self.frames) if self.frames else 0.}


class PendingTransitionCollector:
    """Ready transitions can later be inserted into a DQN replay buffer."""
    def __init__(self):
        self.pending = {}
        self.completed = []

    def record(self, state, action, next_state, terminated, truncated, info):
        key = info["decision_id"]
        if key in self.pending or any(t["decision_id"] == key for t in self.completed):
            raise ValueError("Duplicate decision ID; use a fresh collector per episode")
        self.pending[key] = {"decision_id": key, "state": np.array(state, copy=True),
            "action": int(action), "next_state": np.array(next_state, copy=True),
            "terminated": bool(terminated), "truncated": bool(truncated)}
        ready = []
        for result in info["finalized_rewards"]:
            transition = self.pending.pop(result["decision_id"])
            transition["reward"] = result["reward"]
            self.completed.append(transition)
            ready.append(transition)
        return ready
