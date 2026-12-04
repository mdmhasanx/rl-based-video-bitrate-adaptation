"""Rule-based bitrate controllers (conventional baselines).

Both rules see only what the DQN sees: received rate, deadline misses,
mean delivery delay, and the sender queue. Neither sees channel capacity.

RateRule   -- throughput-based rule. Probes up one level after a hold time,
              and on congestion drops to the highest bitrate that fits a
              harmonic-mean estimate of the recent received rate.
DelayRule  -- delay-based rule in the spirit of Google Congestion Control.
              Decreases one level when delay is high or frames miss, holds
              while delay is rising, and increases one level after a hold
              time when delay is low.

Thresholds are tuned on the validation traces (see study.tune_rules).
"""
from collections import deque

import numpy as np

from simulator import PendingTransitionCollector, StreamingEnv


def _current_index(env):
    return int(np.argmin(abs(env.bitrates - env.previous_rate)))


def _oldest_age(env):
    return env.clock.now - env.queue[0].generated if env.queue else 0.0


class RateRule:
    name = "Rate rule"

    def __init__(self, safety=0.9, hold=5, age_fraction=0.5, window=4):
        self.safety = safety
        self.hold = hold
        self.age_fraction = age_fraction
        self.window = window

    def reset(self):
        self.rates = deque(maxlen=self.window)
        self.since_change = 0

    def act(self, env):
        if env.step_index == 0:
            self.reset()
            return 0
        current = _current_index(env)
        received = env.rates[-1]
        if received > 0:
            self.rates.append(received)
        estimate = (len(self.rates) / sum(1.0 / r for r in self.rates)
                    if self.rates else 0.0)
        congested = (env.misses[-1] > 0
                     or _oldest_age(env) > self.age_fraction * env.deadline)
        if congested:
            fits = np.flatnonzero(env.bitrates <= self.safety * estimate)
            target = int(fits[-1]) if len(fits) else 0
            target = max(0, min(target, current - 1))
        elif self.since_change >= self.hold:
            target = min(current + 1, len(env.bitrates) - 1)
        else:
            target = current
        self.since_change = 0 if target != current else self.since_change + 1
        return target


class DelayRule:
    name = "Delay rule"

    def __init__(self, low=0.3, high=0.7, hold=5, rising=0.05):
        self.low = low
        self.high = high
        self.hold = hold
        self.rising = rising

    def reset(self):
        self.previous_delay = None
        self.since_change = 0

    def act(self, env):
        if env.step_index == 0:
            self.reset()
            return 0
        current = _current_index(env)
        deadline = env.deadline
        delay = env.latest_delay if env.delay_valid else None
        overuse = (env.misses[-1] > 0
                   or _oldest_age(env) > self.high * deadline
                   or (delay is not None and delay > self.high * deadline)
                   or (delay is None and len(env.queue) > 0))
        rising = (delay is not None and self.previous_delay is not None
                  and delay - self.previous_delay > self.rising * deadline)
        if overuse:
            target = max(current - 1, 0)
        elif rising:
            target = current
        elif ((delay is None or delay < self.low * deadline)
              and self.since_change >= self.hold):
            target = min(current + 1, len(env.bitrates) - 1)
        else:
            target = current
        if delay is not None:
            self.previous_delay = delay
        self.since_change = 0 if target != current else self.since_change + 1
        return target


RULES = {"Rate rule": RateRule, "Delay rule": DelayRule}


def run_rule_episode(trace, rule, cfg, frame_seed):
    """Run one episode with a rule. Returns the same keys evaluate.py uses,
    plus the per-decision bitrate sequence."""
    env = StreamingEnv(trace, **cfg["environment"])
    observation, _ = env.reset(seed=frame_seed)
    collector = PendingTransitionCollector()
    rule.reset()
    total = 0.0
    actions = []
    while True:
        action = rule.act(env)
        actions.append(action)
        nxt, _, done, trunc, info = env.step(action)
        collector.record(observation, action, nxt, done, trunc, info)
        total += sum(r["reward"] for r in info["finalized_rewards"])
        observation = nxt
        if done:
            break
    return {"metrics": env.metrics(), "total_reward": total,
            "bitrates_mbps": [float(env.bitrates[a] / 1e6) for a in actions]}
