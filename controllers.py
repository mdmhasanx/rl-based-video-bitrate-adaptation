"""Fixed bitrate selection and current-capacity planning dispatch."""
import numpy as np
from oracle import CurrentCapacityOracle


def make_oracle(env, settings):
    return CurrentCapacityOracle(env.bitrates, dt=env.dt, fps=env.fps,
        deadline=env.deadline, beta=env.beta, switching_weight=env.switching_weight,
        utility_reference_bps=env.utility_reference_bps,
        frame_std_fraction=env.frame_std_fraction,
        frame_min_fraction=env.frame_min_fraction,
        frame_max_fraction=env.frame_max_fraction, **settings)


def choose_action(controller, env, observation, model=None, oracle=None):
    if controller == "DQN":
        if model is None:
            raise ValueError("DQN evaluation requires a loaded or trained model")
        return int(model.predict(observation, deterministic=True)[0])
    if controller == "Current-capacity planning oracle":
        now = env.clock.now
        queue = [(frame.remaining, frame.deadline - now) for frame in env.queue]
        previous = int(np.argmin(abs(env.bitrates - env.previous_rate)))
        radio_delay = env.trace.radio.at(now)[0] if env.trace.radio is not None else 0.
        return oracle(env.trace.rate(now), queue, previous,
                      first_action=env.step_index == 0,
                      remaining_steps=env.total_decisions - env.step_index,
                      radio_delay=radio_delay)
    if controller not in ("2 Mbps", "16 Mbps"):
        raise ValueError(f"Unknown controller: {controller}")
    rate = float(controller.split()[0]) * 1e6
    matches = np.flatnonzero(env.bitrates == rate)
    if not len(matches):
        raise ValueError(f"{controller} is absent from configured bitrate actions")
    return int(matches[0])
