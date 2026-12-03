"""Run one complete episode and collect finalized rewards and queue diagnostics."""
from simulator import StreamingEnv, PendingTransitionCollector
from controllers import make_oracle, choose_action

COLUMNS = ["seconds", "boundary_backlog_mbit", "cumulative_drops", "cumulative_reward",
           "peak_backlog_mbit", "max_oldest_age_ms", "interval_drops", "bitrate_mbps",
           "boundary_oldest_age_ms", "mean_backlog_mbit", "miss_fraction"]


def run_episode(trace, controller, cfg, frame_seed, model=None):
    env = StreamingEnv(trace, **cfg["environment"])
    observation, _ = env.reset(seed=frame_seed)
    collector = PendingTransitionCollector()
    oracle = make_oracle(env, cfg["oracle"]) if controller == "Current-capacity planning oracle" else None
    samples = [(0., 0., None)]
    rewards = []
    while True:
        action = choose_action(controller, env, observation, model, oracle)
        nxt, _, done, trunc, info = env.step(action)
        collector.record(observation, action, nxt, done, trunc, info)
        d = info['diagnostics']
        samples.append((info['observation_time'], d['end_backlog_bits']/1e6, d))
        rewards.extend(info['finalized_rewards'])
        observation = nxt
        if done:
            if env.clock.now > samples[-1][0]+1e-9:
                samples.append((env.clock.now, sum(f.remaining for f in env.queue)/1e6, None))
            break
    expired = sorted(f.deadline for f in env.frames if f.status=='expired')
    finalized = sorted(rewards, key=lambda r:r['finalized_at'])
    rows=[]; drop_index=0; reward_index=0; total=0.; last_drops=0
    deadlines=sorted(f.deadline for f in env.frames)
    due_index=0; last_due=0
    for time, q, d in samples:
        while drop_index < len(expired) and expired[drop_index] <= time+1e-9:
            drop_index += 1
        while reward_index < len(finalized) and finalized[reward_index]['finalized_at'] <= time+1e-9:
            total += finalized[reward_index]['reward']; reward_index += 1
        while due_index < len(deadlines) and deadlines[due_index] <= time+1e-9:
            due_index += 1
        interval_due = due_index-last_due
        interval_drops = drop_index-last_drops
        if d is not None:
            assert interval_drops == d['expired_frames']
        rows.append([time,q,drop_index,total,
            d['peak_backlog_bits']/1e6 if d else None,
            d['max_oldest_age_seconds']*1000 if d else None,
            interval_drops,
            d['selected_bitrate_bps']/1e6 if d else None,
            d['end_oldest_age_seconds']*1000 if d else (0. if time == 0 else None),
            d['mean_backlog_bits']/1e6 if d else None,
            interval_drops/interval_due if interval_due else None])
        last_drops=drop_index
        last_due=due_index
    assert drop_index==len(expired) and reward_index==env.total_decisions
    assert len(collector.completed)==env.total_decisions and not collector.pending
    assert abs(total-sum(t['reward'] for t in collector.completed))<1e-7
    return {
    "rows": rows,
    "metrics": env.metrics(),
    "total_reward": total,
    "action_rewards": [
        {
            **record,
            "decision_time": record["decision_id"] * env.dt,
        }
        for record in sorted(
            rewards,
            key=lambda record: record["decision_id"],
        )
    ],
        }
