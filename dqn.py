"""Stable-Baselines3 adapter that inserts only finalized action rewards."""
import numpy as np
from stable_baselines3 import DQN

from simulator import PendingTransitionCollector


class PendingRewardDQN(DQN):
    """Single-environment, one-step DQN; no placeholder rewards enter replay.

    Uses SB3 2.9.2's transition-storage hook. VecNormalize and optimized/n-step
    buffers are deliberately rejected until they have dedicated integration tests.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending_collector = PendingTransitionCollector()
        self.finalized_transition_count = 0
        self.finalized_episode_rewards = []
        self._episode_reward = 0.
        if getattr(self, 'n_envs', 1) != 1 or self.optimize_memory_usage or getattr(self, 'n_steps', 1) != 1:
            raise ValueError('PendingRewardDQN requires one environment and ordinary one-step replay')
        if self._vec_normalize_env is not None:
            raise ValueError('Use the simulator normalization, not VecNormalize')

    def _store_transition(self, replay_buffer, buffer_action, new_obs, reward, dones, infos):
        info = infos[0]
        if not info.get('reward_is_placeholder'):
            raise ValueError('Expected the streaming environment pending-reward protocol')
        next_state = info['terminal_observation'] if dones[0] else new_obs[0]
        ready = self.pending_collector.record(
            self._last_obs[0], int(np.asarray(buffer_action).reshape(-1)[0]),
            next_state, bool(dones[0]), False, info)
        for transition in ready:
            replay_buffer.add(
                transition['state'][None, :], transition['next_state'][None, :],
                np.array([[transition['action']]]), np.array([transition['reward']]),
                np.array([transition['terminated']]), [{'TimeLimit.truncated': False}])
            self._episode_reward += transition['reward']
            self.finalized_transition_count += 1
        if dones[0]:
            if self.pending_collector.pending:
                raise RuntimeError('Episode ended with unresolved transitions')
            self.finalized_episode_rewards.append(self._episode_reward)
            self._episode_reward = 0.
            self.pending_collector = PendingTransitionCollector()
        # SB3's VecEnv has already reset on termination. Keep that reset state for
        # the next action, but the replay entry above uses terminal_observation.
        self._last_obs = new_obs
        self._last_original_obs = new_obs
        self.logger.record('pending/finalized_transitions', self.finalized_transition_count)
        self.logger.record('pending/unresolved', len(self.pending_collector.pending))
