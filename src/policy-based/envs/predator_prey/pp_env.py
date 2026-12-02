"""Adapter around the unmodified paper StagHunt implementation."""
import random
from importlib import import_module

import numpy as np
import torch
from gymnasium.spaces import Box, Discrete

predator_prey = import_module("value-based.envs.stag_hunt")


class PredatorPreyEnv:
    def __init__(self, args, seed=None):
        self.args = args
        self.seed_value = int(args.seed if seed is None else seed)
        self.np_state = np.random.RandomState(self.seed_value).get_state()
        self.py_state = random.Random(self.seed_value).getstate()
        self.env_args = args.env_args
        self.env = self._call(predator_prey.StagHunt, **self.env_args)
        self.n_agents = self.env.n_agents
        self.n_actions = self.env.n_actions
        self.eye = np.eye(self.n_agents, dtype=np.float32)
        # Actor identity is the FuPS versus FuPS+ID experimental factor.
        # The centralized critic always retains the common state-plus-ID input.
        self.actor_agent_id = bool(getattr(args, 'pp_actor_agent_id', True))
        self.obs_dim = self.env.get_obs_size() + (self.n_agents if self.actor_agent_id else 0)
        self.state_dim = self.env.get_state_size() + self.n_agents
        self.observation_space = [Box(-np.inf, np.inf, shape=(self.obs_dim,), dtype=np.float32)] * self.n_agents
        self.share_observation_space = [Box(-np.inf, np.inf, shape=(self.state_dim,), dtype=np.float32)] * self.n_agents
        self.action_space = [Discrete(self.n_actions)] * self.n_agents
        self.episode_return = 0.0

    def _call(self, fn, *args, **kwargs):
        # StagHunt uses numpy/random globals; isolate every environment stream.
        np_state, py_state = np.random.get_state(), random.getstate()
        np.random.set_state(self.np_state)
        random.setstate(self.py_state)
        try:
            return fn(*args, **kwargs)
        finally:
            self.np_state, self.py_state = np.random.get_state(), random.getstate()
            np.random.set_state(np_state)
            random.setstate(py_state)

    def _observations(self):
        raw_obs = np.asarray(self.env.get_obs(), dtype=np.float32).reshape(self.n_agents, -1)
        state = np.asarray(self.env.get_state(), dtype=np.float32).reshape(-1)
        obs = np.concatenate([raw_obs, self.eye], axis=1) if self.actor_agent_id else raw_obs
        shared = np.concatenate([np.repeat(state[None], self.n_agents, axis=0), self.eye], axis=1)
        available = np.asarray(self.env.get_avail_actions(), dtype=np.float32)
        return obs, shared, available

    def reset(self):
        self._call(self.env.reset)
        self.episode_return = 0.0
        return self._observations()

    def step(self, actions):
        actions = np.asarray(actions).reshape(self.n_agents)
        reward, done, info = self._call(self.env.step, torch.as_tensor(actions, dtype=torch.long))
        reward = float(reward)
        self.episode_return += reward
        obs, state, available = self._observations()
        record = dict(info, team_reward=reward, bad_transition=bool(info.get('episode_limit', False)))
        if done:
            record['episode_return'] = self.episode_return
            record['terminal_observation'] = obs.copy()
            record['terminal_state'] = state.copy()
        return obs, state, np.full((self.n_agents, 1), reward, dtype=np.float32), np.full(self.n_agents, bool(done)), [dict(record) for _ in range(self.n_agents)], available

    def close(self):
        self.env.close()


class VectorEnvs:
    """Synchronous vector adapter with auto-reset and independent RNG streams."""
    def __init__(self, args, n_envs, seed_offset=0):
        self.envs = []
        for i in range(n_envs):
            seed = args.seed + seed_offset + i * 1000
            if args.env_name == "StarCraft2":
                from ..starcraft2.StarCraft2_Env import StarCraft2Env
                env = StarCraft2Env(args)
                env.seed(seed)
            else:
                env = PredatorPreyEnv(args, seed)
            self.envs.append(env)
        self.n_agents = self.envs[0].n_agents
        for key in ['observation_space', 'share_observation_space', 'action_space']:
            setattr(self, key, getattr(self.envs[0], key))

    def reset(self):
        values = [e.reset() for e in self.envs]
        return tuple(np.stack([x[k] for x in values]) for k in range(3))

    def current(self):
        values = [e._observations() for e in self.envs]
        return tuple(np.stack([x[k] for x in values]) for k in range(3))

    def step(self, actions):
        values = []
        for e, action in zip(self.envs, actions):
            obs, state, reward, done, info, avail = e.step(action)
            if bool(np.all(done)):
                obs, state, avail = e.reset()
            values.append((obs, state, reward, done, info, avail))
        return tuple([x[4] for x in values] if k == 4 else np.stack([x[k] for x in values]) for k in range(6))

    def close(self):
        for e in self.envs:
            e.close()
