import numpy as np
import torch
from tensorboardX import SummaryWriter

from onpolicy.algorithms.r_mappo.algorithm.rMAPPOPolicy import R_MAPPOPolicy
from onpolicy.algorithms.r_mappo.r_mappo import R_MAPPO
from onpolicy.utils.shared_buffer import SharedReplayBuffer


def to_numpy(tensor):
    return tensor.detach().cpu().numpy()


class Rollout:
    def __init__(self, args, envs, run_dir):
        self.all_args = args
        self.envs = envs
        self.run_dir = run_dir
        self.save_dir = run_dir / "models"
        self.save_dir.mkdir()
        self.writer = SummaryWriter(str(run_dir / "logs"))
        self.num_agents = args.num_agents
        self.n_rollout_threads = args.n_rollout_threads
        self.num_env_steps = args.num_env_steps
        self.episode_length = args.episode_length
        self.hidden_size = args.hidden_size
        self.recurrent_N = args.recurrent_N
        self.use_centralized_V = True
        spaces = envs.observation_space[0], envs.share_observation_space[0], envs.action_space[0]
        device = torch.device(args.device)
        self.policy = R_MAPPOPolicy(args, *spaces, device=device)
        self.trainer = R_MAPPO(args, self.policy, device=device)
        self.buffer = SharedReplayBuffer(args, self.num_agents, *spaces)

    def save(self):
        torch.save(self.policy.actor.state_dict(), self.save_dir / "actor.pt")
        torch.save(self.policy.critic.state_dict(), self.save_dir / "critic.pt")

    @torch.no_grad()
    def compute(self):
        self.trainer.prep_rollout()
        values = self.policy.get_values(np.concatenate(self.buffer.share_obs[-1]),
                                        np.concatenate(self.buffer.rnn_states_critic[-1]),
                                        np.concatenate(self.buffer.masks[-1]))
        self.buffer.compute_returns(np.array(np.split(to_numpy(values), self.n_rollout_threads)),
                                    self.trainer.value_normalizer)

    def train(self):
        self.trainer.prep_training()
        metrics = self.trainer.train(self.buffer)
        self.buffer.after_update()
        return metrics

    def log_train(self, metrics, steps):
        for key, value in metrics.items():
            self.writer.add_scalar(key, float(value.detach() if torch.is_tensor(value) else value), steps)

    def warmup(self):
        # reset env
        obs, share_obs, available_actions = self.envs.reset()

        # replay buffer
        if not self.use_centralized_V:
            share_obs = obs

        self.buffer.share_obs[0] = share_obs.copy()
        self.buffer.obs[0] = obs.copy()
        self.buffer.available_actions[0] = available_actions.copy()

    @torch.no_grad()
    def collect(self, step):
        self.trainer.prep_rollout()
        value, action, action_log_prob, rnn_state, rnn_state_critic \
            = self.trainer.policy.get_actions(np.concatenate(self.buffer.share_obs[step]),
                                            np.concatenate(self.buffer.obs[step]),
                                            np.concatenate(self.buffer.rnn_states[step]),
                                            np.concatenate(self.buffer.rnn_states_critic[step]),
                                            np.concatenate(self.buffer.masks[step]),
                                            np.concatenate(self.buffer.available_actions[step]))
        # [self.envs, agents, dim]
        values = np.array(np.split(to_numpy(value), self.n_rollout_threads))
        actions = np.array(np.split(to_numpy(action), self.n_rollout_threads))
        action_log_probs = np.array(np.split(to_numpy(action_log_prob), self.n_rollout_threads))
        rnn_states = np.array(np.split(to_numpy(rnn_state), self.n_rollout_threads))
        rnn_states_critic = np.array(np.split(to_numpy(rnn_state_critic), self.n_rollout_threads))

        return values, actions, action_log_probs, rnn_states, rnn_states_critic

    def insert(self, data):
        obs, share_obs, rewards, dones, infos, available_actions, \
        values, actions, action_log_probs, rnn_states, rnn_states_critic = data

        dones_env = np.all(dones, axis=1)

        rnn_states[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, *self.buffer.rnn_states_critic.shape[3:]), dtype=np.float32)

        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

        active_masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        active_masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)
        active_masks[dones_env == True] = np.ones(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

        bad_masks = np.array([[[0.0] if info[agent_id]['bad_transition'] else [1.0] for agent_id in range(self.num_agents)] for info in infos])

        if not self.use_centralized_V:
            share_obs = obs

        self.buffer.insert(share_obs, obs, rnn_states, rnn_states_critic,
                           actions, action_log_probs, values, rewards, masks, bad_masks, active_masks, available_actions)
