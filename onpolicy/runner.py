import json
import time
import random
import hashlib
from pathlib import Path
import numpy as np
import torch
from onpolicy.rollout import Rollout
from onpolicy.envs.predator_prey.pp_env import VectorEnvs


class Runner(Rollout):
    @torch.no_grad()
    def bootstrap_time_limits(self, rewards, dones, infos, critic_rnn):
        """Bootstrap truncations before insert resets RNNs; raw rewards stay intact."""
        training_rewards = rewards.copy()
        for env_index, per_agent_info in enumerate(infos):
            info = per_agent_info[0]
            if not bool(np.all(dones[env_index])) or not info.get('episode_limit', False):
                continue
            terminal_state = np.asarray(info['terminal_state'], dtype=np.float32)
            terminal_values = self.policy.get_values(
                terminal_state, critic_rnn[env_index],
                np.ones((self.num_agents, 1), dtype=np.float32))
            if self.trainer.value_normalizer is not None:
                terminal_values = self.trainer.value_normalizer.denormalize(terminal_values)
            terminal_values = torch.as_tensor(terminal_values).detach().cpu().numpy()
            training_rewards[env_index] += self.all_args.gamma * terminal_values
        return training_rewards

    def write_json(self, name, value):
        target = Path(self.run_dir) / name
        temp = target.with_suffix(target.suffix + '.tmp')
        temp.write_text(json.dumps(value, indent=2, allow_nan=False))
        temp.replace(target)

    def checkpoint(self, total_steps):
        self.save()
        payload = {'env_steps': total_steps, 'actor': self.policy.actor.state_dict(),
                   'critic': self.policy.critic.state_dict(),
                   'actor_optimizer': self.policy.actor_optimizer.state_dict(),
                   'critic_optimizer': self.policy.critic_optimizer.state_dict(),
                   'value_normalizer': self.trainer.value_normalizer.state_dict() if self.trainer.value_normalizer is not None else None,
                   'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state()}
        torch.save(payload, Path(self.save_dir) / 'training_latest.pt')

    def run(self):
        self.warmup()
        start = time.time()
        steps_per_update = self.episode_length * self.n_rollout_threads
        assert self.num_env_steps % steps_per_update == 0, 'Budget must be an exact rollout multiple.'
        n_updates = int(self.num_env_steps) // steps_per_update
        next_eval, next_save = self.all_args.pp_eval_interval_steps, self.all_args.pp_checkpoint_interval_steps
        self.eval(0)
        for update in range(n_updates):
            for step in range(self.episode_length):
                values, actions, log_probs, rnn, critic_rnn = self.collect(step)
                obs, shared, rewards, dones, infos, avail = self.envs.step(actions)
                training_rewards = rewards
                if self.all_args.env_name != "StarCraft2":
                    training_rewards = self.bootstrap_time_limits(rewards, dones, infos, critic_rnn)
                self.insert((obs, shared, training_rewards, dones, infos, avail, values, actions, log_probs, rnn, critic_rnn))
            self.compute()
            train_info = self.train()
            total_steps = (update + 1) * steps_per_update
            stats = {k: float(v.detach().cpu()) if torch.is_tensor(v) else float(v) for k, v in train_info.items()}
            if not all(np.isfinite(v) for v in stats.values()):
                raise FloatingPointError('Nonfinite PPO statistics: ' + repr(stats))
            stats['selected_layer_last_minibatch'] = self.trainer.last_selected_layer
            stats.update(env_steps=total_steps, update=update + 1, wall_seconds=time.time() - start)
            with open(Path(self.run_dir) / 'training.jsonl', 'a') as f:
                f.write(json.dumps(stats, allow_nan=False) + '\n')
            self.log_train(train_info, total_steps)
            self.write_json('status.json', {'state': 'running', **stats})
            if total_steps >= next_eval or update == n_updates - 1:
                self.eval(total_steps)
                while next_eval <= total_steps:
                    next_eval += self.all_args.pp_eval_interval_steps
            if total_steps >= next_save or update == n_updates - 1:
                self.checkpoint(total_steps)
                while next_save <= total_steps:
                    next_save += self.all_args.pp_checkpoint_interval_steps
            print(json.dumps({'env_steps': total_steps, 'budget': self.num_env_steps, 'policy_loss': stats['policy_loss'], 'value_loss': stats['value_loss'], 'wall_seconds': stats['wall_seconds']}), flush=True)
        self.write_json('status.json', {'state': 'completed', 'env_steps': total_steps, 'budget': self.num_env_steps, 'wall_seconds': time.time() - start})


    @torch.no_grad()
    def eval(self, total_num_steps):
        # Re-create seeded evaluation streams: all methods see the same initial states.
        saved_rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        episode_returns = []
        wins = []
        self.trainer.prep_rollout()
        episode_seeds = []
        initial_states = []
        for episode_index in range(self.all_args.eval_episodes):
            seed_offset = 500000 + episode_index * 1000
            if self.all_args.env_name == "StarCraft2":
                envs = self.eval_envs
                if episode_index == 0:
                    obs, shared, available = envs.reset()
            else:
                episode_seeds.append(self.all_args.seed + seed_offset)
                envs = VectorEnvs(self.all_args, 1, seed_offset=seed_offset)
                obs, shared, available = envs.current()
                raw = envs.envs[0].env
                initial_states.append({'episode_index': episode_index, 'seed': episode_seeds[-1],
                                       'hunts': np.asarray(raw.hunts).tolist(),
                                       'initial_state_sha256': hashlib.sha256(np.asarray(raw.get_state()).tobytes()).hexdigest()})
            team_return = 0.0
            rnn = np.zeros((1, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
            masks = np.ones((1, self.num_agents, 1), dtype=np.float32)
            while True:
                actions, next_rnn = self.policy.act(obs.reshape(self.num_agents, -1), rnn.reshape(self.num_agents, self.recurrent_N, self.hidden_size), masks.reshape(self.num_agents, 1), available.reshape(self.num_agents, -1), deterministic=True)
                obs, shared, rewards, done, infos, available = envs.step(actions.detach().cpu().numpy().reshape(1, self.num_agents, 1))
                rnn = next_rnn.detach().cpu().numpy().reshape(rnn.shape)
                team_return += float(rewards[0, 0, 0])
                if bool(done.all()):
                    # Team reward is counted once, regardless of number of agents.
                    episode_returns.append(team_return)
                    if self.all_args.env_name == 'StarCraft2':
                        wins.append(bool(infos[0][0]['won']))
                    break
            if self.all_args.env_name != 'StarCraft2':
                envs.close()
        row = {'env_steps': int(total_num_steps), 'episodes': len(episode_returns), 'episode_returns': episode_returns,
               'mean_team_return': float(np.mean(episode_returns)), 'std_team_return': float(np.std(episode_returns)), 'greedy': True,
               'episode_seeds': episode_seeds, 'initial_states': initial_states}
        if wins:
            row['win_rate'] = float(np.mean(wins))
        with open(Path(self.run_dir) / 'evaluation.jsonl', 'a') as f:
            f.write(json.dumps(row, allow_nan=False) + '\n')
        self.writer.add_scalar('eval/mean_team_return', row['mean_team_return'], total_num_steps)
        random.setstate(saved_rng[0])
        np.random.set_state(saved_rng[1])
        torch.set_rng_state(saved_rng[2])
        if saved_rng[3] is not None:
            torch.cuda.set_rng_state_all(saved_rng[3])
        print(json.dumps({'evaluation': row}), flush=True)
