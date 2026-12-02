import copy
from pymarl.components.episode_buffer import EpisodeBatch
from pymarl.modules.mixers.dmaq_general import DMAQer
from pymarl.modules.mixers.dmaq_qatten import DMAQ_QattenMixer
from value_decomposition import REGISTRY as fixer_REGISTRY
from value_decomposition.utils import layered_fix, conflict_count, auto_fix, global_fix

import torch.nn.functional as F
import torch as th
from torch.optim import Adam
import numpy as np


class Fix_DMAQ_qattenLearner:
    def __init__(self, mac, scheme, logger, args):
        # 抄的DMAQ_QattenLearner的初始化方法，但额外加入了fixer的初始化，并且只用一组参数
        self.args = args
        self.mac = mac
        self.logger = logger

        # 这里只用一组参数
        self.params = list(mac.get_agent_params(0))

        self.last_target_update_episode = 0

        self.mixer = None
        if args.mixer is not None:
            if args.mixer == "dmaq":
                self.mixer = DMAQer(args)
            elif args.mixer == 'dmaq_qatten':
                self.mixer = DMAQ_QattenMixer(args)
            else:
                raise ValueError("Mixer {} not recognised.".format(args.mixer))
            self.mixer.to(args.device)
            self.params += list(self.mixer.parameters())
            self.target_mixer = copy.deepcopy(self.mixer)

        self.optimiser = Adam(params=self.params, lr=args.lr, betas=(args.optim_beta1, args.optim_beta2), eps=args.optim_eps)

        # a little wasteful to deepcopy (e.g. duplicates action selector), but should work for any MAC
        self.target_mac = copy.deepcopy(mac)

        self.log_stats_t = -self.args.learner_log_interval - 1

        self.n_actions = self.args.n_actions

        # 如果args.fixer不为空，表示要使用梯度修正方法，那么就初始化梯度修正器
        if args.fixer:
            self.fixer = fixer_REGISTRY[args.fixer](self.mac, self.mixer, self.params, self.logger, self.args)

        if self.args.fix_mode == "adaptive":
            self.max_conflict_static = [0 for _ in self.args.param_groups_to_fix]

    def sub_train(self, batch: EpisodeBatch, t_env: int, episode_num: int, mac, mixer, optimiser, params,
                  show_demo=False, save_data=None):
        # Get the relevant quantities
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"]
        actions_onehot = batch["actions_onehot"][:, :-1]

        # Calculate estimated Q-Values
        mac_out = []
        mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            agent_outs = mac.forward(batch, t=t)
            mac_out.append(agent_outs)
        mac_out = th.stack(mac_out, dim=1)  # Concat over time

        # Pick the Q-Values for the actions taken by each agent
        chosen_action_qvals = th.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(3)  # Remove the last dim

        x_mac_out = mac_out.clone().detach()
        x_mac_out[avail_actions == 0] = -9999999
        max_action_qvals, max_action_index = x_mac_out[:, :-1].max(dim=3)

        max_action_index = max_action_index.detach().unsqueeze(3)
        is_max_action = (max_action_index == actions).int().float()

        if show_demo:
            q_i_data = chosen_action_qvals.detach().cpu().numpy()
            q_data = (max_action_qvals - chosen_action_qvals).detach().cpu().numpy()
            # self.logger.log_stat('agent_1_%d_q_1' % save_data[0], np.squeeze(q_data)[0], t_env)
            # self.logger.log_stat('agent_2_%d_q_2' % save_data[1], np.squeeze(q_data)[1], t_env)

        # Calculate the Q-Values necessary for the target
        target_mac_out = []
        self.target_mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            target_agent_outs = self.target_mac.forward(batch, t=t)
            target_mac_out.append(target_agent_outs)

        # We don't need the first timesteps Q-Value estimate for calculating targets
        target_mac_out = th.stack(target_mac_out[1:], dim=1)  # Concat across time

        # Mask out unavailable actions
        target_mac_out[avail_actions[:, 1:] == 0] = -9999999

        # Max over target Q-Values
        if self.args.double_q:
            # Get actions that maximise live Q (for double q-learning)
            mac_out_detach = mac_out.clone().detach()
            mac_out_detach[avail_actions == 0] = -9999999
            cur_max_actions = mac_out_detach[:, 1:].max(dim=3, keepdim=True)[1]
            target_chosen_qvals = th.gather(target_mac_out, 3, cur_max_actions).squeeze(3)
            target_max_qvals = target_mac_out.max(dim=3)[0]
            target_next_actions = cur_max_actions.detach()

            cur_max_actions_onehot = th.zeros(
                cur_max_actions.squeeze(3).shape + (self.n_actions,),
                device=cur_max_actions.device,
            )
            cur_max_actions_onehot = cur_max_actions_onehot.scatter_(3, cur_max_actions, 1)
        else:
            # Calculate the Q-Values necessary for the target
            target_mac_out = []
            self.target_mac.init_hidden(batch.batch_size)
            for t in range(batch.max_seq_length):
                target_agent_outs = self.target_mac.forward(batch, t=t)
                target_mac_out.append(target_agent_outs)
            # We don't need the first timesteps Q-Value estimate for calculating targets
            target_mac_out = th.stack(target_mac_out[1:], dim=1)  # Concat across time
            target_max_qvals = target_mac_out.max(dim=3)[0]

        # Mix
        if mixer is not None:
            if self.args.mixer == "dmaq_qatten":
                ans_chosen, q_attend_regs, head_entropies = \
                    mixer(chosen_action_qvals, batch["state"][:, :-1], is_v=True)
                ans_adv, _, _ = mixer(chosen_action_qvals, batch["state"][:, :-1], actions=actions_onehot,
                                      max_q_i=max_action_qvals, is_v=False)
                chosen_action_qvals = ans_chosen + ans_adv
            else:
                ans_chosen = mixer(chosen_action_qvals, batch["state"][:, :-1], is_v=True)
                ans_adv = mixer(chosen_action_qvals, batch["state"][:, :-1], actions=actions_onehot,
                                max_q_i=max_action_qvals, is_v=False)
                chosen_action_qvals = ans_chosen + ans_adv

            if self.args.double_q:
                if self.args.mixer == "dmaq_qatten":
                    target_chosen, _, _ = self.target_mixer(target_chosen_qvals, batch["state"][:, 1:], is_v=True)
                    target_adv, _, _ = self.target_mixer(target_chosen_qvals, batch["state"][:, 1:],
                                                         actions=cur_max_actions_onehot,
                                                         max_q_i=target_max_qvals, is_v=False)
                    target_max_qvals = target_chosen + target_adv
                else:
                    target_chosen = self.target_mixer(target_chosen_qvals, batch["state"][:, 1:], is_v=True)
                    target_adv = self.target_mixer(target_chosen_qvals, batch["state"][:, 1:],
                                                   actions=cur_max_actions_onehot,
                                                   max_q_i=target_max_qvals, is_v=False)
                    target_max_qvals = target_chosen + target_adv
            else:
                target_max_qvals = self.target_mixer(target_max_qvals, batch["state"][:, 1:], is_v=True)

        # Calculate 1-step Q-Learning targets
        targets = rewards + self.args.gamma * (1 - terminated) * target_max_qvals

        if show_demo:
            tot_q_data = chosen_action_qvals.detach().cpu().numpy()
            tot_target = targets.detach().cpu().numpy()
            print('action_pair_%d_%d' % (save_data[0], save_data[1]), np.squeeze(q_data[:, 0]),
                  np.squeeze(q_i_data[:, 0]), np.squeeze(tot_q_data[:, 0]), np.squeeze(tot_target[:, 0]))
            self.logger.log_stat('action_pair_%d_%d' % (save_data[0], save_data[1]),
                                 np.squeeze(tot_q_data[:, 0]), t_env)
            return

        # Td-error
        td_error = (chosen_action_qvals - targets.detach())

        mask = mask.expand_as(td_error)

        # 0-out the targets that came from padded data
        masked_td_error = td_error * mask

        # Normal L2 loss, take mean over actual data
        if self.args.mixer == "dmaq_qatten":
            loss = (masked_td_error ** 2).sum() / mask.sum() + q_attend_regs
        else:
            loss = (masked_td_error ** 2).sum() / mask.sum()

        masked_hit_prob = th.mean(is_max_action, dim=2) * mask
        hit_prob = masked_hit_prob.sum() / mask.sum()

        # zero grad for agents[0] + mixer
        optimiser.zero_grad()
        # 同时让所有agent的梯度归零 agent[0:n_agents]
        self.mac.zero_grad()
        # 反向传播
        loss.backward()

        # 在这里调用梯度修正方法
        # fixed_gradients_dict存储修正后按参数名以字典存储的梯度
        # info_dict存储修正时的信息
        # decompose_gradients_dict按字典列表形式存储分解后的梯度
        # decompose_gradients_list按二维列表形式存储分解后的梯度，其中Agent为第一维，参数组数为第二维
        if self.args.fix_mode == "pointed":
            fixed_gradients_dict, info_dict, decompose_gradients_dict, decompose_gradients_list = layered_fix(self.mac, self.args, self.fixer,  self.args.param_names_to_fix)
        elif self.args.fix_mode == "adaptive":
            fixed_gradients_dict, info_dict, decompose_gradients_dict, decompose_gradients_list, mean_conflicts, max_conflict_indices = auto_fix(self.mac, self.args, self.fixer)
            if max(mean_conflicts) != 0:
                for index in max_conflict_indices:
                    self.max_conflict_static[index] += 1
        elif self.args.fix_mode == "global":
            fixed_gradients_dict, info_dict, decompose_gradients_dict, decompose_gradients_list = global_fix(self.mac, self.args, self.fixer)
        else:
            raise ValueError(f"Fix mode {self.args.fix_mode} not recognised.")

        # 把梯度挂载回第一个agent里面去
        for name, param in self.mac.agents[0].named_parameters():
            param.grad = fixed_gradients_dict[name]

        # 梯度裁剪和更新
        grad_norm = th.nn.utils.clip_grad_norm_(params, self.args.grad_norm_clip)
        optimiser.step()
        # 让所有agent参数同步
        self.mac.align_params()

        # 记录一些必要的信息
        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            if self.args.fix_mode == "adaptive":
                self.logger.console_logger.info(f"冲突最多统计:{self.max_conflict_static}")
                for i, times in enumerate(self.max_conflict_static):
                    self.logger.log_stat(f"group_{i}_mtimes", times, t_env)
                    self.max_conflict_static[i] = 0

            # 整体信息，记录整体的梯度修正情况
            ## 修正前的梯度范数
            origin_grads_flatten = th.sum(th.stack([th.cat([grad.reshape(-1) for grad in agent_grads]) for agent_grads in decompose_gradients_list]), dim=0)
            self.logger.log_stat("origin_norm", th.norm(origin_grads_flatten, p=2), t_env)
            ## 修正后的梯度范数
            fixed_grads_flatten = th.cat([grad.reshape(-1) for grad in fixed_gradients_dict.values()])
            self.logger.log_stat("fixed_grad_norm", th.norm(fixed_grads_flatten, p=2), t_env)
            ## 前后差值范数
            self.logger.log_stat("origin_fixed_error_norm", th.norm(origin_grads_flatten-fixed_grads_flatten, p=2), t_env)
            # 分组记录信息
            ## 记录各组参数的冲突次数
            for key, value in info_dict.items():
                self.logger.log_stat(f"{key}-proj_times", value["total_proj"], t_env)
            ## 记录各组参数修正前后的梯度范数变化情况
            # 统计不同参数组的范数和前后投影后的差异
            for key, value in decompose_gradients_dict.items():
                origin_group = th.stack(value).sum(dim=0)
                fixed_group = fixed_gradients_dict[key]
                origin_norm = th.norm(origin_group, p=2).item()
                fixed_norm = th.norm(fixed_group, p=2).item()
                error_norm = th.norm(origin_group - fixed_group, p=2).item()

                self.logger.log_stat(f"norm_o_{key}", origin_norm, t_env)
                self.logger.log_stat(f"norm_f_{key}", fixed_norm, t_env)
                self.logger.log_stat(f"norm_e_{key}", error_norm, t_env)
            ## 记录各组参数的平均绝对值
            for key, value in decompose_gradients_dict.items():
                origin_group = th.stack(value).sum(dim=0)
                abs_mean = th.mean(th.abs(origin_group)).item()
                self.logger.log_stat(f"mean_abs_{key}", abs_mean, t_env)
            ## 统计不同参数的冲突次数
            for key, value in decompose_gradients_dict.items():
                proj_times = conflict_count(th.stack(value))
                proj_times = proj_times.sum().item()
                self.logger.log_stat(f"proj_times-{key}", proj_times, t_env)

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            self.logger.log_stat("loss", loss.item(), t_env)
            self.logger.log_stat("hit_prob", hit_prob.item(), t_env)
            self.logger.log_stat("grad_norm", grad_norm, t_env)
            mask_elems = mask.sum().item()
            self.logger.log_stat("td_error_abs", (masked_td_error.abs().sum().item() / mask_elems), t_env)
            self.logger.log_stat("q_taken_mean",
                                 (chosen_action_qvals * mask).sum().item() / (mask_elems * self.args.n_agents), t_env)
            self.logger.log_stat("target_mean", (targets * mask).sum().item() / (mask_elems * self.args.n_agents),
                                 t_env)
            self.log_stats_t = t_env

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int, show_demo=False, save_data=None):
        self.sub_train(batch, t_env, episode_num, self.mac, self.mixer, self.optimiser, self.params,
                       show_demo=show_demo, save_data=save_data)
        if (episode_num - self.last_target_update_episode) / self.args.target_update_interval >= 1.0:
            self._update_targets()
            self.last_target_update_episode = episode_num

    def _update_targets(self):
        self.target_mac.load_state(self.mac)
        if self.mixer is not None:
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        self.logger.console_logger.info("Updated target network")

    def cuda(self):
        self.mac.cuda()
        self.target_mac.cuda()
        if self.mixer is not None:
            self.mixer.cuda()
            self.target_mixer.cuda()

    def save_models(self, path):
        self.mac.save_models(path)
        if self.mixer is not None:
            th.save(self.mixer.state_dict(), "{}/mixer.th".format(path))
        th.save(self.optimiser.state_dict(), "{}/opt.th".format(path))

    def load_models(self, path):
        self.mac.load_models(path)
        # Not quite right but I don't want to save target networks
        self.target_mac.load_models(path)
        if self.mixer is not None:
            self.mixer.load_state_dict(th.load("{}/mixer.th".format(path), map_location=lambda storage, loc: storage))
            self.target_mixer.load_state_dict(th.load("{}/mixer.th".format(path),
                                                      map_location=lambda storage, loc: storage))
        self.optimiser.load_state_dict(th.load("{}/opt.th".format(path), map_location=lambda storage, loc: storage))
