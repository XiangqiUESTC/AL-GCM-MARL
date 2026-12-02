import torch as th
from .basic_controller import BasicMAC
from pymarl.modules.agents import REGISTRY as agent_REGISTRY


class IndependentParamParallelController(BasicMAC):
    """
    与 IndependentParamController API 完全兼容，但底层用 RNNnAgent 并行计算。

    self.agent  : RNNnAgent 实例
    self.agents : RNNnAgent.agents，即 nn.ModuleList[RNNAgent]，
                  agents[i] 就是第 i 个独立参数的 RNNAgent，接口与原来完全一致。
    """

    def __init__(self, scheme, groups, args):
        super().__init__(scheme, groups, args)
        # 暴露 agents 列表，与 IndependentParamController 接口一致
        self.agents = self.agent.agents
        # 初始化时让所有 agent 参数与 agents[0] 对齐
        self.align_params()
        self.hidden_states = None  # [batch, n_agents, hidden]

    # ------------------------------------------------------------------
    # 构建 agent
    # ------------------------------------------------------------------
    def _build_agents(self, input_shape):
        self.agent = agent_REGISTRY[self.args.agent](input_shape, self.args)

    # ------------------------------------------------------------------
    # forward（并行）
    # ------------------------------------------------------------------
    def forward(self, ep_batch, t, test_mode=False):
        agent_inputs = self._build_inputs(ep_batch, t)   # [batch, n_agents, input]
        avail_actions = ep_batch["avail_actions"][:, t]   # [batch, n_agents, n_actions]

        agent_outs, self.hidden_states = self.agent.forward(agent_inputs, self.hidden_states)
        # agent_outs: [batch, n_agents, n_actions]

        if self.agent_output_type == "pi_logits":
            if getattr(self.args, "mask_before_softmax", True):
                agent_outs[avail_actions == 0] = -1e10
            agent_outs = th.nn.functional.softmax(agent_outs, dim=-1)

        return agent_outs  # [batch, n_agents, n_actions]

    # ------------------------------------------------------------------
    # hidden state 管理
    # ------------------------------------------------------------------
    def init_hidden(self, batch_size):
        # [batch, n_agents, hidden]
        self.hidden_states = self.agent.init_hidden().expand(
            batch_size, self.n_agents, self.args.rnn_hidden_dim
        ).clone()

    def init_hidden_for_agent(self, batch_size, agent_index):
        self.hidden_states = self.agents[agent_index].init_hidden().unsqueeze(0).expand(
            batch_size, self.n_agents, -1
        ).clone()

    # ------------------------------------------------------------------
    # 单 agent 前向（兼容 fix_q_learner.calcu_original_loss）
    # ------------------------------------------------------------------
    def forward_through_agent(self, agent_index, ep_batch, t, test_mode=False):
        bs = ep_batch.batch_size
        agent_inputs = BasicMAC._build_inputs(self, ep_batch, t)  # [batch*n_agents, input]
        avail_actions = ep_batch["avail_actions"][:, t]
        reshaped_avail_actions = avail_actions.reshape(bs * self.n_agents, -1)

        if self.hidden_states is None:
            self.init_hidden_for_agent(bs, agent_index)

        agent = self.agents[agent_index]
        h_in = self.hidden_states.reshape(bs * self.n_agents, self.args.rnn_hidden_dim)
        agent_outs, h_out = agent.forward(agent_inputs, h_in)
        self.hidden_states = h_out.view(bs, self.n_agents, -1)

        if self.agent_output_type == "pi_logits":
            if getattr(self.args, "mask_before_softmax", True):
                agent_outs[reshaped_avail_actions == 0] = -1e10

            agent_outs = th.nn.functional.softmax(agent_outs, dim=-1)
            if not test_mode:
                epsilon_action_num = agent_outs.size(-1)
                if getattr(self.args, "mask_before_softmax", True):
                    epsilon_action_num = reshaped_avail_actions.sum(dim=1, keepdim=True).float()

                agent_outs = ((1 - self.action_selector.epsilon) * agent_outs
                              + th.ones_like(agent_outs) * self.action_selector.epsilon / epsilon_action_num)

                if getattr(self.args, "mask_before_softmax", True):
                    agent_outs[reshaped_avail_actions == 0] = 0.0

        return agent_outs.view(bs, self.n_agents, -1)

    # ------------------------------------------------------------------
    # 参数相关
    # ------------------------------------------------------------------
    def parameters(self):
        # 所有 agent 的参数
        return self.agent.parameters()

    def get_agent_params(self, agent_index):
        # 第 agent_index 个 agent 的参数（独立叶节点）
        return self.agents[agent_index].parameters()

    def align_params(self):
        """将 agents[1:n] 的参数与 agents[0] 对齐"""
        state = self.agents[0].state_dict()
        for i in range(1, self.n_agents):
            self.agents[i].load_state_dict(state)

    def zero_grad(self):
        for agent in self.agents:
            for param in agent.parameters():
                if param.grad is not None:
                    param.grad.zero_()

    # ------------------------------------------------------------------
    # 状态保存 / 加载
    # ------------------------------------------------------------------
    def load_state(self, other_mac):
        self.agent.load_state_dict(other_mac.agent.state_dict())

    def cuda(self):
        self.agent.cuda()

    def save_models(self, path):
        for i in range(self.n_agents):
            th.save(self.agents[i].state_dict(), "{}/agent_{}.th".format(path, i))

    def load_models(self, path):
        for i, agent in enumerate(self.agents):
            agent.load_state_dict(
                th.load("{}/agent_{}.th".format(path, i),
                        map_location=lambda storage, loc: storage,
                        weights_only=True)
            )

    # ------------------------------------------------------------------
    # _build_inputs：返回 [batch, n_agents, input]
    # ------------------------------------------------------------------
    def _build_inputs(self, batch, t):
        bs = batch.batch_size
        inputs = [batch["obs"][:, t]]  # [batch, n_agents, obs_dim]
        if self.args.obs_last_action:
            if t == 0:
                inputs.append(th.zeros_like(batch["actions_onehot"][:, t]))
            else:
                inputs.append(batch["actions_onehot"][:, t - 1])
        if self.args.obs_agent_id:
            inputs.append(th.eye(self.n_agents, device=batch.device)
                          .unsqueeze(0).expand(bs, -1, -1))
        return th.cat(inputs, dim=-1)  # [batch, n_agents, input]
