import torch
import torch.nn as nn
import torch.nn.functional as F


class RNNAgent(nn.Module):
    def __init__(self, input_shape, args):
        super(RNNAgent, self).__init__()
        self.args = args

        self.fc1 = nn.Linear(input_shape, args.rnn_hidden_dim)
        self.rnn = nn.GRUCell(args.rnn_hidden_dim, args.rnn_hidden_dim)
        self.fc2 = nn.Linear(args.rnn_hidden_dim, args.n_actions)

    def init_hidden(self):
        return self.fc1.weight.new(1, self.args.rnn_hidden_dim).zero_()

    def forward(self, inputs, hidden_state):
        x = F.relu(self.fc1(inputs))
        h_in = hidden_state.reshape(-1, self.args.rnn_hidden_dim)
        h = self.rnn(x, h_in)
        q = self.fc2(h)
        return q, h


class RNNnAgent(nn.Module):
    """
    将 n 个独立参数的 RNNAgent 合并为一个模块。
    每个 agent 的参数是独立的叶节点（存在 nn.ParameterList 中），
    forward 时将参数 stack 成三维张量，用 einsum 并行计算。

    self.agents[i] 就是第 i 个 RNNAgent，参数完全独立，
    named_parameters() / parameters() / state_dict() 接口与单个 RNNAgent 一致。
    """

    def __init__(self, input_shape, args):
        super(RNNnAgent, self).__init__()
        self.args = args
        self.n_agents = args.n_agents

        # 每个 agent 一个独立的 RNNAgent，参数互相独立
        self.agents = nn.ModuleList(
            [RNNAgent(input_shape, args) for _ in range(self.n_agents)]
        )

    def init_hidden(self):
        # 返回 [1, n_agents, hidden]，同时重建参数缓存
        self._rebuild_param_cache()
        return self.agents[0].fc1.weight.new_zeros(1, self.n_agents, self.args.rnn_hidden_dim)

    def _rebuild_param_cache(self):
        """将各 agent 参数 stack 成三维张量并缓存，避免每次 forward 重复 stack。
        在 init_hidden() 时调用，此时参数已经过 align_params() 同步。"""
        self._fc1_w   = torch.stack([a.fc1.weight    for a in self.agents])  # [n, hidden, input]
        self._fc1_b   = torch.stack([a.fc1.bias      for a in self.agents])  # [n, hidden]
        self._rnn_wih = torch.stack([a.rnn.weight_ih for a in self.agents])  # [n, 3h, h]
        self._rnn_whh = torch.stack([a.rnn.weight_hh for a in self.agents])
        self._rnn_bih = torch.stack([a.rnn.bias_ih   for a in self.agents])  # [n, 3h]
        self._rnn_bhh = torch.stack([a.rnn.bias_hh   for a in self.agents])
        self._fc2_w   = torch.stack([a.fc2.weight    for a in self.agents])  # [n, actions, hidden]
        self._fc2_b   = torch.stack([a.fc2.bias      for a in self.agents])  # [n, actions]

    def forward(self, inputs, hidden_state):
        """
        inputs:       [batch, n_agents, input_shape]
        hidden_state: [batch, n_agents, hidden]
        returns:
            q: [batch, n_agents, n_actions]
            h: [batch, n_agents, hidden]
        """
        x = torch.einsum('bki,kji->bkj', inputs, self._fc1_w) + self._fc1_b
        x = F.relu(x)  # [batch, n, hidden]

        h_in = hidden_state
        gates_i = torch.einsum('bki,kji->bkj', x,    self._rnn_wih) + self._rnn_bih
        gates_h = torch.einsum('bki,kji->bkj', h_in, self._rnn_whh) + self._rnn_bhh
        r_i, z_i, n_i = gates_i.chunk(3, dim=-1)
        r_h, z_h, n_h = gates_h.chunk(3, dim=-1)
        r = torch.sigmoid(r_i + r_h)
        z = torch.sigmoid(z_i + z_h)
        n_gate = torch.tanh(n_i + r * n_h)
        h_out = (1 - z) * n_gate + z * h_in

        q = torch.einsum('bki,kji->bkj', h_out, self._fc2_w) + self._fc2_b

        return q, h_out
