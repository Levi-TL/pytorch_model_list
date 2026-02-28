# Copyright 2025 The LLAMA4 and HuggingFace Inc. team. All rights reserved.
#
# MindSpore 侧 Llama4 modeling：按 PyTorch_MindSpore_API_MAPPING.md 由 decoupling_code/modeling_llama4.py 转换。
# 示例已转换：Llama4TextRMSNorm、Llama4TextL2Norm、Llama4TextMLP；完整模型需逐层转换。

from __future__ import annotations

import mindspore
import mindspore.nn as nn
import mindspore.mint as mint
from mindspore import Parameter

from .configuration_llama4 import Llama4TextConfig

# 激活函数映射（与 decoupling_code/utils ACT2FN 对齐，使用 mint 可用 API）
_gelu_cell = mint.nn.GELU()
ACT2FN = {
    "gelu": _gelu_cell,
    "relu": mint.nn.ReLU(),
    "silu": mint.nn.functional.silu,
    "selu": mint.nn.functional.selu,
    "gelu_new": _gelu_cell,
    "quick_gelu": lambda x: x * mint.sigmoid(1.702 * x),
}


class Llama4TextRMSNorm(nn.Cell):
    """Llama4 RMSNorm，等价于 T5LayerNorm。由 PyTorch Llama4TextRMSNorm 按映射规则转换。"""

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = Parameter(mint.ones(hidden_size), name="weight")

    def _norm(self, x):
        return x * mint.rsqrt(mint.pow(x, 2).mean(axis=-1, keep_dims=True) + self.eps)

    def construct(self, x):
        output = self._norm(x.astype(mindspore.float32)).astype(x.dtype)
        return output * self.weight


class Llama4TextL2Norm(nn.Cell):
    """由 PyTorch Llama4TextL2Norm 按映射规则转换。"""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def _norm(self, x):
        return x * mint.rsqrt(mint.pow(x, 2).mean(axis=-1, keep_dims=True) + self.eps)

    def construct(self, x):
        return self._norm(x.astype(mindspore.float32)).astype(x.dtype)


class Llama4TextMLP(nn.Cell):
    """由 PyTorch Llama4TextMLP 按映射规则转换。"""

    def __init__(self, config: Llama4TextConfig, intermediate_size=None):
        super().__init__()
        if intermediate_size is None:
            intermediate_size = config.intermediate_size
        self.config = config
        self.gate_proj = mint.nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.up_proj = mint.nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = mint.nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.activation_fn = ACT2FN.get(config.hidden_act, mint.nn.functional.silu)

    def construct(self, x):
        down_proj = self.activation_fn(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(down_proj)


class Llama4TextExperts(nn.Cell):
    """由 PyTorch Llama4TextExperts 按映射规则转换。"""

    def __init__(self, config: Llama4TextConfig):
        super().__init__()
        self.num_experts = config.num_local_experts
        self.intermediate_size = config.intermediate_size
        self.hidden_size = config.hidden_size
        self.expert_dim = self.intermediate_size
        self.gate_up_proj = Parameter(mint.zeros((self.num_experts, self.hidden_size, 2 * self.expert_dim)), name="gate_up_proj")
        self.down_proj = Parameter(mint.empty((self.num_experts, self.expert_dim, self.hidden_size)), name="down_proj")
        self.act_fn = ACT2FN.get(config.hidden_act, mint.nn.functional.silu)

    def construct(self, hidden_states):
        # hidden_states: (batch*token, hidden_size) -> view (num_experts, -1, hidden_size)
        num_experts = self.gate_up_proj.shape[0]
        hidden_states = hidden_states.reshape(num_experts, -1, self.hidden_size)
        gate_up = mint.matmul(hidden_states, self.gate_up_proj)
        gate, up = mint.split(gate_up, self.expert_dim, dim=-1)
        next_states = mint.matmul(up * self.act_fn(gate), self.down_proj)
        return next_states.reshape(-1, self.hidden_size)


class Llama4Router(nn.Cell):
    """由 PyTorch Llama4Router 按映射规则转换（继承 Linear 改为组合）。"""

    def __init__(self, config: Llama4TextConfig):
        super().__init__()
        self.num_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok
        self.linear = mint.nn.Linear(config.hidden_size, config.num_local_experts, bias=False)

    def construct(self, hidden_states):
        router_logits = self.linear(hidden_states)
        router_top_value, router_indices = mint.topk(router_logits, self.top_k, dim=1)
        router_scores = mint.full_like(router_logits, float("-inf"))
        # scatter: router_scores[i, router_indices[i, k]] = router_top_value[i, k]
        from mindspore.ops import tensor_scatter_elements
        batch, k = router_indices.shape
        batch_idx = mint.arange(batch).reshape(-1, 1).astype(router_indices.dtype)
        batch_idx = batch_idx + mint.zeros((batch, k), dtype=router_indices.dtype)
        indices = mint.stack([batch_idx, router_indices], dim=-1)
        router_scores = tensor_scatter_elements(router_scores, indices, router_top_value, axis=1, reduction="none")
        router_scores = mint.nn.functional.silu(router_scores.astype(mindspore.float32)).astype(router_scores.dtype)
        return router_scores, router_logits


class Llama4TextMoe(nn.Cell):
    """由 PyTorch Llama4TextMoe 按映射规则转换。"""

    def __init__(self, config: Llama4TextConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.hidden_dim = config.hidden_size
        self.num_experts = config.num_local_experts
        self.experts = Llama4TextExperts(config)
        self.router = Llama4Router(config)
        self.shared_expert = Llama4TextMLP(config)

    def construct(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_scores, router_logits = self.router(hidden_states)
        n_rep = router_scores.shape[1]
        routed_in = mint.tile(hidden_states, (n_rep, 1))
        routed_in = routed_in * router_scores.transpose().reshape(-1, 1)
        routed_out = self.experts(routed_in)
        out = self.shared_expert(hidden_states)
        out = out + routed_out.reshape(n_rep, -1, routed_out.shape[-1]).sum(axis=0)
        return out, router_logits


# 以下为占位：Llama4TextRotaryEmbedding、Llama4TextAttention、Llama4TextModel、Llama4ForCausalLM 等
# 需按 decoupling_code/modeling_llama4.py 结构，依 PyTorch_MindSpore_API_MAPPING.md 逐类转换后在此补充。

__all__ = [
    "Llama4TextRMSNorm",
    "Llama4TextL2Norm",
    "Llama4TextMLP",
    "Llama4TextExperts",
    "Llama4Router",
    "Llama4TextMoe",
]
