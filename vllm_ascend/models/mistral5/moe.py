# SPDX-License-Identifier: Apache-2.0
import torch
import torch_npu
from torch import nn
from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_reduce
from vllm.models.mistral.mistral5.nvidia.mlp import ClampedReLU2FeedForward  # type: ignore[import-not-found]
from vllm.models.mistral.mistral5.nvidia.sp_residual import local_router_logits  # type: ignore[import-not-found]

from .ops import clamped_relu2_dense, combine_tokens, route_tokens, routed_clamped_relu2


class NanoFFN(ClampedReLU2FeedForward):
    def forward(self, hidden_states):
        x, _ = self.w1(hidden_states)
        output, _ = self.w2(clamped_relu2_dense(x, self.clamp_scale))
        return output


class NanoExperts(nn.Module):
    """BF16 tensor-parallel experts stored in grouped matmul [E, K, N] order."""

    def __init__(
        self,
        *,
        num_experts,
        hidden_size,
        intermediate_size,
        top_k,
        renormalize,
        custom_routing_function,
        activation_clamped_relu2_limit,
        **kwargs,
    ):
        super().__init__()
        if custom_routing_function is None or not renormalize:
            raise ValueError("Nano requires normalized sigmoid routing")
        self.route = custom_routing_function
        self.top_k = top_k
        self.limit = activation_clamped_relu2_limit
        self.reduce_results = True
        width = intermediate_size // get_tensor_model_parallel_world_size()
        self.w1 = nn.Parameter(torch.empty(num_experts, hidden_size, width, dtype=torch.bfloat16), requires_grad=False)
        self.w2 = nn.Parameter(torch.empty(num_experts, width, hidden_size, dtype=torch.bfloat16), requires_grad=False)

    def forward(self, x, router_logits):
        if x.size(0) == 0:
            return x
        scores, ids = self.route(x, router_logits, self.top_k, True)
        grouped, order, ends = route_tokens(x, ids, self.w1.size(0))
        expert_ids = getattr(order, "_sorted_experts", None) if x.size(0) == 1 and x.device.type == "npu" else None
        if expert_ids is not None:
            w1 = torch.index_select(self.w1, 0, expert_ids)
            hidden = torch.bmm(grouped.unsqueeze(1), w1).squeeze(1)
            activated = routed_clamped_relu2(hidden, self.limit)
            w2 = torch.index_select(self.w2, 0, expert_ids)
            output = torch.bmm(activated.unsqueeze(1), w2).squeeze(1)
        else:
            hidden = torch_npu.npu_grouped_matmul(
                x=[grouped], weight=[self.w1], group_list=ends, group_list_type=0, split_item=2, group_type=0
            )[0]
            activated = routed_clamped_relu2(hidden, self.limit)
            output = torch_npu.npu_grouped_matmul(
                x=[activated], weight=[self.w2], group_list=ends, group_list_type=0, split_item=2, group_type=0
            )[0]
        output = combine_tokens(output, order, scores)
        if self.reduce_results:
            output = tensor_model_parallel_all_reduce(output)
        return output


def fuse_moe_allreduce(module):
    """All-reduce routed latent and shared hidden partials in one collective."""
    if not module.shared_experts.w2.reduce_results:
        return
    latent_size = module.routed_expert_norm.weight.numel()
    module.shared_experts.w2.reduce_results = False
    module.experts.reduce_results = False

    def forward(self, ffn_input, router_input, down_proj_input, *, scatter=None, gather_routed=None):
        if gather_routed is not None:
            router_logits = local_router_logits(self.gate, router_input)
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)
            routed_input = gather_routed(routed_input)
        else:
            router_logits, _ = self.gate(router_input)
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)
        routed_output = self.experts(routed_input, router_logits)
        if scatter is not None:
            routed_output = scatter(routed_output)
        shared_output = self.shared_experts(ffn_input)
        combined = tensor_model_parallel_all_reduce(torch.cat((routed_output, shared_output), dim=-1))
        routed_output, shared_output = combined.split((latent_size, combined.size(-1) - latent_size), dim=-1)
        routed_output = routed_output.contiguous()
        shared_output = shared_output.contiguous()
        routed_output = self.routed_expert_norm(routed_output)
        routed_output, _ = self.routed_expert_up_proj(routed_output)
        return routed_output, shared_output

    from types import MethodType

    module.forward = MethodType(forward, module)
