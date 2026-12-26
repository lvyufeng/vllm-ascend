# SPDX-License-Identifier: Apache-2.0
import torch
import torch_npu
from torch import nn
from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_reduce
from vllm.models.mistral.mistral5.nvidia.mlp import ClampedReLU2FeedForward  # type: ignore[import-not-found]
from vllm.models.mistral.mistral5.nvidia.sp_residual import local_router_logits  # type: ignore[import-not-found]

from .config import quant_prefix_for_description
from .ops import clamped_relu2_dense, combine_tokens, route_tokens, routed_clamped_relu2


class NanoFFN(ClampedReLU2FeedForward):
    def forward(self, hidden_states):
        x, _ = self.w1(hidden_states)
        output, _ = self.w2(clamped_relu2_dense(x, self.clamp_scale))
        return output


def _is_w8a8_experts(quant_config, prefix: str | None) -> bool:
    """Whether the routed experts under ``prefix`` are quantized by ModelSlim."""
    description = getattr(quant_config, "quant_description", None)
    if not isinstance(description, dict) or not prefix:
        return False
    prefix = quant_prefix_for_description(prefix)
    key = f"{prefix}.0.w1.weight"
    quant_type = description.get(key)
    if quant_type is None:
        # Some ModelSlim exports may omit expert zero; accept any expert key.
        prefix_dot = prefix + "."
        for name, value in description.items():
            if name.startswith(prefix_dot) and name.endswith(".w1.weight"):
                quant_type = value
                break
    return quant_type == "W8A8_DYNAMIC"


class NanoExperts(nn.Module):
    """Tensor-parallel experts stored in grouped matmul [E, K, N] order.

    The original checkpoint path uses BF16 weights (dequantized from packed
    MXFP4 on load).  A converted ModelSlim checkpoint uses per-channel int8
    weights and ``npu_grouped_matmul`` with per-token activation scales.
    """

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
        self.w8a8 = _is_w8a8_experts(kwargs.get("quant_config"), kwargs.get("prefix"))
        width = intermediate_size // get_tensor_model_parallel_world_size()
        weight_dtype = torch.int8 if self.w8a8 else torch.bfloat16
        self.w1 = nn.Parameter(
            torch.empty(num_experts, hidden_size, width, dtype=weight_dtype),
            requires_grad=False,
        )
        self.w2 = nn.Parameter(
            torch.empty(num_experts, width, hidden_size, dtype=weight_dtype),
            requires_grad=False,
        )
        if self.w8a8:
            # Per-output-channel scales/offsets are stored flattened along the
            # output dimension, matching Ascend W8A8 MoE grouped matmul.
            self.w1_scale = nn.Parameter(
                torch.empty(num_experts, width, dtype=torch.bfloat16),
                requires_grad=False,
            )
            self.w1_offset = nn.Parameter(
                torch.empty(num_experts, width, dtype=torch.bfloat16),
                requires_grad=False,
            )
            self.w2_scale = nn.Parameter(
                torch.empty(num_experts, hidden_size, dtype=torch.bfloat16),
                requires_grad=False,
            )
            self.w2_offset = nn.Parameter(
                torch.empty(num_experts, hidden_size, dtype=torch.bfloat16),
                requires_grad=False,
            )

    def _forward_w8a8(self, x, router_logits):
        scores, ids = self.route(x, router_logits, self.top_k, True)
        grouped, order, ends = route_tokens(x, ids, self.w1.size(0))
        quantized_input, input_scale = torch_npu.npu_dynamic_quant(grouped, dst_type=torch.int8)
        hidden = torch_npu.npu_grouped_matmul(
            x=[quantized_input],
            weight=[self.w1],
            scale=[self.w1_scale],
            bias=None,
            per_token_scale=[input_scale],
            split_item=2,
            group_type=0,
            group_list=ends,
            group_list_type=0,
            output_dtype=torch.bfloat16,
        )[0]
        activated = routed_clamped_relu2(hidden, self.limit)
        quantized_activated, activated_scale = torch_npu.npu_dynamic_quant(activated, dst_type=torch.int8)
        output = torch_npu.npu_grouped_matmul(
            x=[quantized_activated],
            weight=[self.w2],
            scale=[self.w2_scale],
            bias=None,
            per_token_scale=[activated_scale],
            split_item=2,
            group_type=0,
            group_list=ends,
            group_list_type=0,
            output_dtype=torch.bfloat16,
        )[0]
        output = combine_tokens(output, order, scores)
        if self.reduce_results:
            output = tensor_model_parallel_all_reduce(output)
        return output

    def forward(self, x, router_logits):
        if x.size(0) == 0:
            return x
        if self.w8a8:
            return self._forward_w8a8(x, router_logits)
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
