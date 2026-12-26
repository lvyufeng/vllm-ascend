# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 Nano text decoder for MXFP4 and W8A8_DYNAMIC checkpoints."""

from unittest.mock import patch

import torch
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.linear import StackedColumnParallelLinear
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.models.mistral.common.layer_pattern import blocks_of_sublayers  # type: ignore[import-not-found]
from vllm.models.mistral.mistral5.nvidia import model as mistral5  # type: ignore[import-not-found]
from vllm.models.mistral.mistral5.nvidia import moe  # type: ignore[import-not-found]

from .attention import NanoGDP
from .config import validate_mistral5_quant_config
from .moe import NanoExperts, NanoFFN, fuse_moe_allreduce
from .ops import copy_expert_shard, dequantize_expert_shard
from .sparse_mqa import NanoSparseMQA
from .wide_residual import install as install_wide_residual

_MAX_PENDING_EXPERT_BYTES = 64 * 1024 * 1024


def _validate_channel_param(tensor: torch.Tensor, raw_name: str) -> None:
    """Check checkpoint data on the host, before copying into BF16 parameters."""
    if tensor.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"Unexpected W8A8 channel parameter dtype for {raw_name}: {tensor.dtype}")
    if tensor.ndim != 2 or tensor.shape[1] != 1:
        raise ValueError(f"Expected W8A8 shape [rows, 1] for {raw_name}, got {tuple(tensor.shape)}")
    if raw_name.endswith(".weight_offset"):
        if torch.count_nonzero(tensor).item():
            raise ValueError(f"Non-zero W8A8 weight offset is not supported: {raw_name}")
    else:
        scale = tensor.to(torch.bfloat16)
        if not (torch.isfinite(scale) & (scale > 0)).all().item():
            raise ValueError(f"Expected finite positive W8A8 scales for {raw_name}")


class AscendMistral5NanoForCausalLM(mistral5.Mistral5ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        install_wide_residual()
        validate_mistral5_quant_config(getattr(vllm_config, "quant_config", None))
        from vllm_ascend.attention.attention_v1 import AscendAttentionBackend

        config = vllm_config.model_config.hf_text_config
        # Upstream hard-codes the layer constructors. Scope substitutions to
        # construction until vLLM exposes factories. The full-attention blocks
        # are re-identified as DSA layers by ``index_topk_pattern``; the
        # Ascend sparse-MQA layer keeps its indexer key in the MQA cache rows,
        # so the upstream shared top-k scratch buffer can stay zero-width.
        with (
            patch.object(config, "index_topk", 0, create=True),
            patch.multiple(
                mistral5,
                MistralGDPAttention=NanoGDP,
                MistralSparseMQAAttention=NanoSparseMQA,
                ClampedReLU2FeedForward=NanoFFN,
            ),
            patch.multiple(moe, FusedMoEFactory=NanoExperts, ClampedReLU2FeedForward=NanoFFN),
        ):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        AscendAttentionBackend.uses_contiguous_cache_components = True
        for module in self.modules():
            if isinstance(module, moe.MistralLatentMoE) and module.shared_experts is not None:
                fuse_moe_allreduce(module)

    def _init_moe_metadata(self):
        # TP-only grouped experts have no FusedMoE expert map or EPLB state.
        config = self.config
        self.expert_weights = []
        self.moe_layers = [
            layer.mlp.experts for layer in self.model.layers if isinstance(layer.mlp, moe.MistralLatentMoE)
        ]
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = config.n_group
        self.num_shared_experts = config.n_shared_experts
        self.num_routed_experts = self.num_logical_experts = config.n_routed_experts
        self.num_physical_experts = self.num_local_physical_experts = config.n_routed_experts
        self.num_redundant_experts = 0

    @torch.no_grad()
    def load_weights(self, weights):
        """Stream TP shards, using the allocated parameter dtype to select each expert path."""
        from .mtp import cache_mtp_weight, clear_mtp_weight_cache

        clear_mtp_weight_cache()
        blocks = blocks_of_sublayers(self.config.hybrid_layer_pattern)
        rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        loaded_experts = set()
        loaded_expert_params: set[str] = set()
        loaded_parts: dict[tuple[str, int], set[str]] = {}
        pending: dict[tuple[str, int], tuple[str, torch.Tensor | torch.Size]] = {}
        pending_bytes = 0
        params = dict(self.named_parameters())
        mapper = self._packed_weights_mapper()
        seen = set()

        def text_weights():
            """Send text shards to vLLM, caching the draft and loading expert shards directly."""
            nonlocal pending_bytes
            for raw_name, tensor in weights:
                if raw_name.startswith("mtp_"):
                    cache_mtp_weight(raw_name, tensor)
                    continue
                name = mistral5.map_mistral5_weight_name(raw_name, blocks)
                if name is None or name.endswith((".qscale_weight", ".qscale_act")):
                    continue
                if ".experts." not in name:
                    if name in seen:
                        raise ValueError(f"Duplicate Nano text weight {raw_name}")
                    seen.add(name)
                    # Use the same layer-specific mapping as AutoWeightsLoader:
                    # wq belongs to qkv_proj on DSA but wqkv_gate on GDP.
                    target = params.get(mapper.map_name(name) if mapper is not None else name)
                    if tensor.dtype == torch.int8:
                        if not name.endswith(".weight"):
                            raise ValueError(f"Unexpected int8 text scale for {raw_name}")
                        if tensor.ndim != 2:
                            raise ValueError(f"Expected 2-D int8 text weight for {raw_name}, got {tuple(tensor.shape)}")
                        if target is None or target.dtype != torch.int8:
                            raise ValueError(f"Unexpected int8 text weight {raw_name} for parameter {name}")
                    elif tensor.dtype not in (torch.bfloat16, torch.float32):
                        raise ValueError(f"Unexpected text weight dtype for {raw_name}: {tensor.dtype}")
                    elif target is not None and target.dtype == torch.int8 and name.endswith(".weight"):
                        raise ValueError(f"Expected int8 W8A8 weight for {name}, got {tensor.dtype} from {raw_name}")
                    if name.endswith((".weight_scale", ".weight_offset")):
                        _validate_channel_param(tensor, raw_name)
                    yield name, tensor
                    continue

                prefix, _, suffix = name.partition(".experts.")
                components = suffix.split(".")
                if len(components) != 3:
                    raise ValueError(f"Malformed expert weight name {raw_name}")
                expert, projection, leaf = components
                if projection not in ("w1", "w2"):
                    raise ValueError(f"Unexpected Nano expert projection {raw_name}")
                destination = f"{prefix}.experts.{projection}"
                index = int(expert)
                if not 0 <= index < self.num_routed_experts:
                    raise ValueError(f"Invalid expert index in {raw_name}")
                target_param = params.get(destination)
                if target_param is None:
                    raise ValueError(f"Unknown expert projection parameter {destination} in {raw_name}")
                if target_param.dtype == torch.int8:
                    # W8A8_DYNAMIC ModelSlim experts: keep int8 weights and
                    # per-output-channel scales; TP splits output rows for w1
                    # and input columns for w2, matching the BF16 path.
                    if leaf not in ("weight", "weight_scale", "weight_offset"):
                        raise ValueError(f"Unexpected W8A8 expert tensor {raw_name}")
                    key = (destination, index)
                    parts = loaded_parts.setdefault(key, set())
                    if key in loaded_experts or leaf in parts:
                        raise ValueError(f"Duplicate W8A8 expert tensor {raw_name}")
                    if leaf == "weight":
                        if tensor.ndim != 2 or tensor.dtype != torch.int8:
                            raise ValueError(f"Expected 2-D int8 expert weight for {raw_name}")
                        target = target_param[index]
                        if projection == "w1":
                            if tensor.shape[0] % tp_size:
                                raise ValueError(f"TP split crosses expert rows in {raw_name}")
                            local = tensor.chunk(tp_size, dim=0)[rank]
                        else:
                            if tensor.shape[1] % tp_size:
                                raise ValueError(f"TP split crosses expert input in {raw_name}")
                            local = tensor.chunk(tp_size, dim=1)[rank]
                        shard = local.t().contiguous()
                        if target.shape != shard.shape:
                            raise ValueError(
                                f"Unexpected W8A8 {leaf} shape for {raw_name}: "
                                f"{tuple(shard.shape)} vs {tuple(target.shape)}"
                            )
                        target.copy_(shard)
                        loaded_expert_params.add(destination)
                    else:
                        _validate_channel_param(tensor, raw_name)
                        part = leaf.removeprefix("weight_")
                        scale_name = f"{prefix}.experts.{projection}_{part}"
                        scale_param = params.get(scale_name)
                        if scale_param is None:
                            raise ValueError(f"Missing W8A8 expert parameter {scale_name}")
                        target = scale_param[index]
                        flat = tensor.reshape(-1)
                        if projection == "w1":
                            if flat.numel() % tp_size:
                                raise ValueError(f"TP split crosses expert scale in {raw_name}")
                            local = flat.chunk(tp_size)[rank]
                        else:
                            local = flat
                        if target.numel() != local.numel():
                            raise ValueError(
                                f"Unexpected W8A8 {leaf} size for {raw_name}: {local.numel()} vs {target.numel()}"
                            )
                        target.copy_(local.to(dtype=target.dtype))
                        loaded_expert_params.add(scale_name)
                    parts.add(leaf)
                    if len(parts) == 3:
                        loaded_experts.add(key)
                    continue

                if target_param.dtype != torch.bfloat16:
                    raise ValueError(f"Unsupported expert parameter dtype {target_param.dtype} at {destination}")
                if tensor.dtype == torch.int8:
                    raise ValueError(
                        f"Unexpected int8 expert tensor {raw_name} for BF16 fallback experts at {destination}"
                    )
                key = (destination, index)
                previous = pending.get(key)
                if (
                    key in loaded_experts
                    or leaf not in ("weight", "weight_scale")
                    or (previous and previous[0] == leaf)
                ):
                    raise ValueError(f"Unexpected or duplicate expert tensor {raw_name}")
                shard = copy_expert_shard(tensor, projection, rank, tp_size)
                target = params[destination][index]
                rows, packed_cols = shard.shape
                expanded_cols = packed_cols * (2 if leaf == "weight" else 32)
                if target.shape != (expanded_cols, rows):
                    raise ValueError(f"Unexpected {leaf} shape for {raw_name}: {shard.shape}")

                if previous is None:
                    if pending_bytes + shard.nbytes <= _MAX_PENDING_EXPERT_BYTES:
                        pending[key] = (leaf, shard)
                        pending_bytes += shard.nbytes
                    else:
                        # The final BF16 parameter already owns storage for this
                        # projection. BF16 represents every packed byte exactly.
                        target.view(-1)[: shard.numel()].copy_(shard.view(-1))
                        pending[key] = (leaf, shard.shape)
                    continue

                _, other = pending.pop(key)
                if isinstance(other, torch.Size):
                    other = target.view(-1)[: other.numel()].to(device="cpu", dtype=torch.uint8).view(other)
                else:
                    pending_bytes -= other.nbytes
                weight, scale = (shard, other) if leaf == "weight" else (other, shard)
                target.copy_(dequantize_expert_shard(weight, scale))
                loaded_experts.add(key)

        loaded = AutoWeightsLoader(self).load_weights(text_weights(), mapper=mapper)
        expected = self.num_moe_layers * self.num_routed_experts * 2
        if pending or len(loaded_experts) != expected:
            raise ValueError(
                f"Incomplete Nano expert checkpoint: loaded {len(loaded_experts)} of {expected} projections"
            )
        loaded.update(name for name, _ in loaded_experts)
        loaded.update(loaded_expert_params)
        # Pixtral consumes the inner loader's result, so the outer default loader
        # cannot detect missing parameters or a partially filled QKV/conv stack.
        missing = params.keys() - loaded
        if mapper is not None:
            for raw_prefix, (packed_prefix, _) in mapper.orig_to_new_stacked.items():
                if packed_prefix.endswith(".qkv_proj."):
                    for suffix in ("weight", "weight_scale", "weight_offset"):
                        if packed_prefix + suffix in params and raw_prefix + suffix not in seen:
                            missing.add(raw_prefix + suffix)
        for name, module in self.named_modules():
            if isinstance(module, StackedColumnParallelLinear):
                missing.update(f"{name}.{shard}" for shard in module.pop_missing_shards())
        if missing:
            raise ValueError(f"Incomplete Nano text checkpoint, missing {sorted(missing)[:8]}")
        for module in self.modules():
            prepare_conv_weight = getattr(module, "_prepare_decode_conv_weight", None)
            if prepare_conv_weight is not None:
                prepare_conv_weight()
            prepare_proj_weight = getattr(module, "_prepare_fused_proj_weight", None)
            if prepare_proj_weight is not None:
                prepare_proj_weight()
        return loaded
