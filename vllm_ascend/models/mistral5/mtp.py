# SPDX-License-Identifier: Apache-2.0
"""Ascend sequential MTP drafter for Mistral 5 Nano (dense MQA draft)."""

import copy
from collections.abc import Iterable
from typing import ClassVar

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.config import VerifyAndUpdateConfig
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    maybe_prefix,
)
from vllm.models.mistral.mistral5.nvidia import moe
from vllm.models.mistral.mistral5.nvidia.mtp import (
    Mistral5MTPInputProjection,
    map_mistral5_mtp_weight_name,
)

from .attention import NanoMQA
from .moe import NanoExperts, NanoFFN, fuse_moe_allreduce
from .ops import copy_expert_shard, dequantize_expert_shard
from .wide_residual import install as install_wide_residual

_MAX_PENDING_EXPERT_BYTES = 64 * 1024 * 1024
_cached_mtp_weights: list[tuple[str, torch.Tensor]] | None = None


def clear_mtp_weight_cache():
    global _cached_mtp_weights
    _cached_mtp_weights = None


def cache_mtp_weight(name: str, tensor: torch.Tensor):
    global _cached_mtp_weights
    if _cached_mtp_weights is None:
        _cached_mtp_weights = []
    _cached_mtp_weights.append((name, tensor.detach().to("cpu", copy=True)))


class _NanoMTPDecoderLayer(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config,
        is_moe: bool,
        prefix: str,
    ) -> None:
        super().__init__()
        if not is_moe:
            raise NotImplementedError("Ascend Mistral5 MTP only supports the MoE draft head")
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = NanoMQA(
            vllm_config=vllm_config,
            config=config,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=None,
            has_indexer=False,
            reduce_results=True,
        )
        self.has_shortcut = bool(getattr(config, "latent_moe_shortcut", False))
        self.mlp = moe.MistralLatentMoE(
            vllm_config=vllm_config,
            config=config,
            prefix=f"{prefix}.mlp",
            has_shortcut=self.has_shortcut,
            uses_wide_residual=False,
        )

    def forward(self, hidden_states, residual):
        if residual is None:
            residual = hidden_states
            normed_attn = self.input_layernorm(hidden_states)
        else:
            normed_attn, residual = self.input_layernorm(hidden_states, residual)

        shortcut_in = residual if self.has_shortcut else None
        attn_out = self.self_attn(normed_attn)
        normed_ffn, residual = self.post_attention_layernorm(attn_out, residual)

        if self.has_shortcut:
            routed_in = self.mlp.shortcut_norm(shortcut_in)
        else:
            routed_in = normed_ffn
        routed_out, shared_out = self.mlp(normed_ffn, routed_in, routed_in)
        return routed_out + shared_out, residual


class _NanoMTPModel(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config,
        layer_offset: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_offset = layer_offset
        hidden_size = config.hidden_size

        # Placeholder replaced by load_eagle_model with the target's embeddings.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        norm_strategy = getattr(config, "mtp_norm_strategy", "eagle")
        self.norm_e = None
        self.norm_h = None
        if norm_strategy == "megatron":
            self.norm_e = RMSNorm(hidden_size, eps=config.rms_norm_eps)
            self.norm_h = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        elif norm_strategy != "eagle":
            raise ValueError(f"Unsupported Mistral 5 MTP norm_strategy={norm_strategy!r}")

        self.eagle_linear = Mistral5MTPInputProjection(
            hidden_size * 2,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "eagle_linear"),
        )

        ffn_types = getattr(config, "ffn_layer_types", ["moe"] * config.num_hidden_layers)
        self.layers = nn.ModuleDict(
            {
                str(layer_offset + i): _NanoMTPDecoderLayer(
                    vllm_config=vllm_config,
                    config=config,
                    is_moe=(ffn_types[i] == "moe"),
                    prefix=maybe_prefix(prefix, f"layers.{layer_offset + i}"),
                )
                for i in range(config.num_hidden_layers)
            }
        )
        self.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del positions
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        if self.norm_e is not None:
            inputs_embeds = self.norm_e(inputs_embeds)
            hidden_states = self.norm_h(hidden_states)
        x = self.eagle_linear(inputs_embeds, hidden_states)
        residual = None
        for i in range(self.config.num_hidden_layers):
            layer = self.layers[str(self.layer_offset + i)]
            x, residual = layer(x, residual)
        if residual is not None:
            x, _ = self.norm(x, residual)
        else:
            x = self.norm(x)
        return x


class AscendMistral5MTP(nn.Module):
    has_own_embed_tokens = False
    has_own_lm_head = False

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["wq", "wk", "wv"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        install_wide_residual()
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        assert speculative_config.draft_model_config is not None
        target_model_config = vllm_config.model_config
        target_quant_config = vllm_config.quant_config
        self.layer_offset = target_model_config.get_total_num_hidden_layers()

        draft_model_config = copy.copy(speculative_config.draft_model_config)
        draft_hf_config = draft_model_config.hf_config.get_text_config()
        draft_model_config.hf_config = draft_hf_config
        draft_model_config.hf_text_config = draft_hf_config
        draft_model_config.max_model_len = target_model_config.max_model_len
        # Dense debug draft: no indexer/SFA metadata is needed for MTP.
        for field in (
            "index_topk",
            "index_n_heads",
            "index_head_dim",
            "index_kv_dtype",
            "index_topk_pattern",
            "indexer_norm_eps",
            "dsa_fp8_indexer",
            "dsa_fp8_kv_cache",
        ):
            if hasattr(draft_hf_config, field):
                delattr(draft_hf_config, field)
        # The draft head intentionally stays BF16: its weights are the
        # original MXFP4 checkpoint (dequantized on load), while the target
        # model may be a W8A8 ModelSlim conversion.
        draft_quant_config = None
        self.config = draft_hf_config
        self.quant_config = draft_quant_config
        vllm_config.model_config = draft_model_config
        vllm_config.quant_config = draft_quant_config
        try:
            from unittest.mock import patch

            with patch.multiple(
                moe,
                FusedMoEFactory=NanoExperts,
                ClampedReLU2FeedForward=NanoFFN,
            ):
                self.model = _NanoMTPModel(
                    vllm_config=vllm_config,
                    config=draft_hf_config,
                    layer_offset=self.layer_offset,
                    prefix=maybe_prefix(prefix, "model"),
                )
        finally:
            vllm_config.model_config = target_model_config
            vllm_config.quant_config = target_quant_config

        for module in self.modules():
            if isinstance(module, moe.MistralLatentMoE) and module.shared_experts is not None:
                fuse_moe_allreduce(module)

        self.lm_head = ParallelLMHead(
            draft_hf_config.vocab_size,
            draft_hf_config.hidden_size,
            quant_config=None,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(
            draft_hf_config.vocab_size,
            soft_cap=getattr(draft_hf_config, "softmax_tanh_gating", None),
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(self, input_ids, positions, hidden_states, inputs_embeds=None):
        return self.model(input_ids, positions, hidden_states, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def is_checkpoint_tensor_used(self, name: str) -> bool:
        return name.startswith("mtp_")

    def _packed_weights_mapper(self) -> WeightsMapper:
        stacked: dict[str, tuple[str, int | str]] = {}
        for i in range(self.config.num_hidden_layers):
            attn = f"model.layers.{self.layer_offset + i}.self_attn"
            stacked[f"{attn}.wq."] = (f"{attn}.qkv_proj.", "q")
            stacked[f"{attn}.wk."] = (f"{attn}.qkv_proj.", "k")
            stacked[f"{attn}.wv."] = (f"{attn}.qkv_proj.", "v")
        return WeightsMapper(orig_to_new_stacked=stacked)

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        global _cached_mtp_weights
        if _cached_mtp_weights:
            weight_source = _cached_mtp_weights
            _cached_mtp_weights = None
        else:
            weight_source = weights
        rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        n_experts = int(getattr(self.config, "n_routed_experts", 512))
        latent_shortcut = bool(getattr(self.config, "latent_moe_shortcut", False))
        params = dict(self.named_parameters())
        loaded_experts: set[tuple[str, int]] = set()
        pending: dict[tuple[str, int], tuple[str, torch.Tensor | torch.Size]] = {}
        pending_bytes = 0

        def text_weights():
            nonlocal pending_bytes
            seen = set()
            for raw_name, tensor in weight_source:
                if not raw_name.startswith("mtp_"):
                    continue
                if ".indexer." in raw_name or raw_name.endswith((".qscale_weight", ".qscale_act")):
                    continue
                name = map_mistral5_mtp_weight_name(
                    raw_name, self.layer_offset, latent_moe_shortcut=latent_shortcut
                )
                if name is None:
                    continue
                if ".experts." not in name:
                    if name in seen:
                        raise ValueError(f"Duplicate MTP text weight {raw_name}")
                    seen.add(name)
                    if tensor.dtype not in (torch.bfloat16, torch.float32):
                        raise ValueError(f"Expected BF16 or FP32 MTP weight for {raw_name}, got {tensor.dtype}")
                    yield name, tensor
                    continue

                prefix, suffix = name.split(".experts.")
                expert, projection, leaf = suffix.split(".")
                destination = f"{prefix}.experts.{projection}"
                index = int(expert)
                if not 0 <= index < n_experts:
                    raise ValueError(f"Invalid expert index in {raw_name}")
                key = (destination, index)
                previous = pending.get(key)
                if (
                    key in loaded_experts
                    or leaf not in ("weight", "weight_scale")
                    or (previous and previous[0] == leaf)
                ):
                    raise ValueError(f"Unexpected or duplicate MTP expert tensor {raw_name}")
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

        loaded = AutoWeightsLoader(self).load_weights(
            text_weights(), mapper=self._packed_weights_mapper()
        )
        expected = self.config.num_hidden_layers * n_experts * 2
        if pending or len(loaded_experts) != expected:
            raise ValueError(
                f"Incomplete MTP expert checkpoint: loaded {len(loaded_experts)} of {expected} projections"
            )
        loaded.update(name for name, _ in loaded_experts)
        placeholders = {"model.embed_tokens.weight", "lm_head.weight"}
        missing = params.keys() - loaded - placeholders
        if missing:
            raise ValueError(f"Missing MTP parameters: {sorted(missing)[:8]}")
        return loaded | placeholders


class Mistral5MTPConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config):
        config = model_config.hf_text_config
        if (config.hidden_size, config.moe_latent_size, config.linear_num_householder) != (3072, 768, 3):
            raise ValueError("Ascend Mistral5 MTP supports the Nano preview checkpoint only")
        if model_config.dtype != torch.bfloat16:
            raise ValueError("Mistral5 MTP requires --dtype bfloat16")
        # The MTP draft stays BF16 even when the target uses --quantization
        # ascend; its packed MXFP4 experts are dequantized on load.
        model_config.quantization = None
        model_config.quantization_config = None
        model_config.model_arch_config.quantization_config = None
        for cfg in (model_config.hf_config, config):
            if hasattr(cfg, "quantization_config"):
                del cfg.quantization_config
        for field in (
            "index_topk",
            "index_n_heads",
            "index_head_dim",
            "index_kv_dtype",
            "index_topk_pattern",
            "indexer_norm_eps",
            "dsa_fp8_indexer",
            "dsa_fp8_kv_cache",
        ):
            if hasattr(config, field):
                delattr(config, field)

    @staticmethod
    def verify_and_update_config(vllm_config):
        pass
