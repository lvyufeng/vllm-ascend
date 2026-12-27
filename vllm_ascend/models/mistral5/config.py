# SPDX-License-Identifier: Apache-2.0
from collections.abc import Iterable

import torch
from vllm.config import CompilationMode, CUDAGraphMode
from vllm.model_executor.models.config import VerifyAndUpdateConfig

# 55 x 55 patches at spatial_merge_size 2 plus row-break and image-end tokens.
_MIN_VISION_TOKENS = 55 * 55 + 55


class Mistral5NanoConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config):
        config = model_config.hf_text_config
        if (config.hidden_size, config.moe_latent_size, config.linear_num_householder) != (3072, 768, 3):
            raise ValueError("Ascend Mistral 5 currently supports the Nano preview checkpoint only")
        if model_config.dtype != torch.bfloat16:
            raise ValueError("Mistral 5 Nano requires --dtype bfloat16")
        mm = model_config.multimodal_config
        vision_config = getattr(getattr(model_config, "hf_config", None), "vision_config", None)
        if mm is not None and not mm.language_model_only:
            if vision_config is None:
                raise ValueError("Mistral 5 Nano vision requires a Pixtral vision_config")
            expected = {
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "num_hidden_layers": 30,
                "num_attention_heads": 16,
                "patch_size": 14,
                "spatial_merge_size": 2,
            }
            actual = {key: getattr(vision_config, key, None) for key in expected}
            if actual != expected:
                raise ValueError(
                    f"Ascend Mistral 5 Nano supports only the preview Pixtral vision config {expected}, got {actual}"
                )
            if getattr(vision_config, "mm_projector_id", "patch_merge") != "patch_merge":
                raise ValueError("Ascend Mistral 5 Nano requires patch_merge projector")
            if getattr(vision_config, "adapter_bias", False):
                raise ValueError("Ascend Mistral 5 Nano requires adapter_bias=false")
            max_model_len = getattr(model_config, "max_model_len", None)
            if max_model_len is not None and max_model_len < _MIN_VISION_TOKENS:
                raise ValueError(
                    "Mistral 5 Nano vision requires a --max-model-len of at least "
                    f"{_MIN_VISION_TOKENS} tokens to fit one maximum-size image"
                )
        if model_config.quantization not in (None, "ascend"):
            raise ValueError(
                "Nano supports either no quantization (BF16 dequantized MXFP4) "
                "or --quantization ascend (ModelSlim W8A8_DYNAMIC checkpoint)"
            )
        if model_config.quantization_config:
            raise ValueError("Nano does not support online quantization_config")
        quant = model_config.model_arch_config.quantization_config
        if quant and quant.get("quant_method") not in (None, "mistral5", "ascend"):
            raise ValueError("Nano requires the original Mistral 5 MXFP4 checkpoint or an ascend W8A8 conversion")

        if config.index_topk != 2048:
            raise ValueError("Nano DSA requires index_topk=2048")
        if model_config.max_model_len > config.max_position_embeddings:
            raise ValueError("Nano requires --max-model-len <= max_position_embeddings")
        # The Ascend DSA path stores the indexer key in the MQA cache rows and
        # runs the BF16 indexer/sparse-attention kernels directly.  Keep the
        # upstream SFA/indexer cache machinery out of the hybrid cache plan.
        config.ascend_index_topk = config.index_topk
        del config.index_topk
        # Checkpoint trains with FP8 indexer/KV; Ascend's first path is BF16.
        config.dsa_fp8_indexer = False
        config.dsa_fp8_kv_cache = False
        config.index_kv_dtype = None

        # The model loader consumes the packed weights itself. Do this before
        # vLLM resolves the checkpoint's mixed mistral5 quantization.
        model_config.model_arch_config.quantization_config = None
        for cfg in (model_config.hf_config, config):
            if hasattr(cfg, "quantization_config"):
                del cfg.quantization_config

    @staticmethod
    def verify_and_update_config(vllm_config):
        cache = vllm_config.cache_config
        parallel = vllm_config.parallel_config
        spec = vllm_config.speculative_config
        if spec is not None:
            method = getattr(spec, "method", None)
            method = getattr(method, "value", method)
            draft_cfg = getattr(spec, "draft_model_config", None)
            archs = (
                getattr(draft_cfg, "architectures", None)
                or getattr(getattr(draft_cfg, "hf_config", None), "architectures", None)
                or []
            )
            if str(method).lower() != "mtp" or "Mistral5MTP" not in archs:
                raise ValueError("Nano only supports --speculative-config method=mtp with a Mistral5MTP draft")
        # The scheduler must checkpoint GDP at the same committed boundaries
        # as the DSA KV and indexer planes. The shared hybrid hook resolves
        # the final page size; speculative state remains in separate slots.
        if cache.enable_prefix_caching:
            mm = getattr(vllm_config.model_config, "multimodal_config", None)
            if cache.cache_dtype == "int8" or (mm is not None and not mm.language_model_only):
                raise ValueError("Nano prefix caching requires text-only mode with BF16 KV")
            if cache.mamba_block_size is None:
                cache.mamba_block_size = cache.block_size
        if (
            cache.cache_dtype not in ("auto", "bfloat16", "int8")
            or cache.mamba_cache_dtype not in ("auto", "bfloat16")
            or cache.mamba_ssm_cache_dtype not in ("auto", "float32")
        ):
            raise ValueError(
                "Nano requires BF16 or int8 (C8) KV and BF16 convolution history with FP32 recurrent state"
            )
        if parallel.tensor_parallel_size not in (1, 2, 4, 8):
            raise ValueError("Nano TP size must divide both 16 attention heads and 24 GDP heads")
        if (
            parallel.enable_expert_parallel
            or parallel.data_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
        ):
            raise ValueError("Nano supports tensor parallelism only")
        # vLLM resolves --enforce-eager after this hook. Keep decode graphs opt-in.
        if not vllm_config.model_config.enforce_eager:
            compilation = vllm_config.compilation_config
            if compilation.mode:
                raise ValueError("Nano requires compilation mode NONE")
            compilation.mode = CompilationMode.NONE
            if not compilation.cudagraph_mode:
                compilation.cudagraph_mode = CUDAGraphMode.NONE
            if compilation.cudagraph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY):
                raise ValueError("Nano supports eager execution or FULL_DECODE_ONLY ACLGraph")
        cache.mamba_ssm_cache_dtype = "float32"
        if cache.cache_dtype == "int8":
            # ``verify_and_update_model_config`` removes ``index_topk`` so the
            # upstream indexer-cache machinery stays out of layer construction
            # (the model __init__ still patches it to zero while building).
            # The Mistral 5 packed-hybrid block-size hook keys off this field:
            # without it the generic hybrid path doubles the C8 block from 128
            # to 256 tokens, and the BF16 MTP draft page then pads every KV
            # page to 256 KiB. Restore it so the packed hook keeps the native
            # 128-token block and C8 actually shrinks the KV footprint.
            text_config = vllm_config.model_config.hf_text_config
            text_config.index_topk = text_config.ascend_index_topk
        # vLLM runs the shared hybrid cache hook after this model-specific hook.


def register_mistral5_config():
    from vllm.model_executor.models.config import register_model_config

    for task in ("CausalLM", "ConditionalGeneration"):
        register_model_config(f"Mistral5For{task}", Mistral5NanoConfig)
    from .mtp import Mistral5MTPConfig

    register_model_config("Mistral5MTP", Mistral5MTPConfig)


def quant_prefix_for_description(prefix: str) -> str:
    """Map a vLLM module prefix to the checkpoint quant-description namespace."""
    return prefix.removeprefix("language_model.")


_W8A8_DYNAMIC = "W8A8_DYNAMIC"
_FLOAT = "FLOAT"
_QUANT_PARAM_SUFFIXES = ("weight", "weight_scale", "weight_offset")


def _quant_description(quant_config) -> dict | None:
    """Return a validated ModelSlim description, or None for BF16 loading."""
    description = getattr(quant_config, "quant_description", None)
    if not isinstance(description, dict):
        return None
    model_quant_type = description.get("model_quant_type")
    if model_quant_type is not None and model_quant_type != _W8A8_DYNAMIC:
        raise ValueError(
            "Ascend Mistral 5 only supports ModelSlim "
            f"{_W8A8_DYNAMIC} checkpoints, got model_quant_type={model_quant_type!r}"
        )
    return description


def validate_mistral5_quant_config(quant_config) -> None:
    """Reject unsupported ModelSlim recipes before model layers are built."""
    description = _quant_description(quant_config)
    if not description:
        return
    for key in description:
        stem, _, leaf = key.rpartition(".")
        if leaf == "weight" or (leaf in _QUANT_PARAM_SUFFIXES and f"{stem}.weight" not in description):
            _quant_entry_state(description, stem)


def _quant_entry_state(description: dict, stem: str) -> str:
    weight, scale, offset = (description.get(f"{stem}.{suffix}") for suffix in _QUANT_PARAM_SUFFIXES)
    if weight is None and scale is None and offset is None:
        return "missing"
    if weight == _FLOAT:
        if (scale is None and offset is None) or (scale == _FLOAT and offset == _FLOAT):
            return "float"
        raise ValueError(
            f"Malformed quantization description for {stem}: a FLOAT weight cannot carry quantized scale/offset entries"
        )
    if weight == _W8A8_DYNAMIC:
        if scale != _W8A8_DYNAMIC or offset != _W8A8_DYNAMIC:
            raise ValueError(
                f"Incomplete {_W8A8_DYNAMIC} description for {stem}: "
                "weight, weight_scale and weight_offset must all be W8A8_DYNAMIC"
            )
        return "w8a8"
    if weight is None:
        raise ValueError(f"Incomplete quantization description for {stem}: missing weight entry")
    raise ValueError(
        f"Unsupported quantization type {weight!r} for {stem}; "
        f"Mistral 5 Nano supports {_FLOAT} fallback or {_W8A8_DYNAMIC}"
    )


def resolve_w8a8_group(quant_config, prefix: str, shard_names: Iterable[str]) -> bool:
    """Validate one linear group and return whether it uses W8A8_DYNAMIC.

    A group is all-or-nothing: every shard must be W8A8_DYNAMIC with matching
    scale/offset entries, or every shard must be unquantized (FLOAT/absent).
    """
    description = _quant_description(quant_config)
    if description is None:
        return False
    base = quant_prefix_for_description(prefix)
    state = None
    for shard in shard_names:
        stem = f"{base}.{shard}"
        current = _quant_entry_state(description, stem)
        if state is not None and current != state:
            raise ValueError(f"Mixed quantization states for {base}: expected {state}, got {current} for {stem}")
        state = current
    return state == "w8a8"


def resolve_w8a8_experts(quant_config, prefix: str | None, num_experts: int) -> bool:
    """Validate all ``num_experts * (w1, w2)`` entries of a routed expert group."""
    if not prefix:
        return False
    shards = (f"{index}.{projection}" for index in range(num_experts) for projection in ("w1", "w2"))
    return resolve_w8a8_group(quant_config, prefix, shards)
