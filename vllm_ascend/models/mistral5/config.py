# SPDX-License-Identifier: Apache-2.0
import torch
from vllm.config import CompilationMode, CUDAGraphMode
from vllm.model_executor.models.config import VerifyAndUpdateConfig


class Mistral5NanoConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config):
        config = model_config.hf_text_config
        if (config.hidden_size, config.moe_latent_size, config.linear_num_householder) != (3072, 768, 3):
            raise ValueError("Ascend Mistral 5 currently supports the Nano preview checkpoint only")
        if model_config.dtype != torch.bfloat16:
            raise ValueError("Mistral 5 Nano requires --dtype bfloat16")
        mm = model_config.multimodal_config
        if mm is not None and not mm.language_model_only:
            raise ValueError("Mistral 5 Nano requires --language-model-only")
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
            archs = getattr(draft_cfg, "architectures", None) or getattr(
                getattr(draft_cfg, "hf_config", None), "architectures", None
            ) or []
            if str(method).lower() != "mtp" or "Mistral5MTP" not in archs:
                raise ValueError("Nano only supports --speculative-config method=mtp with a Mistral5MTP draft")
        if cache.enable_prefix_caching:
            raise ValueError("Nano requires --no-enable-prefix-caching")
        if (
            cache.cache_dtype not in ("auto", "bfloat16")
            or cache.mamba_cache_dtype not in ("auto", "bfloat16")
            or cache.mamba_ssm_cache_dtype not in ("auto", "float32")
        ):
            raise ValueError("Nano requires BF16 KV and convolution history with FP32 recurrent state")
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
        # vLLM runs the shared hybrid cache hook after this model-specific hook.


def register_mistral5_config():
    from vllm.model_executor.models.config import register_model_config

    for task in ("CausalLM", "ConditionalGeneration"):
        register_model_config(f"Mistral5For{task}", Mistral5NanoConfig)
    from .mtp import Mistral5MTPConfig

    register_model_config("Mistral5MTP", Mistral5MTPConfig)


def quant_prefix_for_description(prefix: str) -> str:
    """Map a vLLM module prefix to the checkpoint quant-description namespace."""
    if prefix.startswith("language_model."):
        return prefix.removeprefix("language_model.")
    return prefix
