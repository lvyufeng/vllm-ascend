# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Mistral5 Nano W8A8_DYNAMIC support."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from vllm.model_executor.models.utils import WeightsMapper

from vllm_ascend.models.mistral5 import model as nano_model
from vllm_ascend.models.mistral5 import moe as nano_moe
from vllm_ascend.models.mistral5 import sparse_mqa as nano_sparse
from vllm_ascend.models.mistral5.config import (
    Mistral5NanoConfig,
    resolve_w8a8_experts,
    validate_mistral5_quant_config,
)


def _text_config():
    quant = {"quant_method": "mistral5", "mxfp8_linears": True}
    text = SimpleNamespace(
        hidden_size=3072,
        moe_latent_size=768,
        linear_num_householder=3,
        index_topk=2048,
        max_position_embeddings=131072,
        quantization_config=quant,
    )
    return text


def _model_config(text, *, quantization=None, quantization_config=None):
    quant = text.quantization_config
    return SimpleNamespace(
        hf_text_config=text,
        hf_config=SimpleNamespace(quantization_config=quant),
        model_arch_config=SimpleNamespace(quantization_config=quant),
        enforce_eager=True,
        dtype=torch.bfloat16,
        multimodal_config=SimpleNamespace(language_model_only=True),
        quantization=quantization,
        quantization_config=quantization_config,
        max_model_len=131072,
    )


def _w8a8_group(prefix, *shards):
    return {
        f"{prefix}.{shard}.{suffix}": "W8A8_DYNAMIC"
        for shard in shards
        for suffix in ("weight", "weight_scale", "weight_offset")
    }


def test_config_allows_ascend_quantization():
    text = _text_config()
    model = _model_config(text, quantization="ascend")
    Mistral5NanoConfig.verify_and_update_model_config(model)
    assert model.model_arch_config.quantization_config is None
    assert not hasattr(model.hf_config, "quantization_config")
    assert not hasattr(text, "quantization_config")


def test_config_rejects_other_quantization_methods():
    for kwargs, pattern in (
        ({"quantization": "gptq"}, "ascend"),
        ({"quantization_config": {"method": "fox"}}, "online"),
    ):
        text = _text_config()
        model = _model_config(text, **kwargs)
        with pytest.raises(ValueError, match=pattern):
            Mistral5NanoConfig.verify_and_update_model_config(model)


def test_attention_quant_config_requires_quantized_shards():
    prefix7 = "model.layers.7.self_attn"
    prefix3 = "model.layers.3.self_attn"

    class Config:
        quant_description = {
            **_w8a8_group(prefix7, "wq", "wk", "wv", "o_proj"),
            f"{prefix3}.wq.weight": "FLOAT",
            f"{prefix3}.wk.weight": "FLOAT",
            f"{prefix3}.wv.weight": "FLOAT",
        }

    config = Config()
    prefix = "model.layers.7.self_attn"
    assert nano_sparse._layer_quant_config(config, prefix, ("wq", "wk", "wv")) is config
    assert nano_sparse._layer_quant_config(config, prefix, ("o_proj",)) is config
    other = "model.layers.3.self_attn"
    assert nano_sparse._layer_quant_config(config, other, ("wq", "wk", "wv")) is None
    missing = "model.layers.4.self_attn"
    assert nano_sparse._layer_quant_config(config, missing, ("wq", "wk", "wv")) is None
    wrapped = "language_model.model.layers.7.self_attn"
    assert nano_sparse._layer_quant_config(config, wrapped, ("wq", "wk", "wv")) is config


def test_attention_groups_fallback_independently_per_block():
    block3 = "model.layers.3.self_attn"
    description = {
        **{f"{block3}.{shard}.weight": "FLOAT" for shard in ("wq", "wk", "wv")},
        **_w8a8_group(block3, "o_proj"),
        **_w8a8_group("model.layers.7.self_attn", "wq", "wk", "wv"),
        "model.layers.7.self_attn.o_proj.weight": "FLOAT",
    }
    config = SimpleNamespace(quant_description=description)
    assert nano_sparse._layer_quant_config(config, block3, ("wq", "wk", "wv")) is None
    assert nano_sparse._layer_quant_config(config, block3, ("o_proj",)) is config
    assert nano_sparse._layer_quant_config(config, "model.layers.7.self_attn", ("wq", "wk", "wv")) is config
    assert nano_sparse._layer_quant_config(config, "model.layers.7.self_attn", ("o_proj",)) is None


@pytest.mark.parametrize(
    ("description", "pattern"),
    [
        (
            {
                "model.layers.7.self_attn.wq.weight": "W8A8_DYNAMIC",
                "model.layers.7.self_attn.wq.weight_scale": "W8A8_DYNAMIC",
                "model.layers.7.self_attn.wq.weight_offset": "W8A8_DYNAMIC",
                "model.layers.7.self_attn.wk.weight": "FLOAT",
                "model.layers.7.self_attn.wv.weight": "FLOAT",
            },
            "Mixed quantization states",
        ),
        (
            {
                "model.layers.7.self_attn.wq.weight": "W8A8_DYNAMIC",
                "model.layers.7.self_attn.wq.weight_scale": "W8A8_DYNAMIC",
                "model.layers.7.self_attn.wq.weight_offset": "W8A8_DYNAMIC",
            },
            "Mixed quantization states",
        ),
        (
            {
                "model.layers.7.self_attn.wq.weight": "W8A8",
                "model.layers.7.self_attn.wq.weight_scale": "W8A8",
                "model.layers.7.self_attn.wq.weight_offset": "W8A8",
            },
            "Unsupported quantization type",
        ),
        (
            {
                "model.layers.7.self_attn.wq.weight": "W8A8_DYNAMIC",
                "model.layers.7.self_attn.wq.weight_scale": "W8A8_DYNAMIC",
            },
            "Incomplete W8A8_DYNAMIC",
        ),
    ],
)
def test_attention_rejects_mixed_or_partial_quant_groups(description, pattern):
    config = SimpleNamespace(quant_description=description)
    with pytest.raises(ValueError, match=pattern):
        nano_sparse._layer_quant_config(config, "model.layers.7.self_attn", ("wq", "wk", "wv"))


def _make_experts(description, *, prefix="model.layers.7.mlp.experts", tp=1):
    custom_routing = lambda x, logits, top_k, renorm: (  # noqa: E731
        torch.ones((x.size(0), 1)),
        torch.zeros((x.size(0), 1), dtype=torch.long),
    )
    config = SimpleNamespace(quant_description=description)
    with patch.object(nano_moe, "get_tensor_model_parallel_world_size", return_value=tp):
        return nano_moe.NanoExperts(
            num_experts=1,
            hidden_size=4,
            intermediate_size=8,
            top_k=1,
            renormalize=True,
            custom_routing_function=custom_routing,
            activation_clamped_relu2_limit=16.0,
            quant_config=config,
            prefix=prefix,
        )


def test_w8a8_experts_parameters():
    prefix = "model.layers.7.mlp.experts"
    description = {
        **_w8a8_group(f"{prefix}.0", "w1", "w2"),
    }
    experts = _make_experts(description)
    assert experts.w8a8 is True
    assert experts.w1.dtype == torch.int8
    assert experts.w2.dtype == torch.int8
    assert experts.w1.shape == (1, 4, 8)
    assert experts.w2.shape == (1, 8, 4)
    assert experts.w1_scale.dtype == torch.bfloat16
    assert experts.w1_scale.shape == (1, 8)
    assert experts.w1_offset.shape == (1, 8)
    assert experts.w2_scale.shape == (1, 4)
    assert experts.w2_offset.shape == (1, 4)
    assert set(dict(experts.named_parameters())) == {
        "w1",
        "w2",
        "w1_scale",
        "w1_offset",
        "w2_scale",
        "w2_offset",
    }

    float_description = {
        f"{prefix}.0.w1.weight": "FLOAT",
        f"{prefix}.0.w2.weight": "FLOAT",
    }
    bf16 = _make_experts(float_description)
    assert bf16.w8a8 is False
    assert bf16.w1.dtype == torch.bfloat16
    assert not hasattr(bf16, "w1_scale")

    wrapped = _make_experts(description, prefix=f"language_model.{prefix}")
    assert wrapped.w8a8 is True


def test_experts_validate_whole_block_group_and_fallback():
    prefix = "model.layers.7.mlp.experts"
    w8a8 = SimpleNamespace(quant_description=_w8a8_group(prefix, "0.w1", "0.w2"))
    fallback = SimpleNamespace(
        quant_description={
            f"{prefix}.0.w1.weight": "FLOAT",
            f"{prefix}.0.w2.weight": "FLOAT",
        }
    )
    assert resolve_w8a8_experts(w8a8, prefix, 1) is True
    assert resolve_w8a8_experts(w8a8, f"language_model.{prefix}", 1) is True
    assert resolve_w8a8_experts(fallback, prefix, 1) is False
    assert resolve_w8a8_experts(None, prefix, 1) is False

    partial = SimpleNamespace(
        quant_description={
            f"{prefix}.0.w1.weight": "W8A8_DYNAMIC",
            f"{prefix}.0.w1.weight_scale": "W8A8_DYNAMIC",
            f"{prefix}.0.w1.weight_offset": "W8A8_DYNAMIC",
        }
    )
    with pytest.raises(ValueError, match="Mixed quantization states"):
        resolve_w8a8_experts(partial, prefix, 1)

    missing_expert = SimpleNamespace(
        quant_description={
            **_w8a8_group(f"{prefix}.0", "w1", "w2"),
            **{f"{prefix}.1.w1.weight": "FLOAT", f"{prefix}.1.w2.weight": "FLOAT"},
        }
    )
    with pytest.raises(ValueError, match="Mixed quantization states"):
        resolve_w8a8_experts(missing_expert, prefix, 2)

    unsupported = SimpleNamespace(quant_description={"model_quant_type": "W8A8", **fallback.quant_description})
    with pytest.raises(ValueError, match="W8A8_DYNAMIC"):
        resolve_w8a8_experts(unsupported, prefix, 1)
    with pytest.raises(ValueError, match="W8A8_DYNAMIC"):
        validate_mistral5_quant_config(unsupported)


def test_pixtral_prefix_mapping_is_mistral5_scoped():
    from vllm_ascend.quantization.configs import modelslim_config

    assert "pixtral" not in modelslim_config.QUANT_MODEL_PREFIX_MAPPINGS
    mistral5 = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="pixtral", architectures=["Mistral5ForConditionalGeneration"])
    )
    pixtral = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="pixtral", architectures=["PixtralForConditionalGeneration"])
    )
    text_only = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="pixtral", text_config=SimpleNamespace(model_type="mistral5"))
    )
    assert modelslim_config._resolve_quant_model_type(mistral5) == "mistral5"
    assert modelslim_config._resolve_quant_model_type(pixtral) == "pixtral"
    assert modelslim_config._resolve_quant_model_type(text_only) == "mistral5"

    config = modelslim_config.AscendModelSlimConfig({"model_quant_type": "W8A8_DYNAMIC"})
    runtime_prefix = "language_model.model.layers.7.self_attn.qkv_proj"
    assert config.quant_prefix_mapper("mistral5", runtime_prefix) == "model.layers.7.self_attn.qkv_proj"
    assert config.quant_prefix_mapper("pixtral", runtime_prefix) == runtime_prefix


def test_w8a8_experts_forward_uses_quantized_grouped_matmul():
    prefix = "model.layers.7.mlp.experts"
    experts = _make_experts(_w8a8_group(f"{prefix}.0", "w1", "w2"))
    experts.w1_scale.data.fill_(0.5)
    experts.w2_scale.data.fill_(0.25)
    x = torch.randn(2, 4, dtype=torch.bfloat16)
    router_logits = torch.randn(2, 1)
    grouped = torch.randn(2, 4, dtype=torch.bfloat16)
    order = torch.tensor([[0], [1]])
    ends = torch.tensor([2], dtype=torch.long)
    captured = []

    def dynamic_quant(tensor, dst_type=None):
        assert dst_type == torch.int8
        return tensor.to(torch.int8), torch.ones((tensor.size(0), 1))

    def grouped_matmul(**kwargs):
        captured.append(kwargs)
        x_int8 = kwargs["x"][0]
        return [torch.zeros((x_int8.size(0), 4), dtype=kwargs["output_dtype"])]

    with (
        patch.object(nano_moe, "route_tokens", return_value=(grouped, order, ends)),
        patch.object(nano_moe, "routed_clamped_relu2", side_effect=lambda value, limit: value),
        patch.object(nano_moe, "combine_tokens", side_effect=lambda out, order, scores: out),
        patch.object(nano_moe, "tensor_model_parallel_all_reduce", side_effect=lambda out: out),
        patch.object(nano_moe.torch_npu, "npu_dynamic_quant", side_effect=dynamic_quant),
        patch.object(nano_moe.torch_npu, "npu_grouped_matmul", side_effect=grouped_matmul),
    ):
        output = experts(x, router_logits)
    assert output.shape == (2, 4)
    assert len(captured) == 2
    first, second = captured
    assert first["weight"][0] is experts.w1
    assert first["scale"][0] is experts.w1_scale
    assert first["per_token_scale"][0].shape == (2, 1)
    assert first["output_dtype"] == torch.bfloat16
    assert second["weight"][0] is experts.w2
    assert second["scale"][0] is experts.w2_scale


def test_w8a8_expert_loader_splits_and_transposes():
    prefix = "model.layers.7.mlp.experts"
    experts = _make_experts(_w8a8_group(f"{prefix}.0", "w1", "w2"), tp=2)
    assert experts.w1.shape == (1, 4, 4)
    assert experts.w2.shape == (1, 4, 4)
    assert experts.w1_scale.shape == (1, 4)
    assert experts.w2_scale.shape == (1, 4)

    loader = _make_expert_loader(experts)

    w1 = torch.arange(32, dtype=torch.int8).view(8, 4)
    w2 = torch.arange(32, 64, dtype=torch.int8).view(4, 8)
    w1_scale = torch.arange(8, dtype=torch.bfloat16).view(8, 1) + 1
    w2_scale = torch.arange(4, dtype=torch.bfloat16).view(4, 1) + 1

    weights = _expert_checkpoint(w1=w1, w2=w2, w1_scale=w1_scale, w2_scale=w2_scale)
    with (
        patch.object(nano_model, "get_tensor_model_parallel_rank", return_value=1),
        patch.object(nano_model, "get_tensor_model_parallel_world_size", return_value=2),
    ):
        loaded = nano_model.AscendMistral5NanoForCausalLM.load_weights(loader, weights)
    assert "model.layers.0.mlp.experts.w1" in loaded
    assert "model.layers.0.mlp.experts.w2" in loaded
    assert "model.layers.0.mlp.experts.w1_scale" in loaded
    assert "model.layers.0.mlp.experts.w2_scale" in loaded
    assert torch.equal(experts.w1[0], w1[4:8].t())
    assert torch.equal(experts.w2[0], w2[:, 4:8].t())
    assert torch.equal(experts.w1_scale[0], w1_scale[4:8].flatten())
    assert torch.equal(experts.w2_scale[0], w2_scale.flatten())
    assert torch.equal(experts.w1_offset[0], torch.zeros(4, dtype=torch.bfloat16))
    assert torch.equal(experts.w2_offset[0], torch.zeros(4, dtype=torch.bfloat16))


def _make_expert_loader(experts, *, num_experts=1):
    class Layer(nn.Module):
        def __init__(self, experts_module):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.experts = experts_module

    loader = nn.Module()
    loader.model = nn.Module()
    loader.model.layers = nn.ModuleList([Layer(experts)])
    loader.config = SimpleNamespace(hybrid_layer_pattern="ME")
    loader.num_moe_layers = 1
    loader.num_routed_experts = num_experts
    loader._packed_weights_mapper = lambda: None
    return loader


def _expert_checkpoint(*, w1, w2, w1_scale, w2_scale, w1_offset=None, w2_offset=None):
    yield "layers.1.experts.0.w1.weight", w1
    yield "layers.1.experts.0.w1.weight_scale", w1_scale
    yield (
        "layers.1.experts.0.w1.weight_offset",
        (torch.zeros(len(w1_scale), 1, dtype=torch.bfloat16) if w1_offset is None else w1_offset),
    )
    yield "layers.1.experts.0.w2.weight", w2
    yield "layers.1.experts.0.w2.weight_scale", w2_scale
    yield (
        "layers.1.experts.0.w2.weight_offset",
        (torch.zeros(len(w2_scale), 1, dtype=torch.bfloat16) if w2_offset is None else w2_offset),
    )


def test_w8a8_expert_loader_rejects_nonzero_offset_and_bad_scale_shape():
    prefix = "model.layers.7.mlp.experts"
    description = _w8a8_group(f"{prefix}.0", "w1", "w2")
    w1 = torch.zeros(8, 4, dtype=torch.int8)
    w2 = torch.zeros(4, 8, dtype=torch.int8)
    w1_scale = torch.ones(8, 1, dtype=torch.bfloat16)
    w2_scale = torch.ones(4, 1, dtype=torch.bfloat16)

    for kwargs, pattern in (
        (
            {"w1_offset": torch.ones(8, 1, dtype=torch.bfloat16)},
            "Non-zero W8A8 weight offset",
        ),
        (
            {"w1_scale": torch.ones(8, 2, dtype=torch.bfloat16)},
            "shape",
        ),
        ({"w2_scale": torch.zeros(4, 1)}, "finite positive"),
        ({"w2_scale": torch.full((4, 1), float("nan"))}, "finite positive"),
    ):
        loader = _make_expert_loader(_make_experts(description))
        args = {
            "w1": w1,
            "w2": w2,
            "w1_scale": w1_scale,
            "w2_scale": w2_scale,
            **kwargs,
        }
        with (
            patch.object(nano_model, "get_tensor_model_parallel_rank", return_value=0),
            patch.object(nano_model, "get_tensor_model_parallel_world_size", return_value=1),
            pytest.raises(ValueError, match=pattern),
        ):
            nano_model.AscendMistral5NanoForCausalLM.load_weights(loader, _expert_checkpoint(**args))


def test_int8_rejected_when_target_is_bf16():
    prefix = "model.layers.7.mlp.experts"
    fallback = _make_experts({f"{prefix}.0.w1.weight": "FLOAT", f"{prefix}.0.w2.weight": "FLOAT"})
    loader = _make_expert_loader(fallback)
    with (
        patch.object(nano_model, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(nano_model, "get_tensor_model_parallel_world_size", return_value=1),
        pytest.raises(ValueError, match="int8 expert tensor"),
    ):
        nano_model.AscendMistral5NanoForCausalLM.load_weights(
            loader,
            [("layers.1.experts.0.w1.weight", torch.zeros(8, 4, dtype=torch.int8))],
        )

    text_loader = nn.Module()
    text_loader.model = nn.Module()
    text_loader.model.layers = nn.ModuleList([nn.Module()])
    layer = text_loader.model.layers[0]
    layer.mlp = nn.Module()
    layer.mlp.w1 = nn.Module()
    layer.mlp.w1.weight = nn.Parameter(torch.zeros(8, 4, dtype=torch.bfloat16), requires_grad=False)
    text_loader.config = SimpleNamespace(hybrid_layer_pattern="ME")
    text_loader.num_moe_layers = 0
    text_loader.num_routed_experts = 1
    text_loader._packed_weights_mapper = lambda: None
    with (
        patch.object(nano_model, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(nano_model, "get_tensor_model_parallel_world_size", return_value=1),
        pytest.raises(ValueError, match="int8 text weight"),
    ):
        nano_model.AscendMistral5NanoForCausalLM.load_weights(
            text_loader,
            [("layers.0.ffn.ffn.w1.weight", torch.zeros(8, 4, dtype=torch.int8))],
        )


def test_missing_qkv_shard_is_not_hidden_by_a_loaded_sibling():
    loader = nn.Module()
    loader.model = nn.Module()
    loader.model.layers = nn.ModuleList([nn.Module()])
    layer = loader.model.layers[0]
    layer.self_attn = nn.Module()
    layer.self_attn.qkv_proj = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    loader.config = SimpleNamespace(hybrid_layer_pattern="*")
    loader.num_moe_layers = loader.num_routed_experts = 0
    prefix = "model.layers.0.self_attn."
    loader._packed_weights_mapper = lambda: WeightsMapper(
        orig_to_new_stacked={f"{prefix}w{part}.": (prefix + "qkv_proj.", part) for part in "qkv"}
    )
    with (
        patch.object(nano_model, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(nano_model, "get_tensor_model_parallel_world_size", return_value=1),
        pytest.raises(ValueError, match=r"wk\.weight"),
    ):
        nano_model.AscendMistral5NanoForCausalLM.load_weights(
            loader, [("layers.0.attention.wq.weight", torch.zeros(4, 4, dtype=torch.bfloat16))]
        )
