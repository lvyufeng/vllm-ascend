# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Mistral5 Nano W8A8_DYNAMIC support."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from vllm_ascend.models.mistral5 import model as nano_model
from vllm_ascend.models.mistral5 import moe as nano_moe
from vllm_ascend.models.mistral5 import sparse_mqa as nano_sparse
from vllm_ascend.models.mistral5.config import Mistral5NanoConfig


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
    class Config:
        quant_description = {
            "model.layers.7.self_attn.wq.weight": "W8A8_DYNAMIC",
            "model.layers.7.self_attn.wk.weight": "W8A8_DYNAMIC",
            "model.layers.7.self_attn.wv.weight": "W8A8_DYNAMIC",
            "model.layers.7.self_attn.o_proj.weight": "W8A8_DYNAMIC",
            "model.layers.3.self_attn.wq.weight": "FLOAT",
            "model.layers.3.self_attn.wk.weight": "FLOAT",
            "model.layers.3.self_attn.wv.weight": "FLOAT",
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


def _make_experts(description, *, num_experts=1, hidden_size=4, intermediate_size=8):
    custom_routing = lambda x, logits, top_k, renorm: (  # noqa: E731
        torch.ones((x.size(0), 1)),
        torch.zeros((x.size(0), 1), dtype=torch.long),
    )
    config = SimpleNamespace(quant_description=description)
    with patch.object(nano_moe, "get_tensor_model_parallel_world_size", return_value=1):
        return nano_moe.NanoExperts(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=1,
            renormalize=True,
            custom_routing_function=custom_routing,
            activation_clamped_relu2_limit=16.0,
            quant_config=config,
            prefix="model.layers.7.mlp.experts",
        )


def test_w8a8_experts_parameters():
    prefix = "model.layers.7.mlp.experts"
    description = {
        f"{prefix}.0.w1.weight": "W8A8_DYNAMIC",
        f"{prefix}.0.w2.weight": "W8A8_DYNAMIC",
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

    with patch.object(nano_moe, "get_tensor_model_parallel_world_size", return_value=1):
        wrapped = nano_moe.NanoExperts(
            num_experts=1,
            hidden_size=4,
            intermediate_size=8,
            top_k=1,
            renormalize=True,
            custom_routing_function=lambda x, logits, top_k, renorm: (
                torch.ones((x.size(0), 1)),
                torch.zeros((x.size(0), 1), dtype=torch.long),
            ),
            activation_clamped_relu2_limit=16.0,
            quant_config=SimpleNamespace(quant_description=description),
            prefix="language_model.model.layers.7.mlp.experts",
        )
    assert wrapped.w8a8 is True


def test_w8a8_experts_forward_uses_quantized_grouped_matmul():
    prefix = "model.layers.7.mlp.experts"
    experts = _make_experts(
        {f"{prefix}.0.w1.weight": "W8A8_DYNAMIC", f"{prefix}.0.w2.weight": "W8A8_DYNAMIC"}
    )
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
    pytest.importorskip("vllm_ascend.models.mistral5.model")
    prefix = "model.layers.7.mlp.experts"
    with patch.object(nano_moe, "get_tensor_model_parallel_world_size", return_value=2):
        experts = nano_moe.NanoExperts(
            num_experts=1,
            hidden_size=4,
            intermediate_size=8,
            top_k=1,
            renormalize=True,
            custom_routing_function=lambda x, logits, top_k, renorm: (
                torch.ones((x.size(0), 1)),
                torch.zeros((x.size(0), 1), dtype=torch.long),
            ),
            activation_clamped_relu2_limit=16.0,
            quant_config=SimpleNamespace(
                quant_description={
                    f"{prefix}.0.w1.weight": "W8A8_DYNAMIC",
                    f"{prefix}.0.w2.weight": "W8A8_DYNAMIC",
                }
            ),
            prefix=prefix,
        )
    assert experts.w1.shape == (1, 4, 4)
    assert experts.w2.shape == (1, 4, 4)
    assert experts.w1_scale.shape == (1, 4)
    assert experts.w2_scale.shape == (1, 4)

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
    loader.num_routed_experts = 1
    loader._packed_weights_mapper = lambda: None

    w1 = torch.arange(32, dtype=torch.int8).view(8, 4)
    w2 = torch.arange(32, 64, dtype=torch.int8).view(4, 8)
    w1_scale = torch.arange(8, dtype=torch.bfloat16).view(8, 1) + 1
    w2_scale = torch.arange(4, dtype=torch.bfloat16).view(4, 1) + 1

    def checkpoint():
        yield "layers.1.experts.0.w1.weight", w1
        yield "layers.1.experts.0.w1.weight_scale", w1_scale
        yield "layers.1.experts.0.w1.weight_offset", torch.zeros(8, 1, dtype=torch.bfloat16)
        yield "layers.1.experts.0.w2.weight", w2
        yield "layers.1.experts.0.w2.weight_scale", w2_scale
        yield "layers.1.experts.0.w2.weight_offset", torch.zeros(4, 1, dtype=torch.bfloat16)

    with (
        patch.object(nano_model, "get_tensor_model_parallel_rank", return_value=1),
        patch.object(nano_model, "get_tensor_model_parallel_world_size", return_value=2),
    ):
        loaded = nano_model.AscendMistral5NanoForCausalLM.load_weights(loader, checkpoint())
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
