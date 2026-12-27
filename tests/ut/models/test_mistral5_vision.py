# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the Mistral 5 Nano Pixtral vision path.

These tests avoid NPU kernels by replacing the fused/CustomOp layers with
small CPU implementations while exercising the real Ascend vision tower,
projector, multimodal wrapper, processor layout and weight routing code.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from vllm.model_executor.models.utils import StageMissingLayer
from vllm.model_executor.models.vision import is_vit_use_data_parallel
from vllm.transformers_utils.processors.pixtral import (
    MistralCommonImageProcessor,
    MistralCommonPixtralProcessor,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_ascend.models.mistral5 import vision
from vllm_ascend.models.mistral5.config import Mistral5NanoConfig
from vllm_ascend.models.mistral5.serving import NanoTextRoutes, NanoVisionRoutes
from vllm_ascend.models.mistral5.vl_model import (
    AscendMistral5NanoForConditionalGeneration,
    AscendPixtralMultiModalProcessor,
)


class _CpuRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x * self.weight.float()).to(dtype)


class _CpuSiluAndMul(nn.Module):
    def forward(self, x):
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up


def _assign_qkv(param, loaded, shard_id):
    if shard_id is None:
        return
    hidden = param.shape[0] // 3
    index = {"q": 0, "k": 1, "v": 2}[shard_id]
    param.data[index * hidden : (index + 1) * hidden].copy_(loaded)


def _assign_merged(param, loaded, shard_id):
    if shard_id is None:
        return
    size = param.shape[0] // 2
    param.data[shard_id * size : (shard_id + 1) * size].copy_(loaded)


class _CpuQKVParallelLinear(nn.Module):
    def __init__(self, hidden_size, head_size, total_num_heads, bias=False, **_kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(3 * hidden_size, hidden_size))
        self.weight.weight_loader = _assign_qkv

    def forward(self, x):
        return F.linear(x, self.weight), None


class _CpuMergedColumnParallelLinear(nn.Module):
    def __init__(self, input_size, output_sizes, bias=False, **_kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(sum(output_sizes), input_size))
        self.weight.weight_loader = _assign_merged

    def forward(self, x):
        return F.linear(x, self.weight), None


class _CpuRowParallelLinear(nn.Module):
    def __init__(self, input_size, output_size, bias=False, **_kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        if bias:
            self.bias = nn.Parameter(torch.zeros(output_size))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias), None


class _CpuReplicatedLinear(nn.Module):
    def __init__(self, input_size, output_size, bias=True, return_bias=True, **_kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        if bias:
            self.bias = nn.Parameter(torch.zeros(output_size))
        else:
            self.register_parameter("bias", None)
        self.return_bias = return_bias
        self.skip_bias_add = False

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        if self.return_bias:
            return out, None
        return out


class _CpuConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, bias=False, **_kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)


class _CpuMMEncoderAttention:
    attn_backend = AttentionBackendEnum.TORCH_SDPA

    def __init__(self, num_heads, head_size, scale=None, num_kv_heads=None, prefix="", **_kwargs):
        del prefix
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads or num_heads
        self._fp8_dynamic_scale = False

    @classmethod
    def maybe_compute_seq_lens(cls, attn_backend, cu_seqlens, device):
        del attn_backend, cu_seqlens, device
        return None

    @classmethod
    def compute_max_seqlen(cls, attn_backend, cu_seqlens):
        del attn_backend
        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        return int(lengths.max().item()) if len(lengths) else 0

    @classmethod
    def maybe_recompute_cu_seqlens(cls, attn_backend, cu_seqlens, hidden_size, tp_size, device, **_kwargs):
        del attn_backend, hidden_size, tp_size, device
        return torch.as_tensor(cu_seqlens, dtype=torch.int32).clone()

    def __call__(self, query, key, value, cu_seqlens=None, **_kwargs):
        batch, seq_len, _heads, _head_dim = query.shape
        out = torch.empty_like(query)
        if cu_seqlens is None:
            for b in range(batch):
                q = query[b].transpose(0, 1).unsqueeze(0).float()
                k = key[b].transpose(0, 1).unsqueeze(0).float()
                v = value[b].transpose(0, 1).unsqueeze(0).float()
                o = torch.nn.functional.scaled_dot_product_attention(q, k, v)
                out[b] = o.squeeze(0).transpose(0, 1).to(query.dtype)
            return out
        # Packed varlen attention in these tests uses a single batch row.
        for index in range(len(cu_seqlens) - 1):
            start, end = int(cu_seqlens[index].item()), int(cu_seqlens[index + 1].item())
            if end == start:
                continue
            q = query[0, start:end].transpose(0, 1).unsqueeze(0).float()
            k = key[0, start:end].transpose(0, 1).unsqueeze(0).float()
            v = value[0, start:end].transpose(0, 1).unsqueeze(0).float()
            o = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            out[0, start:end] = o.squeeze(0).transpose(0, 1).to(query.dtype)
        return out


def _cpu_h2d(tensor, device=None, dtype=None):
    out = torch.as_tensor(tensor)
    if dtype is not None:
        out = out.to(dtype)
    return out.to(device or "cpu")


def _patch_vision_layers(monkeypatch):
    monkeypatch.setattr(vision, "QKVParallelLinear", _CpuQKVParallelLinear)
    monkeypatch.setattr(vision, "MergedColumnParallelLinear", _CpuMergedColumnParallelLinear)
    monkeypatch.setattr(vision, "RowParallelLinear", _CpuRowParallelLinear)
    monkeypatch.setattr(vision, "ReplicatedLinear", _CpuReplicatedLinear)
    monkeypatch.setattr(vision, "RMSNorm", _CpuRMSNorm)
    monkeypatch.setattr(vision, "SiluAndMul", _CpuSiluAndMul)
    monkeypatch.setattr(vision, "Conv2dLayer", _CpuConv2d)
    monkeypatch.setattr(vision, "MMEncoderAttention", _CpuMMEncoderAttention)
    monkeypatch.setattr(vision, "is_vit_use_data_parallel", lambda: False)
    monkeypatch.setattr(vision, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(vision, "get_fp8_padded_hidden_size", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(vision, "async_tensor_h2d", _cpu_h2d)


def _tiny_vision_args(adapter_bias=False):
    return vision.VisionEncoderArgs(
        hidden_size=8,
        num_channels=3,
        image_size=16,
        patch_size=2,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        rope_theta=10000.0,
        image_token_id=10,
        adapter_bias=adapter_bias,
        spatial_merge_size=2,
        add_pre_mm_projector_layer_norm=True,
        mm_projector_id="patch_merge",
    )


def _seed_tower(tower):
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for parameter in tower.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.2)


def _reference_tower(images, tower):
    args = tower.args
    head_dim = args.hidden_size // args.num_attention_heads
    max_side = args.image_size // args.patch_size
    freqs = 1.0 / (args.rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs_h = torch.outer(torch.arange(max_side), freqs[::2]).float()
    freqs_w = torch.outer(torch.arange(max_side), freqs[1::2]).float()
    freqs_2d = torch.cat(
        (
            freqs_h[:, None, :].expand(max_side, max_side, -1),
            freqs_w[None, :, :].expand(max_side, max_side, -1),
        ),
        dim=-1,
    )
    cis = torch.polar(torch.ones_like(freqs_2d), freqs_2d)

    outputs = []
    patch_size = args.patch_size
    for image in images:
        channels, height, width = image.shape
        grid_h, grid_w = height // patch_size, width // patch_size
        patches = (
            image.reshape(channels, grid_h, patch_size, grid_w, patch_size)
            .permute(1, 3, 0, 2, 4)
            .reshape(grid_h * grid_w, channels * patch_size * patch_size)
        )
        x = F.linear(patches, tower.patch_conv.weight.view(args.hidden_size, -1))
        xf = x.float()
        x = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5) * tower.ln_pre.weight.float()).to(x.dtype)
        positions = torch.stack(torch.meshgrid(torch.arange(grid_h), torch.arange(grid_w), indexing="ij"), dim=-1)
        freqs = cis[positions[..., 0], positions[..., 1]].reshape(-1, head_dim // 2)

        def rms_norm(x, weight):
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5) * weight.float()).to(x.dtype)

        def rope(tensor, rotary_freqs=freqs):
            pairs = tensor.float().reshape(*tensor.shape[:-1], head_dim // 2, 2)
            rotated = torch.view_as_real(torch.view_as_complex(pairs) * rotary_freqs[:, None, :])
            return rotated.flatten(2).type_as(tensor)

        for layer in tower.transformer.layers:
            h = x
            normed = rms_norm(h, layer.attention_norm.weight)
            qkv = F.linear(normed, layer.attention.qkv_proj.weight)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.reshape(-1, args.num_attention_heads, head_dim)
            k = k.reshape(-1, args.num_attention_heads, head_dim)
            v = v.reshape(-1, args.num_attention_heads, head_dim)
            q, k = rope(q), rope(k)
            q_heads = q.transpose(0, 1).unsqueeze(0).float()
            k_heads = k.transpose(0, 1).unsqueeze(0).float()
            v_heads = v.transpose(0, 1).unsqueeze(0).float()
            attended = (
                torch.nn.functional.scaled_dot_product_attention(
                    q_heads,
                    k_heads,
                    v_heads,
                )
                .squeeze(0)
                .transpose(0, 1)
                .to(h.dtype)
                .reshape(-1, args.hidden_size)
            )
            x = h + F.linear(attended, layer.attention.o_proj.weight)
            normed = rms_norm(x, layer.ffn_norm.weight)
            gate_up = F.linear(normed, layer.feed_forward.gate_up_proj.weight)
            gate, up = gate_up.chunk(2, dim=-1)
            x = x + F.linear(F.silu(gate) * up, layer.feed_forward.down_proj.weight)
        outputs.append(x)
    return tuple(outputs)


def test_vision_tower_matches_reference_forward(monkeypatch):
    _patch_vision_layers(monkeypatch)
    args = _tiny_vision_args()
    tower = vision.AscendPixtralVisionTransformer(args, prefix="vision_encoder")
    _seed_tower(tower)
    images = [
        torch.randn(3, 4, 4, generator=torch.Generator().manual_seed(1)),
        torch.randn(3, 14, 8, generator=torch.Generator().manual_seed(2)),
    ]
    with torch.no_grad():
        actual = tower(images)
        expected = _reference_tower(images, tower)
    assert [item.shape for item in actual] == [(4, 8), (28, 8)]
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, rtol=1e-4, atol=1e-4)


def test_real_2d_rope_matches_complex_reference():
    dim, height, width = 8, 3, 4
    freqs = vision.precompute_freqs_cis_2d(dim, height, width, 10000.0)
    freqs_complex = torch.view_as_complex(freqs)
    head_dim = 8
    base = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim))
    freqs_h = torch.outer(torch.arange(height), base[::2]).float()
    freqs_w = torch.outer(torch.arange(width), base[1::2]).float()
    angles = torch.cat(
        (freqs_h[:, None, :].expand(height, width, -1), freqs_w[None, :, :].expand(height, width, -1)),
        dim=-1,
    )
    torch.testing.assert_close(freqs_complex, torch.polar(torch.ones_like(angles), angles))
    xq = torch.randn(1, 5, 2, head_dim)
    xk = torch.randn(1, 5, 2, head_dim)
    positions = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1], [2, 2]])
    selected = freqs_complex[positions[:, 0], positions[:, 1]]
    q_actual, k_actual = vision.apply_rotary_emb_vit(xq, xk, freqs[positions[:, 0], positions[:, 1]])
    for input_tensor, actual in ((xq, q_actual), (xk, k_actual)):
        pairs = input_tensor.float().reshape(1, 5, 2, head_dim // 2, 2)
        rotated = torch.view_as_real(torch.view_as_complex(pairs) * selected[None, :, None, :]).flatten(3)
        torch.testing.assert_close(actual, rotated.type_as(input_tensor))


def test_patch_merger_matches_unfold_layout(monkeypatch):
    _patch_vision_layers(monkeypatch)
    merger = vision.AscendPatchMerger(vision_encoder_dim=4, spatial_merge_size=2)
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        merger.merging_layer.weight.copy_(torch.randn(4, 16, generator=generator))
    image_sizes = [(4, 4), (4, 6)]
    x = torch.randn(sum(h * w for h, w in image_sizes), 4, generator=generator)

    expected = []
    offset = 0
    for h, w in image_sizes:
        tokens = x[offset : offset + h * w].view(h * w, 4)
        offset += h * w
        grid = tokens.view(h, w, 4).permute(2, 0, 1)[None]
        unfolded = F.unfold(grid, kernel_size=2, stride=2).view(1, 4, 2, 2, -1)[0]
        expected.append(unfolded.view(-1, unfolded.shape[-1]).t())
    expected = torch.cat(expected, dim=0)
    torch.testing.assert_close(merger.permute(x, image_sizes), expected)

    with torch.no_grad():
        merged = merger(x, image_sizes)
    torch.testing.assert_close(merged, F.linear(expected, merger.merging_layer.weight))

    merge_indices = []
    offset = 0
    for h, w in image_sizes:
        grid = torch.arange(offset, offset + h * w).view(h // 2, 2, w // 2, 2).permute(0, 2, 1, 3).reshape(-1, 4)
        merge_indices.append(grid)
        offset += h * w
    merge_indices = torch.cat(merge_indices, dim=0)
    torch.testing.assert_close(merger.forward_packed(x, merge_indices), merged)


def test_vision_language_adapter_uses_tanh_gelu(monkeypatch):
    _patch_vision_layers(monkeypatch)
    args = _tiny_vision_args()
    args.adapter_bias = True
    adapter = vision.AscendVisionLanguageAdapter(args, dim=12)
    adapter.gelu.approximate = "tanh"
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        adapter.w_in.weight.copy_(torch.randn(12, 8, generator=generator))
        adapter.w_in.bias.copy_(torch.randn(12, generator=generator))
        adapter.w_out.weight.copy_(torch.randn(12, 12, generator=generator))
        adapter.w_out.bias.copy_(torch.randn(12, generator=generator))
    x = torch.randn(7, 8, generator=generator)
    expected = F.linear(
        F.gelu(F.linear(x, adapter.w_in.weight, adapter.w_in.bias), approximate="tanh"),
        adapter.w_out.weight,
        adapter.w_out.bias,
    )
    torch.testing.assert_close(adapter(x), expected)


class _FakeImageEncoder:
    special_ids = SimpleNamespace(img=10, img_break=12, img_end=13)

    def __call__(self, chunk):
        width, height = chunk.image.size
        return SimpleNamespace(image=torch.zeros(3, height, width).tolist())

    def _image_to_num_tokens(self, image):
        width, height = image.size
        return width // 28, height // 28


def _fake_pixtral_processor():
    image_processor = MistralCommonImageProcessor(_FakeImageEncoder())
    tokenizer = SimpleNamespace(transformers_tokenizer=None)
    return MistralCommonPixtralProcessor(tokenizer=tokenizer, image_processor=image_processor)


def test_image_processor_output_shapes_and_token_ids():
    image_processor = MistralCommonImageProcessor(_FakeImageEncoder())
    images = [Image.new("RGB", (28, 28)), Image.new("RGB", (56, 28))]
    output = image_processor(images)
    assert [item.shape for item in output["images"]] == [(3, 28, 28), (3, 28, 56)]
    same_size = [Image.new("RGB", (28, 28)), Image.new("RGB", (28, 28))]
    batched = image_processor(same_size, return_tensors="pt")
    assert batched["images"].shape == (2, 3, 28, 28)
    assert image_processor.get_number_of_image_patches(28, 28) == (1, 1, 1)
    assert image_processor.get_number_of_image_patches(56, 56) == (4, 2, 2)
    assert image_processor.get_number_of_image_patches(224, 224) == (64, 8, 8)
    processor = _fake_pixtral_processor()
    assert (processor.image_token_id, processor.image_break_id, processor.image_end_id) == (10, 12, 13)


def test_prompt_replacement_matches_merged_patch_grid():
    processor = object.__new__(AscendPixtralMultiModalProcessor)
    processor.info = SimpleNamespace(get_hf_processor=lambda **_kwargs: _fake_pixtral_processor())

    class _Images:
        def get_image_size(self, item_idx):
            del item_idx
            return SimpleNamespace(height=56, width=56)

    class _Items:
        def get_items(self, modality, cls):
            assert modality == "image"
            assert cls.__name__ == "ImageProcessorItems"
            return _Images()

    updates = processor._get_prompt_updates(_Items(), {}, None)
    assert len(updates) == 1
    details = updates[0].replacement(0)
    # 56x56 -> 2x2 merged grid: rows of [IMG, IMG, BREAK], last BREAK -> END.
    assert details.full == [10, 10, 12, 10, 10, 13]
    mask = details.is_embed(details.full)
    assert mask.tolist() == [True, True, False, True, True, False]


def test_vision_config_accepts_pixtral_and_validates_layout():
    quant = {"quant_method": "mistral5", "mxfp8_linears": True}
    text = SimpleNamespace(
        hidden_size=3072,
        moe_latent_size=768,
        linear_num_householder=3,
        index_topk=2048,
        max_position_embeddings=131072,
        quantization_config=quant,
    )
    vision_config = SimpleNamespace(
        hidden_size=2048,
        intermediate_size=6144,
        num_hidden_layers=30,
        num_attention_heads=16,
        patch_size=14,
        spatial_merge_size=2,
        mm_projector_id="patch_merge",
        adapter_bias=False,
    )
    model = SimpleNamespace(
        hf_text_config=text,
        hf_config=SimpleNamespace(quantization_config=quant, vision_config=vision_config),
        model_arch_config=SimpleNamespace(quantization_config=quant),
        dtype=torch.bfloat16,
        multimodal_config=SimpleNamespace(language_model_only=False),
        quantization=None,
        quantization_config=None,
        max_model_len=131072,
    )
    Mistral5NanoConfig.verify_and_update_model_config(model)
    assert text.ascend_index_topk == 2048
    assert not hasattr(text, "index_topk")
    assert model.hf_config.vision_config.hidden_size == 2048

    bad = SimpleNamespace(**vars(vision_config))
    bad.num_hidden_layers = 12
    model.hf_config.vision_config = bad
    model.hf_text_config.index_topk = 2048
    with pytest.raises(ValueError, match="preview Pixtral vision config"):
        Mistral5NanoConfig.verify_and_update_model_config(model)


def test_text_only_config_path_is_unchanged():
    text = SimpleNamespace(
        hidden_size=3072,
        moe_latent_size=768,
        linear_num_householder=3,
        index_topk=2048,
        max_position_embeddings=131072,
    )
    model = SimpleNamespace(
        hf_text_config=text,
        hf_config=SimpleNamespace(),
        model_arch_config=SimpleNamespace(quantization_config=None),
        dtype=torch.bfloat16,
        multimodal_config=SimpleNamespace(language_model_only=True),
        quantization="ascend",
        quantization_config=None,
        max_model_len=131072,
    )
    Mistral5NanoConfig.verify_and_update_model_config(model)
    assert text.ascend_index_topk == 2048
    assert not hasattr(model.hf_config, "vision_config")


def test_mixed_image_text_embedding_scatter_uses_multimodal_mixin():
    wrapper = object.__new__(AscendMistral5NanoForConditionalGeneration)
    nn.Module.__init__(wrapper)
    wrapper._language_model_names = ("language_model",)
    language_model = nn.Module()
    language_model.embed_input_ids = lambda ids: ids.float().unsqueeze(-1).repeat(1, 4) + 1000
    wrapper.language_model = language_model
    # Two requests batched: one text-only, one with 2 image tokens (10,10) and
    # break/end separator tokens (12,13).
    input_ids = torch.tensor([1, 2, 3, 10, 10, 12, 13, 4])
    is_multimodal = torch.tensor([False, False, False, True, True, False, False, False])
    image_embed = torch.tensor([[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]])
    merged = wrapper.embed_input_ids(
        input_ids,
        multimodal_embeddings=(image_embed,),
        is_multimodal=is_multimodal,
    )
    expected = torch.tensor(
        [
            [1001, 1001, 1001, 1001],
            [1002, 1002, 1002, 1002],
            [1003, 1003, 1003, 1003],
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [1012, 1012, 1012, 1012],
            [1013, 1013, 1013, 1013],
            [1004, 1004, 1004, 1004],
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(merged, expected)
    text_only = wrapper.embed_input_ids(torch.tensor([5, 6]))
    assert text_only.shape == (2, 4)


class _CaptureLanguageModel:
    def __init__(self):
        self.seen = []

    def load_weights(self, weights):
        for name, _ in weights:
            self.seen.append(name)
        return {"model.embed_tokens.weight"}


def _make_wrapper_stub(tower, stage_missing=False):
    wrapper = object.__new__(AscendMistral5NanoForConditionalGeneration)
    nn.Module.__init__(wrapper)
    wrapper.vision_args = _tiny_vision_args()
    wrapper.vision_encoder = tower if not stage_missing else StageMissingLayer("image_tower", nn.Identity())
    wrapper.pre_mm_projector_norm = (
        _CpuRMSNorm(8, eps=1e-5) if not stage_missing else StageMissingLayer("image_tower", nn.Identity())
    )
    wrapper.patch_merger = (
        vision.AscendPatchMerger(8, 2) if not stage_missing else StageMissingLayer("image_tower", nn.Identity())
    )
    wrapper.vision_language_adapter = (
        vision.AscendVisionLanguageAdapter(wrapper.vision_args, dim=12)
        if not stage_missing
        else StageMissingLayer("image_tower", nn.Identity())
    )
    wrapper.language_model = _CaptureLanguageModel()
    return wrapper


def test_encode_images_returns_merged_tokens_per_image(monkeypatch):
    _patch_vision_layers(monkeypatch)
    tower = vision.AscendPixtralVisionTransformer(_tiny_vision_args())
    _seed_tower(tower)
    wrapper = _make_wrapper_stub(tower)
    # 4x4 -> 2x2 patches -> 1 merged token; 8x8 -> 4x4 patches -> 4 merged tokens.
    images = [
        torch.randn(3, 4, 4, generator=torch.Generator().manual_seed(1)),
        torch.randn(3, 8, 8, generator=torch.Generator().manual_seed(2)),
    ]
    with torch.no_grad():
        embeds = wrapper.encode_images(images)
    assert [embed.shape for embed in embeds] == [(1, 12), (4, 12)]
    with pytest.raises(ValueError, match="not divisible"):
        wrapper.encode_images([torch.randn(3, 4, 6)])


def test_weight_loading_routes_vision_and_text_weights(monkeypatch):
    _patch_vision_layers(monkeypatch)
    tower = vision.AscendPixtralVisionTransformer(_tiny_vision_args())
    _seed_tower(tower)
    wrapper = _make_wrapper_stub(tower)
    weights = [
        ("tok_embeddings.weight", torch.ones(4, 4)),
        ("layers.0.self_attn.wq.weight", torch.ones(4, 4)),
        ("vision_encoder.patch_conv.weight", torch.full_like(tower.patch_conv.weight, 2.0)),
        ("vision_encoder.ln_pre.weight", torch.full_like(tower.ln_pre.weight, 3.0)),
        ("vision_encoder.transformer.layers.0.attention.wq.weight", torch.full((8, 8), 4.0)),
        ("vision_encoder.transformer.layers.0.attention.wo.weight", torch.full((8, 8), 5.0)),
        ("vision_encoder.transformer.layers.0.feed_forward.w1.weight", torch.full((12, 8), 6.0)),
        ("vision_encoder.transformer.layers.0.feed_forward.w2.weight", torch.full((8, 12), 7.0)),
        ("patch_merger.merging_layer.weight", torch.full((8, 32), 8.0)),
        ("pre_mm_projector_norm.weight", torch.full((8,), 9.0)),
        ("vision_language_adapter.w_in.weight", torch.full((12, 8), 10.0)),
        ("vision_language_adapter.w_out.weight", torch.full((12, 12), 11.0)),
        ("mtp_norm.weight", torch.ones(8)),
    ]
    loaded = wrapper.load_weights(weights)
    assert wrapper.language_model.seen == ["tok_embeddings.weight", "layers.0.self_attn.wq.weight"]
    torch.testing.assert_close(tower.patch_conv.weight, torch.full_like(tower.patch_conv.weight, 2.0))
    torch.testing.assert_close(tower.ln_pre.weight, torch.full_like(tower.ln_pre.weight, 3.0))
    qkv = tower.transformer.layers[0].attention.qkv_proj.weight
    torch.testing.assert_close(qkv[:8], torch.full((8, 8), 4.0))
    torch.testing.assert_close(tower.transformer.layers[0].attention.o_proj.weight, torch.full((8, 8), 5.0))
    gate_up = tower.transformer.layers[0].feed_forward.gate_up_proj.weight
    torch.testing.assert_close(gate_up[:12], torch.full((12, 8), 6.0))
    torch.testing.assert_close(tower.transformer.layers[0].feed_forward.down_proj.weight, torch.full((8, 12), 7.0))
    assert "vision_encoder.transformer.layers.0.attention.qkv_proj.weight" in loaded
    assert "vision_language_adapter.w_out.weight" in loaded
    assert "mtp_norm.weight" not in wrapper.language_model.seen


def test_hf_style_vision_names_are_accepted(monkeypatch):
    _patch_vision_layers(monkeypatch)
    tower = vision.AscendPixtralVisionTransformer(_tiny_vision_args())
    _seed_tower(tower)
    wrapper = _make_wrapper_stub(tower)
    weights = [
        ("model.language_model.tok_embeddings.weight", torch.ones(4, 4)),
        ("model.vision_tower.patch_conv.weight", torch.full_like(tower.patch_conv.weight, 2.0)),
        ("model.multi_modal_projector.linear_1.weight", torch.full((12, 8), 3.0)),
        ("model.multi_modal_projector.linear_2.weight", torch.full((12, 12), 4.0)),
        ("vision_encoder.transformer.layers.0.attention.wq.weight", torch.ones(8, 8)),
    ]
    loaded = wrapper.load_weights(weights)
    assert wrapper.language_model.seen == ["tok_embeddings.weight"]
    torch.testing.assert_close(tower.patch_conv.weight, torch.full_like(tower.patch_conv.weight, 2.0))
    torch.testing.assert_close(wrapper.vision_language_adapter.w_in.weight, torch.full((12, 8), 3.0))
    torch.testing.assert_close(wrapper.vision_language_adapter.w_out.weight, torch.full((12, 12), 4.0))
    assert "vision_language_adapter.w_in.weight" in loaded
    assert "vision_language_adapter.w_out.weight" in loaded


def test_text_only_stage_missing_skips_vision_weights(monkeypatch):
    _patch_vision_layers(monkeypatch)
    wrapper = _make_wrapper_stub(None, stage_missing=True)
    weights = [
        ("tok_embeddings.weight", torch.ones(4, 4)),
        ("vision_encoder.patch_conv.weight", torch.ones(8, 3, 2, 2)),
        ("mtp_norm.weight", torch.ones(8)),
    ]
    loaded = wrapper.load_weights(weights)
    assert wrapper.language_model.seen == ["tok_embeddings.weight"]
    assert loaded == {"language_model.model.embed_tokens.weight"}
    assert wrapper.encode_images([torch.zeros(3, 4, 4)]) == ()
    assert wrapper.get_mm_lora_token_counts(modality="image", mm_kwargs=None, num_mm_embeds=3) == (3, 3)


def test_encoder_cudagraph_metadata_is_inherited(monkeypatch):
    _patch_vision_layers(monkeypatch)
    tower = vision.AscendPixtralVisionTransformer(_tiny_vision_args())
    assert tower.attn_backend == AttentionBackendEnum.TORCH_SDPA
    metadata = tower.packed_attention_metadata([4, 6], torch.device("cpu"))
    assert metadata["cu_seqlens"].tolist() == [0, 4, 10]
    assert metadata["max_seqlen"].item() == 6
    assert metadata["sequence_lengths"] is None
    assert is_vit_use_data_parallel() is False


def test_vision_route_middleware_allows_larger_image_bodies():
    assert NanoTextRoutes.max_request_bytes == 2 * 1024 * 1024
    assert NanoVisionRoutes.max_request_bytes == 64 * 1024 * 1024
    assert issubclass(NanoVisionRoutes, NanoTextRoutes)
    assert NanoVisionRoutes.max_request_bytes > NanoTextRoutes.max_request_bytes
