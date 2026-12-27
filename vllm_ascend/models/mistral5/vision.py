# SPDX-License-Identifier: Apache-2.0
"""Ascend Pixtral vision tower and patch_merge projector for Mistral 5 Nano.

The checkpoint layout and numerics follow upstream vLLM Pixtral, but the
Ascend path avoids complex-valued 2D rotary embeddings and the ``unfold``
based patch merge permutation, both of which are awkward on NPU.  The
real-valued rotary and reshape-based merge below are numerically
bit-identical to the checkpoint reference while keeping the same state-dict
names so the upstream multimodal wrapper can load weights unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.distributed import divide, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import MMEncoderAttention
from vllm.model_executor.layers.conv import Conv2dLayer
from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models import pixtral as _upstream_pixtral
from vllm.model_executor.models.vision import (
    get_fp8_padded_hidden_size,
    is_vit_use_data_parallel,
)
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.registry import AttentionBackendEnum

VisionEncoderArgs = _upstream_pixtral.VisionEncoderArgs


class PackedAttentionMetadata(TypedDict):
    cu_seqlens: torch.Tensor
    max_seqlen: torch.Tensor
    sequence_lengths: torch.Tensor | None


def precompute_freqs_cis_2d(
    dim: int,
    height: int,
    width: int,
    theta: float = 10000.0,
) -> torch.Tensor:
    """Return 2D rotary frequencies as a real ``(H, W, dim/2, 2)`` tensor.

    ``view_as_real(torch.polar(1, freqs_2d))`` yields the same ``(cos, sin)``
    pair without materializing complex tensors on the NPU.
    """
    if dim % 4 != 0:
        raise ValueError(f"2D rotary embedding requires dim divisible by 4, got {dim}")
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freqs_h = torch.outer(torch.arange(height, dtype=torch.float32), freqs[::2])
    freqs_w = torch.outer(torch.arange(width, dtype=torch.float32), freqs[1::2])
    # Broadcast to (H, W, dim/4) and interleave height/width frequencies.
    freqs_2d = torch.cat(
        (
            freqs_h[:, None, :].expand(height, width, -1),
            freqs_w[None, :, :].expand(height, width, -1),
        ),
        dim=-1,
    )
    return torch.stack((torch.cos(freqs_2d), torch.sin(freqs_2d)), dim=-1)


def apply_rotary_emb_vit(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 2D RoPE to packed ``(batch, patches, heads, head_dim)`` q/k."""
    cos = freqs_cis[None, :, None, :, 0]
    sin = freqs_cis[None, :, None, :, 1]

    def rotate(x: torch.Tensor) -> torch.Tensor:
        x_pair = x.float().reshape(*x.shape[:-1], -1, 2)
        x_re, x_im = x_pair[..., 0], x_pair[..., 1]
        rotated = torch.stack((x_re * cos - x_im * sin, x_re * sin + x_im * cos), dim=-1)
        return rotated.flatten(3).type_as(x)

    return rotate(xq), rotate(xk)


def _patch_grid_sizes(images: Sequence[torch.Tensor], patch_size: int) -> list[tuple[int, int]]:
    return [(image.shape[-2] // patch_size, image.shape[-1] // patch_size) for image in images]


def _patch_grid_positions(grid_sizes: Sequence[tuple[int, int]], device: torch.device) -> torch.Tensor:
    positions = np.concatenate([np.indices((h, w)).reshape(2, -1).T for h, w in grid_sizes])
    return async_tensor_h2d(positions, device=device)


def pack_image_patches(
    images: Sequence[torch.Tensor],
    patch_size: tuple[int, int],
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Pack variable-sized CHW images into ``(num_patches, C*ph*pw)``."""
    patch_height, patch_width = patch_size
    patches: list[torch.Tensor] = []
    grid_sizes: list[tuple[int, int]] = []
    for image in images:
        channels, height, width = image.shape
        if height % patch_height or width % patch_width:
            raise ValueError(
                f"Image size {(height, width)} is not divisible by patch size {(patch_height, patch_width)}"
            )
        grid_h, grid_w = height // patch_height, width // patch_width
        grid_sizes.append((grid_h, grid_w))
        # (C, gh, ph, gw, pw) -> (gh, gw, C, ph, pw) -> (gh*gw, C*ph*pw)
        patches.append(
            image.reshape(channels, grid_h, patch_height, grid_w, patch_width)
            .permute(1, 3, 0, 2, 4)
            .reshape(-1, channels * patch_height * patch_width)
        )
    if not patches:
        raise ValueError("Expected at least one image")
    return torch.cat(patches, dim=0), grid_sizes


def _make_packed_sequence_metadata(
    sequence_lengths: list[int],
    attn_backend: AttentionBackendEnum,
    hidden_size: int,
    tp_size: int,
    device: torch.device,
    *,
    num_sequences: int | None = None,
    fp8_padded_hidden_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    lengths = np.array(sequence_lengths, dtype=np.int32)
    if num_sequences is not None:
        if len(lengths) > num_sequences:
            raise ValueError(f"Expected at most {num_sequences} sequences, got {len(lengths)}")
        lengths = np.pad(lengths, (0, num_sequences - len(lengths)))
    cu_seqlens = np.concatenate([np.zeros(1, dtype=np.int32), lengths.cumsum(dtype=np.int32)])
    sequence_lengths_tensor = MMEncoderAttention.maybe_compute_seq_lens(attn_backend, cu_seqlens, device)
    max_seqlen = torch.tensor(
        MMEncoderAttention.compute_max_seqlen(attn_backend, cu_seqlens),
        dtype=torch.int32,
    )
    cu_seqlens_tensor = MMEncoderAttention.maybe_recompute_cu_seqlens(
        attn_backend,
        cu_seqlens,
        hidden_size,
        tp_size,
        device,
        fp8_padded_hidden_size=fp8_padded_hidden_size,
    )
    return cu_seqlens_tensor, max_seqlen, sequence_lengths_tensor


class AscendPixtralAttention(nn.Module):
    def __init__(
        self,
        args: VisionEncoderArgs,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        disable_tp: bool = False,
    ) -> None:
        super().__init__()
        if args.hidden_size % args.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size {args.hidden_size} must be divisible by num_attention_heads {args.num_attention_heads}"
            )
        self.args = args
        self.head_dim = args.hidden_size // args.num_attention_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {self.head_dim}")

        self.qkv_proj = QKVParallelLinear(
            hidden_size=args.hidden_size,
            head_size=self.head_dim,
            total_num_heads=args.num_attention_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wqkv",
            disable_tp=disable_tp,
        )
        self.o_proj = RowParallelLinear(
            input_size=args.hidden_size,
            output_size=args.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wo",
            disable_tp=disable_tp,
        )
        tp_size = 1 if disable_tp else get_tensor_model_parallel_world_size()
        self.n_heads = divide(args.num_attention_heads, tp_size)
        self.attn = MMEncoderAttention(
            num_heads=self.n_heads,
            head_size=self.head_dim,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, patches, _ = x.shape
        qkv, _ = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(batch, patches, self.n_heads, self.head_dim)
        k = k.reshape(batch, patches, self.n_heads, self.head_dim)
        v = v.reshape(batch, patches, self.n_heads, self.head_dim)

        q, k = apply_rotary_emb_vit(q, k, freqs_cis=freqs_cis)
        out = self.attn(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        out = out.reshape(batch, patches, self.n_heads * self.head_dim)
        out, _ = self.o_proj(out)
        return out


class AscendPixtralFeedForward(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        disable_tp: bool = False,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.w13",
            disable_tp=disable_tp,
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=hidden_size,
            bias=False,
            quant_config=quant_config,
            disable_tp=disable_tp,
            prefix=f"{prefix}.w2",
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.gate_up_proj(x)
        x = maybe_fused_act_quant(self.act_fn, x, self.down_proj)
        x, _ = self.down_proj(x)
        return x


class AscendPixtralTransformerBlock(nn.Module):
    def __init__(
        self,
        args: VisionEncoderArgs,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        disable_tp: bool = False,
    ) -> None:
        super().__init__()
        self.attention = AscendPixtralAttention(
            args,
            quant_config=quant_config,
            prefix=f"{prefix}.attention",
            disable_tp=disable_tp,
        )
        self.feed_forward = AscendPixtralFeedForward(
            args.hidden_size,
            args.intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.feed_forward",
            disable_tp=disable_tp,
        )
        self.attention_norm = RMSNorm(args.hidden_size, eps=1e-5)
        self.ffn_norm = RMSNorm(args.hidden_size, eps=1e-5)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        r = self.attention(
            self.attention_norm(x),
            freqs_cis=freqs_cis,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        h = x + r
        r = self.feed_forward(self.ffn_norm(h))
        return h + r


class AscendPixtralTransformer(nn.Module):
    def __init__(
        self,
        args: VisionEncoderArgs,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        disable_tp: bool = False,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                AscendPixtralTransformerBlock(
                    args,
                    quant_config=quant_config,
                    prefix=f"{prefix}.layers.{idx}",
                    disable_tp=disable_tp,
                )
                for idx in range(args.num_hidden_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        if freqs_cis is None:
            raise ValueError("Packed vision attention requires rotary frequencies")
        for layer in self.layers:
            x = layer(
                x,
                freqs_cis=freqs_cis,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                sequence_lengths=sequence_lengths,
            )
        return x


class AscendPixtralVisionTransformer(_upstream_pixtral.VisionTransformer):
    """Pixtral vision encoder with Ascend-friendly real-valued 2D RoPE."""

    def __init__(
        self,
        args: VisionEncoderArgs,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        self.args = args
        self.use_data_parallel = disable_tp = is_vit_use_data_parallel()
        self.patch_conv = Conv2dLayer(
            in_channels=args.num_channels,
            out_channels=args.hidden_size,
            kernel_size=args.patch_size,
            stride=args.patch_size,
            bias=False,
        )
        self.ln_pre = RMSNorm(args.hidden_size, eps=1e-5)
        self.transformer = AscendPixtralTransformer(
            args,
            quant_config=quant_config,
            prefix=f"{prefix}.transformer",
            disable_tp=disable_tp,
        )
        head_dim = args.hidden_size // args.num_attention_heads
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires even head_dim")
        self._freqs_cis: torch.Tensor | None = None
        self.fp8_padded_hidden_size = get_fp8_padded_hidden_size(args.num_attention_heads, head_dim)

    @property
    def patch_size(self) -> int:
        return self.args.patch_size

    @property
    def max_patches_per_side(self) -> int:
        return self.args.image_size // self.args.patch_size

    @property
    def device(self) -> torch.device:
        return self.patch_conv.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_conv.weight.dtype

    @property
    def freqs_cis(self) -> torch.Tensor:
        if self._freqs_cis is None:
            head_dim = self.args.hidden_size // self.args.num_attention_heads
            max_side = self.max_patches_per_side
            freqs = precompute_freqs_cis_2d(head_dim, max_side, max_side, self.args.rope_theta)
            self._freqs_cis = async_tensor_h2d(freqs, device=self.device, dtype=torch.float32)
        return self._freqs_cis

    @property
    def encoder_attention(self) -> MMEncoderAttention:
        """Attention layer of the first block; all blocks share its settings."""
        return cast(MMEncoderAttention, self.transformer.layers[0].attention.attn)  # type: ignore[attr-defined]

    @property
    def attn_backend(self) -> AttentionBackendEnum:
        return self.encoder_attention.attn_backend

    def _patch_input_step(
        self, out: torch.Tensor, grids: list[tuple[int, int]], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Kept as a separate helper so both eager and encoder-graph capture
        # paths apply patch projection identically.
        raise NotImplementedError

    def packed_attention_metadata(
        self,
        sequence_lengths: list[int],
        device: torch.device,
        *,
        num_sequences: int | None = None,
    ) -> PackedAttentionMetadata:
        tp_size = 1 if self.use_data_parallel else get_tensor_model_parallel_world_size()
        cu_seqlens, max_seqlen, sequence_lengths_tensor = _make_packed_sequence_metadata(
            sequence_lengths,
            self.attn_backend,
            self.args.hidden_size,
            tp_size,
            device,
            num_sequences=num_sequences,
            fp8_padded_hidden_size=self.fp8_padded_hidden_size,
        )
        return {
            "cu_seqlens": cu_seqlens,
            "max_seqlen": max_seqlen,
            "sequence_lengths": sequence_lengths_tensor,
        }

    def forward_packed(
        self,
        patches: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        freqs = self.freqs_cis[positions[:, 0], positions[:, 1]]
        x = F.linear(patches, self.patch_conv.weight.view(self.args.hidden_size, -1), None)
        x = self.ln_pre(x.unsqueeze(0))
        out = self.transformer(
            x,
            freqs_cis=freqs,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        return out.squeeze(0)

    def forward(self, images: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        patches, grid_sizes = pack_image_patches(images, (self.args.patch_size, self.args.patch_size))
        patches = patches.to(self.dtype)
        embed_sizes = [h * w for h, w in grid_sizes]
        out = self.forward_packed(
            patches,
            _patch_grid_positions(grid_sizes, patches.device),
            **self.packed_attention_metadata(embed_sizes, patches.device),
        )
        return torch.split(out, embed_sizes)


class AscendPatchMerger(_upstream_pixtral.PatchMerger):
    """Learned spatial merge of ``spatial_merge_size ** 2`` adjacent patches."""

    def __init__(
        self,
        vision_encoder_dim: int,
        spatial_merge_size: int,
        use_mlp_bias: bool = False,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        if spatial_merge_size <= 0:
            raise ValueError(f"spatial_merge_size must be positive, got {spatial_merge_size}")
        self.spatial_merge_size = spatial_merge_size
        self.merging_layer = ReplicatedLinear(
            vision_encoder_dim * spatial_merge_size**2,
            vision_encoder_dim,
            bias=use_mlp_bias,
            return_bias=False,
            prefix=f"{prefix}.merging_layer",
        )

    def forward(self, x: torch.Tensor, image_sizes: list[tuple[int, int]]) -> torch.Tensor:
        return self.merging_layer(self.permute(x, image_sizes))

    def forward_packed(self, x: torch.Tensor, merge_indices: torch.Tensor) -> torch.Tensor:
        merged = x[merge_indices]
        return self.merging_layer(merged.transpose(1, 2).reshape(merge_indices.shape[0], -1))

    def permute(self, x: torch.Tensor, image_sizes: list[tuple[int, int]]) -> torch.Tensor:
        """Match the checkpoint ``unfold`` layout without using ``unfold``.

        For each image the patch grid ``(H, W, D)`` is grouped into blocks of
        ``m x m`` and flattened channel-major as ``(D, m, m)``, matching
        ``unfold``'s channel ordering and the upstream merger weights.
        """
        tokens_per_image = [h * w for h, w in image_sizes]
        if sum(tokens_per_image) != x.shape[0]:
            raise ValueError(f"image_sizes cover {sum(tokens_per_image)} patches, but input has {x.shape[0]} rows")
        m = self.spatial_merge_size
        merged: list[torch.Tensor] = []
        offset = 0
        for h, w in image_sizes:
            if h % m or w % m:
                raise ValueError(f"Patch grid {(h, w)} is not divisible by spatial_merge_size {m}")
            num_tokens = h * w
            grid = x[offset : offset + num_tokens].view(h // m, m, w // m, m, -1)
            # (br, ir, bc, ic, d) -> (br, bc, d, ir, ic) -> (blocks, d * m * m)
            merged.append(grid.permute(0, 2, 4, 1, 3).reshape(-1, x.shape[-1] * m * m))
            offset += num_tokens
        return torch.cat(merged, dim=0)


class AscendVisionLanguageAdapter(_upstream_pixtral.VisionLanguageAdapter):
    """Two-layer GELU adapter from vision width to the language hidden size."""

    def __init__(self, args: VisionEncoderArgs, dim: int, prefix: str = "") -> None:
        nn.Module.__init__(self)
        if not isinstance(args, VisionEncoderArgs):
            raise TypeError(f"Expected VisionEncoderArgs, got {type(args).__name__}")
        self.w_in = ReplicatedLinear(
            args.hidden_size,
            dim,
            bias=args.adapter_bias,
            return_bias=False,
            prefix=f"{prefix}.w_in",
        )
        self.gelu = nn.GELU()
        self.w_out = ReplicatedLinear(
            dim,
            dim,
            bias=args.adapter_bias,
            return_bias=False,
            prefix=f"{prefix}.w_out",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_out(self.gelu(self.w_in(x)))
