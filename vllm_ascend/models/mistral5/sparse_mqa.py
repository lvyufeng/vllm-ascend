# SPDX-License-Identifier: Apache-2.0
"""Ascend sparse MQA attention for the Mistral 5 Nano DSA blocks.

The eight DSA blocks of the preview checkpoint use one MQA KV head with
``head_dim=256`` and a ``topk=2048`` lightning indexer.  Ascend's
``npu_sparse_flash_attention`` kernel requires ``qk_head_dim == v_head_dim ==
512``.  We therefore store a contiguous ``[K(256) | V(256)]`` page plane and
a contiguous indexer-key plane for each layer (two components of the packed
attention cache).  The main attention kernel reads the first plane as
``key=value`` (the query is padded with 256 zeros, so its dot product only
sees ``K`` and the second half of the output is the weighted sum of ``V``).
Keeping both planes contiguous avoids the full-prefix contiguous copy the
Ascend sparse kernel otherwise performs for a strided cache view.
"""

from dataclasses import dataclass, fields
from typing import ClassVar

import torch
import torch.nn.functional as F
import torch_npu
from torch import nn
from vllm.config.cache import CacheDType
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import LayerNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import AttentionImpl
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionMetadataBuilder,
)
from vllm_ascend.core.kv_cache_interface import AscendPackedAttentionSpec

from .config import resolve_w8a8_group

_MQA_HEAD_DIM = 256
_INDEXER_HEAD_DIM = 128
_C8_TILE_SIZE = 128
_C8_NUM_SCALES = (_MQA_HEAD_DIM * 2) // _C8_TILE_SIZE
_C8_MAIN_DIM = _MQA_HEAD_DIM * 2
_C8_MAIN_ROW_BYTES = _C8_MAIN_DIM + _C8_NUM_SCALES * get_dtype_size(torch.float32)
_SPARSE_MQA_CACHE_ROW = _MQA_HEAD_DIM * 2 + _INDEXER_HEAD_DIM


@triton.jit
def _write_sparse_mqa_cache_kernel(
    k_ptr,
    v_ptr,
    ik_ptr,
    kv_cache_ptr,
    ik_cache_ptr,
    slot_ptr,
    num_tokens,
    k_tok_stride,
    v_tok_stride,
    ik_tok_stride,
    kv_block_stride,
    kv_tok_stride,
    ik_block_stride,
    ik_tok_stride_cache,
    block_size,
    HAS_INDEXER: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= num_tokens:
        return
    slot = tl.load(slot_ptr + pid).to(tl.int64)
    if slot < 0:
        return
    block = slot // block_size
    offset = slot - block * block_size
    row = kv_cache_ptr + block * kv_block_stride + offset * kv_tok_stride
    offs = tl.arange(0, 256)
    kv = tl.load(k_ptr + pid * k_tok_stride + offs)
    tl.store(row + offs, kv)
    vv = tl.load(v_ptr + pid * v_tok_stride + offs)
    tl.store(row + 256 + offs, vv)
    if HAS_INDEXER:
        ik_row = ik_cache_ptr + block * ik_block_stride + offset * ik_tok_stride_cache
        offs_i = tl.arange(0, 128)
        ik = tl.load(ik_ptr + pid * ik_tok_stride + offs_i)
        tl.store(ik_row + offs_i, ik)


def _write_sparse_mqa_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    indexer_key: torch.Tensor | None,
    kv_cache: torch.Tensor,
    indexer_cache: torch.Tensor | None,
    slot_mapping: torch.Tensor,
    num_tokens: int,
) -> None:
    if num_tokens <= 0:
        return
    has_indexer = indexer_key is not None
    ik = indexer_key if has_indexer else key
    ik_cache = indexer_cache if has_indexer else kv_cache
    _write_sparse_mqa_cache_kernel[(num_tokens,)](
        key,
        value,
        ik,
        kv_cache,
        ik_cache,
        slot_mapping,
        num_tokens,
        key.stride(0),
        value.stride(0),
        ik.stride(0) if has_indexer else 0,
        kv_cache.stride(0),
        kv_cache.stride(1),
        ik_cache.stride(0) if has_indexer else 0,
        ik_cache.stride(1) if has_indexer else 0,
        kv_cache.shape[1],
        HAS_INDEXER=has_indexer,
    )


def _quantize_sparse_mqa_rows_int8(
    rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[tokens, 512]`` K/V rows to packed INT8 plus 4 FP32 scales.

    ``rows`` is ``[K(256) | V(256)]`` per token.  The 512 values are split
    into four 128-value tiles with an independent symmetric scale each;
    the returned scales are ``[K tile 0, K tile 1, V tile 0, V tile 1]``,
    matching the C8 sparse-attention operator's row contract.
    """
    values = rows.float().reshape(-1, _C8_NUM_SCALES, _C8_TILE_SIZE)
    scales = values.abs().amax(dim=-1).clamp_min(1e-12) / 127.0
    quantized = torch.round(values / scales.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return quantized.reshape(-1, 512), scales


def pack_sparse_mqa_kv_int8(quantized: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack ``[..., 512]`` INT8 payload and ``[..., 4]`` FP32 scales into rows."""
    if quantized.dtype != torch.int8 or quantized.shape[-1] != _C8_MAIN_DIM:
        raise ValueError(f"Expected int8 payload with last dim {_C8_MAIN_DIM}.")
    if scales.dtype != torch.float32 or scales.shape[:-1] != quantized.shape[:-1] or scales.shape[-1] != 4:
        raise ValueError("Expected FP32 scales with the same leading shape and four values per row.")
    leading = quantized.shape[:-1]
    payload = quantized.reshape(-1, _C8_MAIN_DIM)
    scale_bytes = scales.reshape(-1, 4).contiguous().view(torch.int8)
    return torch.cat((payload, scale_bytes), dim=-1).reshape(*leading, _C8_MAIN_ROW_BYTES)


def unpack_sparse_mqa_kv_int8(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split packed rows into the INT8 payload and the four FP32 scales."""
    if packed.dtype != torch.int8 or packed.shape[-1] != _C8_MAIN_ROW_BYTES:
        raise ValueError(f"Expected int8 rows of {_C8_MAIN_ROW_BYTES} bytes.")
    payload = packed[..., :_C8_MAIN_DIM]
    scales = packed[..., _C8_MAIN_DIM:].contiguous().view(torch.float32)
    return payload, scales


def sparse_mqa_int8_scale_view(kv_cache: torch.Tensor) -> torch.Tensor:
    """Return the FP32 scale view over each packed row's tail bytes."""
    if kv_cache.dtype != torch.int8 or kv_cache.ndim != 4 or kv_cache.shape[-1] != _C8_MAIN_ROW_BYTES:
        raise ValueError(f"Expected int8 KV cache with last dim {_C8_MAIN_ROW_BYTES}.")
    if kv_cache.stride(-1) != 1:
        raise ValueError("Packed INT8 KV rows must be contiguous along the last dimension.")
    element_size = get_dtype_size(torch.float32)
    if any(stride % element_size for stride in kv_cache.stride()[:-1]):
        raise ValueError("Packed INT8 KV cache strides must be 4-byte aligned for the FP32 scale view.")
    if kv_cache.storage_offset() % element_size:
        raise ValueError("Packed INT8 KV cache base offset must be 4-byte aligned for the FP32 scale view.")
    floats = kv_cache.view(torch.float32)
    start = _C8_MAIN_DIM // element_size
    return floats[..., start : start + _C8_NUM_SCALES]


def _write_sparse_mqa_int8_cache_cpu(
    key: torch.Tensor,
    value: torch.Tensor,
    indexer_key: torch.Tensor | None,
    kv_cache: torch.Tensor,
    indexer_cache: torch.Tensor | None,
    slot_mapping: torch.Tensor,
    num_tokens: int,
) -> None:
    """CPU reference for boundary and layout tests; the NPU path is the Triton kernel."""
    key_rows = key.reshape(-1, _MQA_HEAD_DIM)[:num_tokens]
    value_rows = value.reshape(-1, _MQA_HEAD_DIM)[:num_tokens]
    quantized, scales = _quantize_sparse_mqa_rows_int8(torch.cat((key_rows, value_rows), dim=-1))
    slots = slot_mapping[:num_tokens].to(device=kv_cache.device, dtype=torch.long)
    capacity = kv_cache.shape[0] * kv_cache.shape[1]
    valid = (slots >= 0) & (slots < capacity)
    if not bool(valid.any().item()):
        return
    selected = slots[valid]
    flat = kv_cache.view(-1, _C8_MAIN_ROW_BYTES)
    flat[selected, :_C8_MAIN_DIM] = quantized[valid]
    flat_float = kv_cache.view(torch.float32).view(-1, _C8_MAIN_ROW_BYTES // 4)
    flat_float[selected, _C8_MAIN_DIM // 4 :] = scales.to(torch.float32)[valid]
    if indexer_key is not None and indexer_cache is not None:
        ik_flat = indexer_cache.view(-1, _INDEXER_HEAD_DIM)
        ik_rows = indexer_key.reshape(-1, _INDEXER_HEAD_DIM)[:num_tokens].to(dtype=ik_flat.dtype)
        ik_flat[selected] = ik_rows[valid]


@triton.jit
def _write_sparse_mqa_int8_cache_kernel(
    k_ptr,
    v_ptr,
    ik_ptr,
    kv_cache_ptr,
    ik_cache_ptr,
    slot_ptr,
    num_tokens,
    capacity,
    k_tok_stride,
    v_tok_stride,
    ik_tok_stride,
    kv_block_stride,
    kv_tok_stride,
    ik_block_stride,
    ik_tok_stride_cache,
    block_size,
    HAS_INDEXER: tl.constexpr,
):
    """Quantize K/V per token (four 128-value tiles) into packed int8 rows."""
    pid = tl.program_id(0)
    if pid >= num_tokens:
        return
    slot = tl.load(slot_ptr + pid).to(tl.int64)
    if (slot < 0) | (slot >= capacity):
        return
    block = slot // block_size
    offset = slot - block * block_size
    row = kv_cache_ptr + block * kv_block_stride + offset * kv_tok_stride
    scale_row = row + 512
    # Four FP32 scales occupy bytes 512..527 of the 528-byte packed row.
    scales = scale_row.to(tl.pointer_type(tl.float32))
    QUANT_MAX: tl.constexpr = 127.0
    SCALE_MIN: tl.constexpr = 1e-12
    tiles = tl.arange(0, 2)[:, None]
    lanes = tl.arange(0, 128)[None, :]
    tile_offs = tiles * 128 + lanes
    k = tl.load(k_ptr + pid * k_tok_stride + tile_offs).to(tl.float32)
    k_scale = tl.maximum(tl.max(tl.abs(k), axis=1) / QUANT_MAX, SCALE_MIN)
    k_q = tl.minimum(tl.maximum(tl.extra.cann.libdevice.nearbyint(k / k_scale[:, None]), -QUANT_MAX), QUANT_MAX)
    tl.store(row + tile_offs, k_q.to(tl.int8))
    v = tl.load(v_ptr + pid * v_tok_stride + tile_offs).to(tl.float32)
    v_scale = tl.maximum(tl.max(tl.abs(v), axis=1) / QUANT_MAX, SCALE_MIN)
    v_q = tl.minimum(tl.maximum(tl.extra.cann.libdevice.nearbyint(v / v_scale[:, None]), -QUANT_MAX), QUANT_MAX)
    tl.store(row + 256 + tile_offs, v_q.to(tl.int8))
    s_idx = tl.arange(0, 2)
    tl.store(scales + s_idx, k_scale)
    tl.store(scales + 2 + s_idx, v_scale)
    if HAS_INDEXER:
        ik_row = ik_cache_ptr + block * ik_block_stride + offset * ik_tok_stride_cache
        offs_i = tl.arange(0, 128)
        ik = tl.load(ik_ptr + pid * ik_tok_stride + offs_i)
        tl.store(ik_row + offs_i, ik)


def _write_sparse_mqa_int8_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    indexer_key: torch.Tensor | None,
    kv_cache: torch.Tensor,
    indexer_cache: torch.Tensor | None,
    slot_mapping: torch.Tensor,
    num_tokens: int,
) -> None:
    if num_tokens <= 0:
        return
    if kv_cache.dtype != torch.int8 or kv_cache.shape[-1] != _C8_MAIN_ROW_BYTES:
        raise ValueError(f"Expected int8 KV cache with last dim {_C8_MAIN_ROW_BYTES}.")
    if not kv_cache.is_contiguous():
        raise ValueError("Mistral 5 sparse MQA int8 KV cache must be contiguous.")
    if indexer_cache is not None and not indexer_cache.is_contiguous():
        raise ValueError("Mistral 5 sparse MQA indexer cache must be contiguous.")
    if kv_cache.device.type != "npu":
        _write_sparse_mqa_int8_cache_cpu(key, value, indexer_key, kv_cache, indexer_cache, slot_mapping, num_tokens)
        return
    has_indexer = indexer_key is not None
    ik = indexer_key if has_indexer else key
    ik_cache = indexer_cache if has_indexer else kv_cache
    _write_sparse_mqa_int8_cache_kernel[(num_tokens,)](
        key,
        value,
        ik,
        kv_cache,
        ik_cache,
        slot_mapping,
        num_tokens,
        kv_cache.shape[0] * kv_cache.shape[1],
        key.stride(0),
        value.stride(0),
        ik.stride(0) if has_indexer else 0,
        kv_cache.stride(0),
        kv_cache.stride(1),
        ik_cache.stride(0) if has_indexer else 0,
        ik_cache.stride(1) if has_indexer else 0,
        kv_cache.shape[1],
        HAS_INDEXER=has_indexer,
    )


def _dequantize_sparse_mqa_selected_rows_cpu(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU reference for one request's logical prefix ``0..seq_len-1``."""
    key = torch.empty((seq_len, _MQA_HEAD_DIM), dtype=torch.bfloat16, device=kv_cache.device)
    value = torch.empty_like(key)
    if seq_len == 0:
        return key, value
    block_size = kv_cache.shape[1]
    pages = block_table.long()
    positions = torch.arange(seq_len, device=kv_cache.device)
    rows = kv_cache[pages[positions // block_size], positions % block_size, 0]
    payload, scales = unpack_sparse_mqa_kv_int8(rows)
    values = payload.float().reshape(seq_len, _C8_NUM_SCALES, _C8_TILE_SIZE) * scales.reshape(
        seq_len, _C8_NUM_SCALES, 1
    )
    values = values.reshape(seq_len, _C8_MAIN_DIM).to(torch.bfloat16)
    return values[:, :_MQA_HEAD_DIM], values[:, _MQA_HEAD_DIM:]


def _c8_sparse_attention_reference(
    query: torch.Tensor,
    topk_indices: torch.Tensor,
    block_table: torch.Tensor,
    actual_query: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    kv_cache: torch.Tensor,
    *,
    apply_causal: bool,
) -> torch.Tensor:
    """Dense CPU reference for the C8 operator.

    It exists for CPU tests that need to exercise the packed-row
    dequantization and causal mask without the NPU operator.
    """
    out = torch.zeros_like(query)
    num_reqs = block_table.shape[0]
    max_blocks = block_table.shape[1]
    for req in range(num_reqs):
        q_start = 0 if req == 0 else int(actual_query[req - 1].item())
        q_end = int(actual_query[req].item())
        seq_len = int(seq_lens[req].item())
        if q_end <= q_start:
            continue
        if apply_causal:
            req_k, req_v = _dequantize_sparse_mqa_selected_rows_cpu(kv_cache, block_table[req], seq_len)
        else:
            flat = torch.zeros((max_blocks * kv_cache.shape[1], _C8_MAIN_ROW_BYTES), dtype=torch.int8)
            for page in range(max_blocks):
                flat[page * kv_cache.shape[1] : (page + 1) * kv_cache.shape[1]] = kv_cache[
                    int(block_table[req, page].item())
                ][:, 0]
            payload, row_scales = unpack_sparse_mqa_kv_int8(flat)
            values = payload.float().reshape(-1, _C8_NUM_SCALES, _C8_TILE_SIZE) * row_scales.reshape(
                -1, _C8_NUM_SCALES, 1
            )
            values = values.reshape(-1, _C8_MAIN_DIM).to(torch.bfloat16)
            req_k, req_v = values[:, :_MQA_HEAD_DIM], values[:, _MQA_HEAD_DIM:]
        for token in range(q_start, q_end):
            indices = topk_indices[token, 0, :] if topk_indices.ndim == 3 else topk_indices[token, :]
            valid = (indices >= 0) & (indices.to(torch.long) < req_k.shape[0])
            if apply_causal:
                valid &= indices.to(torch.long) <= seq_len - (q_end - token)
            valid_idx = indices[valid].to(torch.long)
            if valid_idx.numel() == 0:
                continue
            scores = (query[token].float() @ req_k[valid_idx].float().T) * scale
            probs = torch.softmax(scores, dim=-1)
            out[token] = (probs @ req_v[valid_idx].float()).to(torch.bfloat16)
    return out


class NanoIndexer(nn.Module):
    """Checkpoint-compatible Mistral 5 DSA indexer projected in BF16."""

    def __init__(self, *, vllm_config, config, prefix: str) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        self.n_heads = int(getattr(config, "index_n_heads", 4))
        self.head_dim = int(getattr(config, "index_head_dim", _INDEXER_HEAD_DIM))
        self.topk_tokens = int(getattr(config, "ascend_index_topk", 2048))
        eps = float(getattr(config, "indexer_norm_eps", 1e-6))
        self.q_input_norm = LayerNorm(hidden_size, eps=eps)
        self.wq_b = ReplicatedLinear(
            hidden_size,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.wq_b",
        )
        self.wk_weights_proj = MergedColumnParallelLinear(
            hidden_size,
            [self.head_dim, self.n_heads],
            bias=False,
            quant_config=None,
            disable_tp=True,
            prefix=f"{prefix}.wk_weights_proj",
        )
        self.k_norm = LayerNorm(self.head_dim, eps=eps)
        self.weights_scale = self.head_dim**-0.5 * self.n_heads**-0.5

    def project(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_in = self.q_input_norm(hidden_states)
        q, _ = self.wq_b(q_in)
        q = q.view(-1, self.n_heads, self.head_dim)
        kw, _ = self.wk_weights_proj(hidden_states)
        k, weights = kw.split([self.head_dim, self.n_heads], dim=-1)
        k = self.k_norm(k)
        weights = weights * self.weights_scale
        return q, k, weights


def _copy_attention_spec_fields(spec: AttentionSpec) -> dict:
    valid = {f.name for f in fields(AscendMistral5SparseMQACacheSpec) if f.init}
    return {f.name: getattr(spec, f.name) for f in fields(spec) if f.name in valid}


@dataclass(frozen=True, kw_only=True)
class AscendMistral5SparseMQACacheSpec(AscendPackedAttentionSpec):
    """Paged cache holding ``[K(256) | V(256) | indexer_K(128)]`` rows.

    BF16 rows store K, V and the indexer key directly.  An INT8 spec leaves
    the indexer plane BF16 and stores the main plane as a 528-byte packed
    row: ``[K(256 int8) | V(256 int8) | 4 tile scales (FP32)]``; see
    ``_C8_MAIN_ROW_BYTES``.
    """

    # The MTP layer uses ordinary dense FIA but needs the same independent
    # contiguous planes. Declare this on the layout, not the global backend.
    requires_private_hybrid_planes: ClassVar[bool] = True

    def _validate_int8_geometry(self) -> None:
        if self.num_kv_heads != 1 or self.head_size != _MQA_HEAD_DIM or self.head_size_v != _MQA_HEAD_DIM:
            raise ValueError(
                "Mistral 5 sparse MQA int8 KV cache requires one KV head with "
                f"K/V head_dim {_MQA_HEAD_DIM}, got heads={self.num_kv_heads}, "
                f"head_size={self.head_size}, head_size_v={self.head_size_v}."
            )

    @property
    def state_content_size_bytes(self) -> int:
        if self.is_int8():
            self._validate_int8_geometry()
            return _C8_MAIN_ROW_BYTES + _INDEXER_HEAD_DIM * get_dtype_size(torch.bfloat16)
        return (self.head_size + self.head_size_v + _INDEXER_HEAD_DIM) * get_dtype_size(self.dtype)

    def is_int8(self) -> bool:
        return self.dtype == torch.int8

    def get_packed_cache_layout(
        self, kernel_block_size: int
    ) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
        if self.is_int8():
            self._validate_int8_geometry()
            rv = (kernel_block_size, self.num_kv_heads, _C8_MAIN_ROW_BYTES)
            ik = (kernel_block_size, self.num_kv_heads, _INDEXER_HEAD_DIM)
            return ((rv, ik), (torch.int8, torch.bfloat16))
        kv_row = self.head_size + self.head_size_v
        rv = (kernel_block_size, self.num_kv_heads, kv_row)
        ik = (kernel_block_size, self.num_kv_heads, _INDEXER_HEAD_DIM)
        return ((rv, ik), (self.dtype, self.dtype))


class AscendMistral5SparseMQABackend(AscendAttentionBackend):
    """Dense-MQA cache backend that runs the token-level sparse kernels."""

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["auto", "bfloat16", "int8"]
    # The K/V/update is done inside ``forward``; vLLM must not call its
    # generic reshape-and-cache helper first.
    forward_includes_kv_cache_update = True
    # Reuse the contiguous-component allocator path to keep this cache on a
    # dedicated backing allocation.  The actual page layout is packed by
    # ``AscendPackedAttentionSpec`` below.
    uses_contiguous_cache_components = True

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return AscendMistral5SparseMQABackendImpl

    @staticmethod
    def get_builder_cls():
        return AscendAttentionMetadataBuilder

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if isinstance(spec, AscendMistral5SparseMQACacheSpec):
            return spec
        return AscendMistral5SparseMQACacheSpec(**_copy_attention_spec_fields(spec))

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "",
    ) -> tuple[int, ...]:
        del head_size, cache_dtype_str
        return (num_blocks, block_size, num_kv_heads, _SPARSE_MQA_CACHE_ROW)

    @classmethod
    def get_runtime_shapes_and_dtypes(
        cls,
        spec: AttentionSpec,
        num_blocks: int,
        layout=None,
        kernel_block_size: int | None = None,
    ):
        del layout
        block_size = spec.block_size if kernel_block_size is None else kernel_block_size
        if block_size <= 0 or spec.block_size % block_size:
            raise ValueError("Attention kernel block size must divide the manager block size.")
        runtime_blocks = num_blocks * (spec.block_size // block_size)
        if spec.dtype == torch.int8:
            if spec.num_kv_heads != 1 or spec.head_size != _MQA_HEAD_DIM or spec.head_size_v != _MQA_HEAD_DIM:
                raise ValueError("Mistral 5 sparse MQA int8 KV cache requires one KV head with K/V head_dim 256.")
            return (
                (
                    (runtime_blocks, block_size, spec.num_kv_heads, _C8_MAIN_ROW_BYTES),
                    (runtime_blocks, block_size, spec.num_kv_heads, _INDEXER_HEAD_DIM),
                ),
                (torch.int8, torch.bfloat16),
            )
        kv_row = spec.head_size + spec.head_size_v
        return (
            (
                (runtime_blocks, block_size, spec.num_kv_heads, kv_row),
                (runtime_blocks, block_size, spec.num_kv_heads, _INDEXER_HEAD_DIM),
            ),
            (spec.dtype, spec.dtype),
        )

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [128]

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return False


class AscendMistral5SparseMQABackendImpl(AttentionImpl):
    is_sparse = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None,
        alibi_slopes=None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap=None,
        attn_type=None,
        kv_sharing_target_layer_name=None,
        **kwargs,
    ) -> None:
        del alibi_slopes, sliding_window, logits_soft_cap, attn_type
        del kv_sharing_target_layer_name, kwargs
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.topk_tokens = 2048
        self._pending_indexer: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping) -> None:
        return None

    @staticmethod
    def _unpack_metadata(attn_metadata, num_tokens: int, device=None):
        query_start_loc = getattr(attn_metadata, "query_start_loc", None)
        if query_start_loc is None:
            query_start_loc = getattr(attn_metadata, "query_start_loc_gpu", None)
        seq_lens = getattr(attn_metadata, "seq_lens", None)
        # The generic Ascend metadata keeps a CPU mirror in ``seq_lens`` for
        # FIA's host-side planning; the kernels need the device copy.
        seq_lens_device = getattr(attn_metadata, "seq_lens_gpu", None)
        if seq_lens_device is not None and seq_lens_device.numel() > 0:
            seq_lens = seq_lens_device
        block_tables = getattr(attn_metadata, "block_tables", None)
        if block_tables is None:
            block_tables = getattr(attn_metadata, "block_table", None)
        slot_mapping = getattr(attn_metadata, "slot_mapping", None)
        if query_start_loc is None or seq_lens is None or block_tables is None or slot_mapping is None:
            raise RuntimeError(
                "Mistral 5 sparse MQA needs query_start_loc, seq_lens, "
                "block_tables and slot_mapping in its attention metadata"
            )
        num_reqs = min(
            int(query_start_loc.numel()) - 1,
            int(seq_lens.numel()),
            int(block_tables.shape[0]),
        )
        if num_reqs <= 0 or num_tokens <= 0:
            return None
        target_device = device
        if target_device is None:
            target_device = query_start_loc.device
        block_table = block_tables[:num_reqs]
        if block_table.dtype != torch.int32:
            block_table = block_table.to(torch.int32)
        if block_table.device != target_device:
            block_table = block_table.to(target_device)
        block_table = block_table.contiguous()
        seq_lens_i32 = seq_lens[:num_reqs].to(torch.int32).contiguous()
        if seq_lens_i32.device != target_device:
            seq_lens_i32 = seq_lens_i32.to(target_device).contiguous()
        actual_query = query_start_loc[1 : num_reqs + 1].to(torch.int32).contiguous()
        if actual_query.device != target_device:
            actual_query = actual_query.to(target_device).contiguous()
        slot_mapping = slot_mapping[:num_tokens]
        if slot_mapping.device != target_device:
            slot_mapping = slot_mapping.to(target_device)
        return block_table, seq_lens_i32, actual_query, slot_mapping

    def forward(
        self,
        layer,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache,
        attn_metadata,
        output: torch.Tensor | None = None,
        output_scale=None,
        output_block_scale=None,
        **kwargs,
    ) -> torch.Tensor:
        del output_scale, output_block_scale, kwargs
        assert output is not None, "Output tensor must be provided."
        if attn_metadata is None:
            self._pending_indexer = None
            return output.fill_(0)

        pending = self._pending_indexer
        self._pending_indexer = None
        total_tokens = query.shape[0]
        num_tokens = min(int(attn_metadata.num_actual_tokens), total_tokens)
        if num_tokens <= 0:
            return output.fill_(0)

        metadata = self._unpack_metadata(attn_metadata, num_tokens, device=query.device)
        if metadata is None:
            return output.fill_(0)
        block_table, seq_lens, actual_query, slot_mapping = metadata

        if isinstance(kv_cache, (tuple, list)):
            if len(kv_cache) < 2 or kv_cache[0] is None or kv_cache[1] is None:
                raise RuntimeError("Mistral 5 sparse MQA needs both cache components")
            kv_tensor, indexer_tensor = kv_cache[0], kv_cache[1]
        else:
            # Backwards-compatible single-tensor layout for tests/tools.
            cache = kv_cache
            if cache is None or cache.numel() == 0:
                raise RuntimeError("Mistral 5 sparse MQA cache is not bound")
            if cache.dtype == torch.int8:
                raise RuntimeError("Mistral 5 sparse MQA int8 cache requires both cache components")
            kv_tensor = cache[..., :512]
            indexer_tensor = cache[..., 512:640]
        if kv_tensor is None or kv_tensor.numel() == 0:
            raise RuntimeError("Mistral 5 sparse MQA cache is not bound")
        if indexer_tensor is None or indexer_tensor.numel() == 0:
            raise RuntimeError("Mistral 5 sparse MQA indexer cache is not bound")
        if indexer_tensor.dtype != torch.bfloat16:
            raise RuntimeError("Mistral 5 sparse MQA keeps the indexer key cache in bfloat16")
        is_int8 = kv_tensor.dtype == torch.int8
        if not is_int8 and kv_tensor.dtype != torch.bfloat16:
            raise RuntimeError(f"Unsupported Mistral 5 sparse MQA KV dtype {kv_tensor.dtype}")
        if is_int8:
            if kv_tensor.ndim != 4 or kv_tensor.shape[-1] != _C8_MAIN_ROW_BYTES or not kv_tensor.is_contiguous():
                raise RuntimeError("Mistral 5 sparse MQA int8 cache requires contiguous 528-byte rows")
        if key is None or value is None:
            raise RuntimeError("Mistral 5 sparse MQA requires key and value inputs")
        key = key[:num_tokens]
        value = value[:num_tokens]

        if pending is None:
            raise RuntimeError("Mistral 5 sparse MQA requires indexer projections")
        indexer_q, indexer_k, indexer_weights = pending
        if indexer_q.shape[0] < num_tokens:
            raise RuntimeError(f"Indexer produced {indexer_q.shape[0]} query rows, need {num_tokens}")
        indexer_q = indexer_q[:num_tokens]
        indexer_k = indexer_k[:num_tokens]
        indexer_weights = indexer_weights[:num_tokens]

        # Store K/V and the indexer key in the same paged block table.  INT8
        # quantizes only the main [K | V] plane; the indexer key stays BF16.
        if is_int8:
            _write_sparse_mqa_int8_cache(key, value, indexer_k, kv_tensor, indexer_tensor, slot_mapping, num_tokens)
        else:
            _write_sparse_mqa_cache(key, value, indexer_k, kv_tensor, indexer_tensor, slot_mapping, num_tokens)

        topk_result = torch_npu.npu_lightning_indexer(
            query=indexer_q,
            key=indexer_tensor,
            weights=indexer_weights,
            actual_seq_lengths_query=actual_query,
            actual_seq_lengths_key=seq_lens,
            block_table=block_table,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=self.topk_tokens,
            sparse_mode=3,
        )
        topk_indices = topk_result[0] if isinstance(topk_result, tuple) else topk_result

        query_pad = F.pad(query[:num_tokens], (0, 256))
        if is_int8:
            result = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
                query=query_pad,
                key=kv_tensor,
                value=kv_tensor,
                sparse_indices=topk_indices,
                scale_value=self.scale,
                sparse_block_size=1,
                block_table=block_table,
                actual_seq_lengths_query=actual_query,
                actual_seq_lengths_kv=seq_lens,
                layout_query="TND",
                layout_kv="PA_BSND",
                sparse_mode=3,
                attention_mode=2,
                key_quant_mode=2,
                value_quant_mode=2,
                quant_scale_repo_mode=1,
                tile_size=128,
                rope_head_dim=0,
                return_softmax_lse=False,
            )
        else:
            result = torch.ops._C_ascend.npu_sparse_flash_attention(
                query=query_pad,
                key=kv_tensor,
                value=kv_tensor,
                sparse_indices=topk_indices,
                scale_value=self.scale,
                sparse_block_size=1,
                block_table=block_table,
                actual_seq_lengths_query=actual_query,
                actual_seq_lengths_kv=seq_lens,
                query_rope=None,
                key_rope=None,
                layout_query="TND",
                layout_kv="PA_BSND",
                sparse_mode=3,
                attention_mode=2,
                return_softmax_lse=False,
            )
        if isinstance(result, tuple):
            result = result[0]
        # Query was [q(256) | 0(256)] over rows [K(256) | V(256)], so the
        # second output half is the weighted sum of V.
        output[:num_tokens].copy_(result[..., 256:512])
        if total_tokens > num_tokens:
            output[num_tokens:].fill_(0)
        return output


def _layer_quant_config(quant_config, prefix: str, shard_names: tuple[str, ...]):
    """Return ``quant_config`` only when this linear is described as quantized.

    A W8A8 ModelSlim checkpoint may quantize only the routed experts.  The
    packed ``qkv_proj`` lookup requires all fused shard keys to exist, so
    absent or FLOAT attention groups fall back to an unquantized layer.  A
    partially described or mixed group is rejected instead of being guessed.
    """
    return quant_config if resolve_w8a8_group(quant_config, prefix, shard_names) else None


class NanoSparseMQA(nn.Module):
    """Sparse MQA (DSA) attention layer for the Mistral 5 Nano preview."""

    def __init__(
        self,
        *,
        vllm_config,
        config,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None,
        has_indexer: bool,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        dim = config.head_dim
        quant_config = getattr(vllm_config, "quant_config", None)
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=_layer_quant_config(quant_config, prefix, ("wq", "wk", "wv")),
            prefix=f"{prefix}.qkv_proj",
        )
        kv_size = self.qkv_proj.num_kv_heads * dim
        self.sizes = (self.qkv_proj.num_heads * dim, kv_size, kv_size)
        self.indexer = (
            NanoIndexer(vllm_config=vllm_config, config=config, prefix=f"{prefix}.indexer") if has_indexer else None
        )
        self.attn = Attention(
            self.qkv_proj.num_heads,
            dim,
            dim**-0.5,
            num_kv_heads=self.qkv_proj.num_kv_heads,
            cache_config=vllm_config.cache_config,
            prefix=f"{prefix}.attn",
            attn_backend=AscendMistral5SparseMQABackend,
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * dim,
            config.hidden_size,
            bias=False,
            quant_config=_layer_quant_config(quant_config, prefix, ("o_proj",)),
            reduce_results=reduce_results,
            prefix=f"{prefix}.o_proj",
        )
        # ``topk_indices_buffer`` is part of the upstream constructor contract;
        # this implementation computes and consumes top-k inside one layer.
        del topk_indices_buffer

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        query, key, value = qkv.split(self.sizes, dim=-1)
        if self.indexer is not None:
            indexer_input = normed_hidden_states if normed_hidden_states is not None else hidden_states
            indexer_q, indexer_k, indexer_weights = self.indexer.project(indexer_input)
            self.attn.impl._pending_indexer = (indexer_q, indexer_k, indexer_weights)
        else:
            self.attn.impl._pending_indexer = None
        attn_output = self.attn(query, key, value)
        output, _ = self.o_proj(attn_output)
        return output
