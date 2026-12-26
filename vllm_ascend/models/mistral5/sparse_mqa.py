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

import torch
import torch.nn.functional as F
import torch_npu
from torch import nn
from vllm.forward_context import get_forward_context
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

from .config import quant_prefix_for_description

_MQA_HEAD_DIM = 256
_INDEXER_HEAD_DIM = 128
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

    def project(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    """Paged cache holding ``[K(256) | V(256) | indexer_K(128)]`` rows."""

    @property
    def state_content_size_bytes(self) -> int:
        return (
            self.head_size + self.head_size_v + _INDEXER_HEAD_DIM
        ) * get_dtype_size(self.dtype)

    def get_packed_cache_layout(
        self, kernel_block_size: int
    ) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
        kv_row = self.head_size + self.head_size_v
        rv = (kernel_block_size, self.num_kv_heads, kv_row)
        ik = (kernel_block_size, self.num_kv_heads, _INDEXER_HEAD_DIM)
        return ((rv, ik), (self.dtype, self.dtype))


class AscendMistral5SparseMQABackend(AscendAttentionBackend):
    """Dense-MQA cache backend that runs the token-level sparse kernels."""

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
        if (
            query_start_loc is None
            or seq_lens is None
            or block_tables is None
            or slot_mapping is None
        ):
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
        actual_query = (
            query_start_loc[1 : num_reqs + 1].to(torch.int32).contiguous()
        )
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

        metadata = self._unpack_metadata(
            attn_metadata, num_tokens, device=query.device
        )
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
            kv_tensor = cache[..., :512]
            indexer_tensor = cache[..., 512:640]
        if kv_tensor is None or kv_tensor.numel() == 0:
            raise RuntimeError("Mistral 5 sparse MQA cache is not bound")
        if key is None or value is None:
            raise RuntimeError("Mistral 5 sparse MQA requires key and value inputs")
        key = key[:num_tokens]
        value = value[:num_tokens]

        if pending is None:
            raise RuntimeError("Mistral 5 sparse MQA requires indexer projections")
        indexer_q, indexer_k, indexer_weights = pending
        if indexer_q.shape[0] < num_tokens:
            raise RuntimeError(
                f"Indexer produced {indexer_q.shape[0]} query rows, need {num_tokens}"
            )
        indexer_q = indexer_q[:num_tokens]
        indexer_k = indexer_k[:num_tokens]
        indexer_weights = indexer_weights[:num_tokens]

        # Store K/V and the indexer key in the same paged block table.
        _write_sparse_mqa_cache(
            key, value, indexer_k, kv_tensor, indexer_tensor, slot_mapping, num_tokens
        )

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
    absent attention entries must be treated as an unquantized layer instead
    of passing the config down.
    """
    if quant_config is None:
        return None
    description = getattr(quant_config, "quant_description", None)
    if not isinstance(description, dict):
        return quant_config
    prefix = quant_prefix_for_description(prefix)
    for shard in shard_names:
        key = f"{prefix}.{shard}.weight"
        if description.get(key) not in (None, "FLOAT"):
            return quant_config
    return None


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
            NanoIndexer(vllm_config=vllm_config, config=config, prefix=f"{prefix}.indexer")
            if has_indexer
            else None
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
            indexer_input = (
                normed_hidden_states
                if normed_hidden_states is not None
                else hidden_states
            )
            indexer_q, indexer_k, indexer_weights = self.indexer.project(indexer_input)
            self.attn.impl._pending_indexer = (indexer_q, indexer_k, indexer_weights)
        else:
            self.attn.impl._pending_indexer = None
        attn_output = self.attn(query, key, value)
        output, _ = self.o_proj(attn_output)
        return output
