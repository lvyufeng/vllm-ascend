# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

import torch

from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNAttentionBackend,
    AscendGDNAttentionMetadataBuilder,
    GDNChunkedPrefillMetadata,
    GDNPrefillMetadata,
    _build_non_spec_chunked_prefill_metadata,
)

_SHORT_PREFILL_MAX_STEPS = 8


@dataclass
class NanoGDPPrefillMetadata(GDNPrefillMetadata):
    """Convolution uses the original token offsets. GDP runs multiple steps per token."""

    step_offsets: torch.Tensor
    step_chunks: GDNChunkedPrefillMetadata | None = None
    short_plan: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None


class NanoGDPMetadataBuilder(AscendGDNAttentionMetadataBuilder):
    # Only the expanded recurrence needs device chunk tables.
    build_device_chunk_metadata = False

    def _attach_non_spec_prefill_metadata(self, attn_metadata, chunk_metadata, non_spec_cache_indices):
        super()._attach_non_spec_prefill_metadata(attn_metadata, chunk_metadata, non_spec_cache_indices)
        prefill = attn_metadata.non_spec_prefill_metadata
        if prefill is None:
            return attn_metadata

        steps = self.vllm_config.model_config.hf_text_config.linear_num_householder
        offsets = torch.tensor(prefill.chunk.cu_seqlens_host, device="cpu", dtype=torch.int32) * steps
        step_offsets = attn_metadata.prefill_query_start_loc * steps
        short_plan = None
        if (
            getattr(attn_metadata, "num_decodes", 1) == 0
            and getattr(attn_metadata, "num_prefills", 0) > 0
            and getattr(attn_metadata, "num_spec_decodes", 0) == 0
        ):
            cu_seqlens = list(prefill.chunk.cu_seqlens_host)
            lengths = [cu_seqlens[i + 1] - cu_seqlens[i] for i in range(len(cu_seqlens) - 1)]
            num_rows = len(lengths)
            query_start_loc = getattr(attn_metadata, "non_spec_query_start_loc", None)
            cache_indices = getattr(attn_metadata, "non_spec_state_indices_tensor", None)
            num_actual_tokens = getattr(attn_metadata, "num_actual_tokens", None)
            max_len = max(lengths) if lengths else 0
            if (
                1 <= max_len <= _SHORT_PREFILL_MAX_STEPS
                and num_rows == getattr(attn_metadata, "num_prefills", -1)
                and query_start_loc is not None
                and query_start_loc.numel() == num_rows + 1
                and cache_indices is not None
                and cache_indices.numel() >= num_rows
                and num_actual_tokens is not None
                and int(cu_seqlens[-1]) == num_actual_tokens
            ):
                device = query_start_loc.device
                steps_t = torch.arange(max_len, device=device, dtype=torch.int64).unsqueeze(1)
                starts = query_start_loc[:-1].to(torch.int64)
                lengths_t = (query_start_loc[1:] - query_start_loc[:-1]).to(torch.int64).unsqueeze(0)
                active = steps_t < lengths_t
                tokens = torch.where(
                    active,
                    starts.unsqueeze(0) + steps_t,
                    torch.zeros_like(starts).unsqueeze(0),
                )
                slots_t = cache_indices[:num_rows].to(torch.int64).unsqueeze(0)
                if slots_t.ndim == 2:
                    step_slots = torch.where(active, slots_t, torch.full_like(slots_t, -1))
                    row_ids = torch.arange(num_rows, device=device, dtype=torch.int64).unsqueeze(0)
                    out_rows = torch.where(
                        active,
                        tokens,
                        row_ids + num_actual_tokens,
                    )
                    step_offsets_t = torch.arange(num_rows + 1, device=device, dtype=torch.int32)
                    short_plan = (max_len, tokens, step_slots, out_rows, step_offsets_t)
        step_chunks = None
        if short_plan is None:
            step_chunks = _build_non_spec_chunked_prefill_metadata(self, offsets, step_offsets.device)
        attn_metadata.non_spec_prefill_metadata = NanoGDPPrefillMetadata(
            causal_conv1d=prefill.causal_conv1d,
            chunk=prefill.chunk,
            step_offsets=step_offsets,
            step_chunks=step_chunks,
            short_plan=short_plan,
        )
        return attn_metadata


class NanoGDPBackend(AscendGDNAttentionBackend):
    @staticmethod
    def get_builder_cls():
        return NanoGDPMetadataBuilder
