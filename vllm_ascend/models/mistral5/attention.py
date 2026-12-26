# SPDX-License-Identifier: Apache-2.0
from copy import copy
from dataclasses import replace
from itertools import accumulate

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.models.mistral.mistral5.nvidia.gdp import (  # type: ignore[import-not-found]
    MistralGDPAttention,
    _expand_householder_updates,
)

from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule

from .gdp_metadata import NanoGDPBackend
from .ops import (
    batch_causal_conv,
    gdp_decode,
    gdp_decode_cache,
    gdp_decode_conv,
    gdp_gates,
    gdp_spec_cache,
    read_decode_states,
    write_decode_states,
)


class NanoGDP(MistralGDPAttention):
    def get_attn_backend(self):
        return NanoGDPBackend

    def _register_jit_warmup(self, vllm_config):
        # The upstream warmup targets the CUDA layer-norm kernel.
        return

    def get_kv_cache_spec(self, vllm_config):
        from vllm.model_executor.layers.mamba.mamba_utils import create_conv_temporal_state_spec

        # GDP has three K and V updates per Q. Standard GDN assumes Q and K are equal.
        spec = MambaBase.get_kv_cache_spec(self, vllm_config)
        return create_conv_temporal_state_spec(
            spec, {"q": self.q_dim // self.tp_size, "k": self.k_dim // self.tp_size, "v": self.v_dim // self.tp_size}
        )

    def _prefill(self, q, k, v, decay, beta, initial_state, step_offsets, step_chunks):
        q, k, v, decay, beta = _expand_householder_updates(q, k, v, decay, beta)
        # The arch22 chunk_fwd_o_vllm scheduler uses V // 128 tiles, so V=64 schedules no work.
        # Extra value channels evolve independently. Keep cache storage at V=64.
        value_dim = v.size(-1)
        if value_dim == 64 and k.size(-1) == 128:
            v = torch.nn.functional.pad(v, (0, 64))
            initial_state = torch.nn.functional.pad(initial_state, (0, 0, 0, 64))
        output, state = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=decay,
            beta=beta,
            initial_state=initial_state.transpose(-1, -2).contiguous(),
            output_final_state=True,
            cu_seqlens=step_offsets,
            prebuilt_meta=step_chunks,
            use_qk_l2norm_in_kernel=True,
        )
        output = output[0, self.num_householder - 1 :: self.num_householder, :, :value_dim]
        return output, state[..., :value_dim].transpose(-1, -2)

    def _profile_prefill(self, hidden_states):
        # The memory profile has no bound cache or request metadata. Use the
        # full token budget and scratch state for a batch of synthetic prefills.
        num_tokens = hidden_states.size(0)
        num_reqs = min(num_tokens, self.vllm_config.scheduler_config.max_num_seqs)
        lengths = [num_tokens]
        if num_reqs > 1:
            longest = min(self.vllm_config.model_config.max_model_len, num_tokens - num_reqs + 1)
            lengths[0] = longest
            length, extra = divmod(num_tokens - longest, num_reqs - 1)
            lengths.extend(length + (i < extra) for i in range(num_reqs - 1))
        offsets = tuple(accumulate(lengths, initial=0))
        steps_cpu = torch.tensor(offsets, device="cpu", dtype=torch.int32) * self.num_householder
        step_chunks = _build_non_spec_chunked_prefill_metadata(self, steps_cpu, hidden_states.device)
        step_offsets = steps_cpu.to(hidden_states.device)
        mixed, gate, decay, beta = self._project(hidden_states)
        weight = self.conv1d.weight
        conv_dtype, state_dtype = self.get_state_dtype()
        history = mixed.new_zeros((num_reqs, mixed.size(1), weight.size(1) - 1), dtype=conv_dtype)
        state = mixed.new_zeros((num_reqs, self.local_v_heads, self.head_v_dim, self.head_k_dim), dtype=state_dtype)
        q, k, v = self._split_qkv(batch_causal_conv(mixed, history, weight, 0, offsets))
        output, _ = self._prefill(q, k, v, decay, beta, state, step_offsets, step_chunks)
        output, _ = self.o_proj(self.o_norm(output.flatten(1), gate))
        return output

    def _project(self, hidden_states, qkv_gate_input=None):
        fused = None
        fused_getter = getattr(self, "_fused_proj_weight_or_none", None)
        if qkv_gate_input is None and fused_getter is not None:
            fused = fused_getter()
        if fused is not None:
            combined = torch.nn.functional.linear(hidden_states, fused)
            projected, decay_beta = combined.split(
                (self.wqkv_gate.weight.size(0), self.w_decay_beta.weight.size(0)), dim=-1
            )
        else:
            projected, _ = self.wqkv_gate(hidden_states if qkv_gate_input is None else qkv_gate_input)
            decay_beta, _ = self.w_decay_beta(hidden_states)
        mixed, gate = projected.split(
            [(self.q_dim + self.k_dim + self.v_dim) // self.tp_size, self.output_dim // self.tp_size], dim=-1
        )
        decay, beta = gdp_gates(
            decay_beta,
            self.A_log,
            self.dt_bias,
            self.local_v_heads,
            self.num_householder,
            self.decay_lower_bound,
        )
        return mixed, gate, decay, beta

    def _prepare_fused_proj_weight(self):
        self._fused_proj_weight = None
        wq = getattr(self.wqkv_gate, "weight", None)
        wd = getattr(self.w_decay_beta, "weight", None)
        if (
            isinstance(wq, torch.Tensor)
            and isinstance(wd, torch.Tensor)
            and wq.dtype == torch.bfloat16
            and wd.dtype == torch.bfloat16
            and wq.ndim == 2
            and wd.ndim == 2
            and wq.size(1) == wd.size(1)
            and wq.is_contiguous()
            and wd.is_contiguous()
            and getattr(self.wqkv_gate, "bias", None) is None
            and getattr(self.w_decay_beta, "bias", None) is None
        ):
            self._fused_proj_weight = torch.cat((wq.detach(), wd.detach()), dim=0).contiguous()

    def _fused_proj_weight_or_none(self):
        fused = getattr(self, "_fused_proj_weight", None)
        wq = self.wqkv_gate.weight
        wd = self.w_decay_beta.weight
        if (
            fused is None
            or fused.device != wq.device
            or fused.dtype != wq.dtype
            or fused.shape != (wq.size(0) + wd.size(0), wq.size(1))
        ):
            self._prepare_fused_proj_weight()
            fused = getattr(self, "_fused_proj_weight", None)
            if fused is not None and fused.device != wq.device:
                self._fused_proj_weight = fused.to(wq.device)
                fused = self._fused_proj_weight
        return fused

    def _prepare_decode_conv_weight(self):
        self._conv_weight_t = self.conv1d.weight.detach().t().contiguous()

    def _decode_conv_weight(self):
        weight = self.conv1d.weight
        weight_t = getattr(self, "_conv_weight_t", None)
        if (
            weight_t is None
            or weight_t.device != weight.device
            or weight_t.dtype != weight.dtype
            or weight_t.shape != (weight.size(1), weight.size(0))
        ):
            self._prepare_decode_conv_weight()
            weight_t = self._conv_weight_t
        return weight_t

    def forward(self, positions, hidden_states, *, qkv_gate_input=None):
        metadata = self._metadata()
        if metadata is None:
            if get_forward_context().attn_metadata is not None:
                raise RuntimeError(f"Missing GDP attention metadata for {self.prefix}")
            return self._profile_prefill(hidden_states) if hidden_states.size(0) else torch.zeros_like(hidden_states)

        num_spec_decodes = getattr(metadata, "num_spec_decodes", 0)
        if num_spec_decodes:
            if metadata.num_decodes or metadata.num_prefills:
                return self._forward_mixed_spec(metadata, positions, hidden_states, qkv_gate_input)
            return self._forward_spec(metadata, hidden_states, qkv_gate_input)
        return self._forward_non_spec(metadata, positions, hidden_states, qkv_gate_input)

    def _forward_mixed_spec(self, metadata, positions, hidden_states, qkv_gate_input):
        spec_idx = getattr(metadata, "spec_token_indx", None)
        non_spec_idx = getattr(metadata, "non_spec_token_indx", None)
        if spec_idx is None or non_spec_idx is None:
            raise NotImplementedError("Nano GDP mixed speculative batch is missing token indices")
        spec_idx = spec_idx.to(device=hidden_states.device, dtype=torch.long)
        non_spec_idx = non_spec_idx.to(device=hidden_states.device, dtype=torch.long)
        output = torch.zeros_like(hidden_states)
        if spec_idx.numel():
            spec_meta = copy(metadata)
            spec_meta.num_actual_tokens = int(spec_idx.numel())
            spec_hidden = hidden_states.index_select(0, spec_idx)
            spec_qkv = qkv_gate_input.index_select(0, spec_idx) if qkv_gate_input is not None else None
            output.index_copy_(0, spec_idx, self._forward_spec(spec_meta, spec_hidden, spec_qkv))
        if non_spec_idx.numel():
            non_spec_meta = copy(metadata)
            non_spec_meta.num_spec_decodes = 0
            non_spec_meta.num_actual_tokens = int(non_spec_idx.numel())
            non_spec_hidden = hidden_states.index_select(0, non_spec_idx)
            non_spec_qkv = qkv_gate_input.index_select(0, non_spec_idx) if qkv_gate_input is not None else None
            non_spec_positions = positions.index_select(0, non_spec_idx) if positions is not None else positions
            output.index_copy_(
                0,
                non_spec_idx,
                self._forward_non_spec(non_spec_meta, non_spec_positions, non_spec_hidden, non_spec_qkv),
            )
        return output

    def _forward_non_spec(self, metadata, positions, hidden_states, qkv_gate_input):
        num_decodes = metadata.num_decodes
        if metadata.num_decode_tokens != num_decodes:
            raise ValueError("Nano GDP expects one token per decode request")
        if not metadata.num_actual_tokens:
            return torch.zeros_like(hidden_states)
        offsets = metadata.non_spec_query_start_loc
        slots = metadata.non_spec_state_indices_tensor[: offsets.numel() - 1].long()
        num_tokens = metadata.num_actual_tokens
        if qkv_gate_input is not None:
            qkv_gate_input = qkv_gate_input[:num_tokens]
        mixed, gate, decay, beta = self._project(hidden_states[:num_tokens], qkv_gate_input)

        conv_cache, weight = self._conv_state_and_weight()
        conv_cache = conv_cache[..., :3]
        state_cache = self.kv_cache[1]
        prefill = metadata.non_spec_prefill_metadata
        if num_decodes == num_tokens and conv_cache.size(2) == 3 and weight.size(1) == 4:
            # Pure decode: keep the conv/state caches on device and update
            # them in place in two fused Triton kernels.  The generic path
            # below packs, transposes and masks full request rows for the
            # mixed prefill case.
            filtered = torch.empty_like(mixed)
            decode_weight = getattr(self, "_decode_conv_weight", None)
            weight_t = decode_weight() if decode_weight is not None else weight.t().contiguous()
            gdp_decode_conv(
                conv_cache,
                mixed,
                weight_t,
                filtered,
                slots,
                positions,
                offsets,
            )
            q, k, v = self._split_qkv(filtered)
            output = gdp_decode_cache(q, k, v, decay, beta, state_cache, slots, positions, offsets)
            output, _ = self.o_proj(self.o_norm(output.flatten(1), gate))
            padding = hidden_states.size(0) - num_tokens
            if padding:
                output = torch.nn.functional.pad(output, (0, 0, 0, padding))
            return output

        short_plan = getattr(prefill, "short_plan", None) if prefill is not None else None
        if (
            num_decodes == 0
            and metadata.num_prefills > 0
            and getattr(metadata, "num_spec_decodes", 0) == 0
            and short_plan is not None
            and conv_cache.size(2) == 3
            and weight.size(1) == 4
        ):
            # Short prefills avoid padding every sequence to the chunked GDP
            # kernel's block size; replay their tokens through the fused decode
            # kernels while keeping the request states resident in the cache.
            num_steps, step_tokens, step_slots, step_out_rows, step_offsets = short_plan
            decode_weight = getattr(self, "_decode_conv_weight", None)
            weight_t = decode_weight() if decode_weight is not None else weight.t().contiguous()
            num_requests = step_slots.size(1)
            raw_out = torch.empty(
                (num_tokens + num_requests, self.local_v_heads, self.head_v_dim),
                dtype=mixed.dtype,
                device=mixed.device,
            )
            positions_view = positions[:num_tokens]
            for step in range(num_steps):
                tokens_t = step_tokens[step]
                slots_t = step_slots[step]
                out_rows_t = step_out_rows[step]
                positions_t = positions_view.index_select(0, tokens_t)
                mixed_t = mixed.index_select(0, tokens_t)
                decay_t = decay.index_select(0, tokens_t)
                beta_t = beta.index_select(0, tokens_t)
                filtered_t = torch.empty_like(mixed_t)
                gdp_decode_conv(
                    conv_cache,
                    mixed_t,
                    weight_t,
                    filtered_t,
                    slots_t,
                    positions_t,
                    step_offsets,
                )
                q, k, v = self._split_qkv(filtered_t)
                gdp_decode_cache(
                    q,
                    k,
                    v,
                    decay_t,
                    beta_t,
                    state_cache,
                    slots_t,
                    positions_t,
                    step_offsets,
                    out=raw_out,
                    out_rows=out_rows_t,
                )
            output = raw_out[:num_tokens]
            output, _ = self.o_proj(self.o_norm(output.flatten(1), gate))
            padding = hidden_states.size(0) - num_tokens
            if padding:
                output = torch.nn.functional.pad(output, (0, 0, 0, padding))
            return output

        history, state = read_decode_states(conv_cache, state_cache, slots, offsets)
        # Recycled slots can contain a previous request, even for one-token prompts.
        fresh = positions.index_select(0, offsets[:-1].long()) == 0
        history.masked_fill_(fresh[:, None, None], 0)
        state.masked_fill_(fresh[:, None, None, None], 0)

        boundaries = prefill.chunk.cu_seqlens_host if metadata.num_prefills else ()
        filtered = batch_causal_conv(mixed, history, weight, num_decodes, boundaries)
        q, k, v = self._split_qkv(filtered)
        output = v.new_empty(num_tokens, self.local_v_heads, self.head_v_dim)
        if num_decodes:
            rows = slice(0, num_decodes)
            output[rows], state[rows] = gdp_decode(q[rows], k[rows], v[rows], decay[rows], beta[rows], state[rows])
        if metadata.num_prefills:
            rows = slice(num_decodes, None)
            output[rows], state[rows] = self._prefill(
                q[rows],
                k[rows],
                v[rows],
                decay[rows],
                beta[rows],
                state[rows],
                prefill.step_offsets,
                prefill.step_chunks,
            )
        # Use the row-strided Triton pack/store kernels in eager and graph mode.
        write_decode_states(conv_cache, state_cache, history, state, slots, offsets)
        output, _ = self.o_proj(self.o_norm(output.flatten(1), gate))
        padding = hidden_states.size(0) - num_tokens
        if padding:
            output = torch.nn.functional.pad(output, (0, 0, 0, padding))
        return output

    def _forward_spec(self, metadata, hidden_states, qkv_gate_input):
        from fla_npu.ops.ascendc import causal_conv1d_update

        num_tokens = metadata.num_actual_tokens
        if not num_tokens:
            return torch.zeros_like(hidden_states)
        if qkv_gate_input is not None:
            qkv_gate_input = qkv_gate_input[:num_tokens]
        mixed, gate, decay, beta = self._project(hidden_states[:num_tokens], qkv_gate_input)

        conv_cache, _ = self._conv_state_and_weight()
        raw_conv_cache = conv_cache.transpose(1, 2)
        state_cache = self.kv_cache[1]
        num_windows = metadata.num_spec_decodes
        state_indices = metadata.spec_state_indices_tensor[:num_windows].contiguous()
        query_start_loc = metadata.spec_query_start_loc[: num_windows + 1].contiguous()
        accepted = metadata.num_accepted_tokens[:num_windows].contiguous()
        weight_t = self._decode_conv_weight()
        conv_out = torch.empty_like(mixed)
        conv_out = causal_conv1d_update(
            mixed,
            raw_conv_cache,
            weight_t,
            None,
            "silu",
            conv_state_indices=state_indices[:, 0].to(torch.int32).contiguous(),
            num_accepted_tokens=accepted.to(torch.int32).contiguous(),
            query_start_loc=query_start_loc.to(torch.int32).contiguous(),
            max_query_len=state_indices.size(1),
            null_block_id=0,
            validate_data=False,
            out=conv_out,
        )
        q, k, v = self._split_qkv(conv_out)
        raw_out = torch.empty(
            (num_tokens, self.local_v_heads, self.head_v_dim),
            dtype=mixed.dtype,
            device=mixed.device,
        )
        gdp_spec_cache(
            q,
            k,
            v,
            decay,
            beta,
            state_cache,
            state_indices,
            query_start_loc,
            accepted,
            out=raw_out,
        )
        output, _ = self.o_proj(self.o_norm(raw_out.flatten(1), gate))
        padding = hidden_states.size(0) - num_tokens
        if padding:
            output = torch.nn.functional.pad(output, (0, 0, 0, padding))
        return output


class NanoMQA(nn.Module):
    """Within the indexer's top-k budget every causal key is visible."""

    indexer = None

    def __init__(self, *, vllm_config, config, prefix, topk_indices_buffer, has_indexer, reduce_results):
        super().__init__()
        dim = config.head_dim
        cache_config = vllm_config.cache_config
        if getattr(cache_config, "cache_dtype", "auto") == "int8":
            # The MTP draft is a plain dense MQA layer without the C8 sparse
            # path; keep its cache in BF16 while the target DSA layers run C8.
            cache_config = replace(cache_config, cache_dtype="bfloat16")
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            prefix=f"{prefix}.qkv_proj",
        )
        kv_size = self.qkv_proj.num_kv_heads * dim
        self.sizes = (self.qkv_proj.num_heads * dim, kv_size, kv_size)
        self.attn = Attention(
            self.qkv_proj.num_heads,
            dim,
            dim**-0.5,
            num_kv_heads=self.qkv_proj.num_kv_heads,
            cache_config=cache_config,
            prefix=f"{prefix}.attn",
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * dim,
            config.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            prefix=f"{prefix}.o_proj",
        )

    def forward(self, hidden_states, *, normed_hidden_states=None):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split(self.sizes, dim=-1)
        attn_out = self.attn(q, k, v)
        output, _ = self.o_proj(attn_out)
        return output
