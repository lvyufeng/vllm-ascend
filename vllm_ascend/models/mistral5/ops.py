# SPDX-License-Identifier: Apache-2.0
"""Tensor operations for the Nano BF16 reference path."""

import torch
import torch.nn.functional as F
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequantize_mxfp4_e8m0
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

from vllm_ascend.ops.triton.kda.conv_state import copy_conv_state


def routed_clamped_relu2(x, limit):
    # Match vLLM's CLAMPED_RELU2_NO_MUL rounding point for routed experts.
    clamped = (limit * torch.tanh(x.float() / limit)).to(x.dtype)
    return F.relu(clamped).square()


def causal_conv(x, history, weight):
    """Filter real tokens before expanding the Householder steps."""
    inputs = torch.cat((history.T, x))
    width = weight.size(1)
    windows = inputs.unfold(0, width, 1)
    output = (windows.float() * weight.float()).sum(-1)
    return F.silu(output).to(x.dtype), inputs[1 - width :].T


def batch_causal_conv(x, history, weight, num_decodes, prefill_offsets):
    """Update raw token history. Prefill offsets are relative to the prefill suffix."""
    output = torch.empty_like(x)
    if num_decodes:
        inputs = torch.cat((history[:num_decodes], x[:num_decodes, :, None]), dim=-1)
        values = (inputs.float() * weight.float()).sum(-1)
        output[:num_decodes] = F.silu(values)
        history[:num_decodes].copy_(inputs[..., 1:])
    for row, (start, end) in enumerate(zip(prefill_offsets, prefill_offsets[1:]), start=num_decodes):
        span = slice(num_decodes + start, num_decodes + end)
        values, tail = causal_conv(x[span], history[row], weight)
        output[span] = values
        history[row].copy_(tail)
    return output


def _gdp_decode_ref(q, k, v, log_decay, beta, state):
    """Reference implementation used off NPU and for kernel validation."""
    def normalize(x):
        x = x.float()
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

    state = state * log_decay.exp()[..., None, None]
    for step in range(k.size(2)):
        key = normalize(k[:, :, step])
        prediction = (state * key.unsqueeze(-2)).sum(-1)
        error = (v[:, :, step].float() - prediction) * beta[:, :, step, None]
        state = state + error.unsqueeze(-1) * key.unsqueeze(-2)
    output = (state * normalize(q).unsqueeze(-2)).sum(-1) * (q.size(-1) ** -0.5)
    return output.to(q.dtype), state


@triton.jit
def _gdp_decode_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    state_ptr,
    out_ptr,
    out_state_ptr,
    stride_qr,
    stride_qh,
    stride_kr,
    stride_kh,
    stride_ks,
    stride_vr,
    stride_vh,
    stride_vs,
    stride_gr,
    stride_gh,
    stride_br,
    stride_bh,
    stride_bs,
    stride_sr,
    stride_sh,
    stride_sv,
    stride_osr,
    stride_osh,
    stride_osv,
    stride_or,
    stride_oh,
    scale,
    HEADS: tl.constexpr,
    HOUSEHOLDER: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    num_v_tiles = tl.cdiv(V, BV)
    pid = tl.program_id(0)
    pid_v = pid % num_v_tiles
    pid_rh = pid // num_v_tiles
    r = pid_rh // HEADS
    h = pid_rh % HEADS
    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_k = offs_k < K
    mask_v = offs_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    state_ptrs = state_ptr + r * stride_sr + h * stride_sh + offs_v[:, None] * stride_sv + offs_k[None, :]
    g = tl.load(g_ptr + r * stride_gr + h * stride_gh).to(tl.float32)
    b_h = tl.load(state_ptrs, mask=mask_h, other=0.0).to(tl.float32) * tl.exp(g)
    k_ptrs = k_ptr + r * stride_kr + h * stride_kh + offs_k
    v_ptrs = v_ptr + r * stride_vr + h * stride_vh + offs_v
    beta_ptrs = beta_ptr + r * stride_br + h * stride_bh
    for step in tl.static_range(HOUSEHOLDER):
        b_k = tl.load(k_ptrs + step * stride_ks, mask=mask_k, other=0.0).to(tl.float32)
        b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, axis=0) + 1e-6)
        b_v = tl.load(v_ptrs + step * stride_vs, mask=mask_v, other=0.0).to(tl.float32)
        b_beta = tl.load(beta_ptrs + step * stride_bs).to(tl.float32)
        prediction = tl.sum(b_h * b_k[None, :], axis=1)
        b_v = (b_v - prediction) * b_beta
        b_h = b_h + b_v[:, None] * b_k[None, :]

    b_q = tl.load(q_ptr + r * stride_qr + h * stride_qh + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q, axis=0) + 1e-6)
    b_o = tl.sum(b_h * b_q[None, :], axis=1) * scale
    tl.store(out_ptr + r * stride_or + h * stride_oh + offs_v, b_o.to(out_ptr.dtype.element_ty), mask=mask_v)
    ostate_ptrs = (
        out_state_ptr + r * stride_osr + h * stride_osh + offs_v[:, None] * stride_osv + offs_k[None, :]
    )
    tl.store(ostate_ptrs, b_h.to(out_state_ptr.dtype.element_ty), mask=mask_h)


def gdp_decode(q, k, v, log_decay, beta, state):
    """One token per request. State is [requests, heads, value_dim, key_dim]."""
    if q.device.type != "npu":
        return _gdp_decode_ref(q, k, v, log_decay, beta, state)
    q = q.contiguous() if q.stride(-1) != 1 else q
    k = k.contiguous() if k.stride(-1) != 1 else k
    v = v.contiguous() if v.stride(-1) != 1 else v
    log_decay = log_decay.contiguous()
    beta = beta.contiguous()
    state = state.contiguous()
    requests, heads, _, key_dim = q.size(0), q.size(1), k.size(2), q.size(-1)
    value_dim = v.size(-1)
    out = torch.empty((requests, heads, value_dim), dtype=q.dtype, device=q.device)
    out_state = torch.empty_like(state)
    BK = triton.next_power_of_2(key_dim)
    BV = min(64, triton.next_power_of_2(value_dim))
    grid = (requests * heads * triton.cdiv(value_dim, BV),)
    _gdp_decode_kernel[grid](
        q,
        k,
        v,
        log_decay,
        beta,
        state,
        out,
        out_state,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        log_decay.stride(0),
        log_decay.stride(1),
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        state.stride(0),
        state.stride(1),
        state.stride(2),
        out_state.stride(0),
        out_state.stride(1),
        out_state.stride(2),
        out.stride(0),
        out.stride(1),
        key_dim**-0.5,
        HEADS=heads,
        HOUSEHOLDER=k.size(2),
        K=key_dim,
        V=value_dim,
        BK=BK,
        BV=BV,
    )
    return out, out_state


def write_decode_states(conv_cache, state_cache, history, state, slots, offsets):
    """Skip zero-length graph rows and the null blocks used during capture."""
    destinations = slots.masked_fill(slots == NULL_BLOCK_ID, PAD_SLOT_ID)
    # The kernel copies [request, row, channel] tiles into strided cache pages.
    # Writeback only reads the request rows and ignores packed_indices.
    copy_conv_state(
        conv_cache.transpose(1, 2), history.transpose(1, 2).contiguous(), destinations, offsets, slots, write_back=True
    )
    copy_conv_state(
        state_cache.view(*state_cache.shape[:2], -1), state.flatten(2), destinations, offsets, slots, write_back=True
    )


def read_decode_states(conv_cache, state_cache, slots, offsets):
    """Pack decode-only request rows without strided index_select/index_copy_.

    ``index_select(0, slots)`` on the paged Mamba state cache expands to an
    ``AsStrided`` kernel that copies far more than the active rows, and the
    matching ``index_copy_`` writeback even falls back to AI CPU on Ascend.
    Reuse the row-strided pack kernel instead, mirroring write_decode_states.
    """
    requests = slots.numel()
    if requests == 0:
        return (
            conv_cache.new_empty((0, conv_cache.size(1), conv_cache.size(2))),
            state_cache.new_empty((0, *state_cache.shape[1:])),
        )
    conv_cache_t = conv_cache.transpose(1, 2)
    packed_conv = torch.empty(
        (requests, conv_cache_t.size(1), conv_cache_t.size(2)),
        dtype=conv_cache.dtype,
        device=conv_cache.device,
    )
    state_cache_view = state_cache.view(*state_cache.shape[:2], -1)
    packed_state = torch.empty(
        (requests, state_cache_view.size(1), state_cache_view.size(2)),
        dtype=state_cache.dtype,
        device=state_cache.device,
    )
    packed_indices = torch.empty(requests, dtype=torch.int32, device=slots.device)
    copy_conv_state(conv_cache_t, packed_conv, slots, offsets, packed_indices, write_back=False)
    copy_conv_state(state_cache_view, packed_state, slots, offsets, packed_indices, write_back=False)
    return packed_conv.transpose(1, 2), packed_state.view(requests, *state_cache.shape[1:])


def copy_expert_shard(tensor, projection, rank, tp_size):
    """Keep only this rank's packed rows (W1) or MX groups (W2)."""
    if projection not in ("w1", "w2"):
        raise ValueError(f"Unexpected Nano expert projection {projection}")
    if tensor.ndim != 2 or tensor.dtype != torch.uint8:
        raise ValueError("Expected a packed MXFP4 weight or E8M0 scale matrix")
    dim = 0 if projection == "w1" else 1
    if tensor.size(dim) % tp_size:
        raise ValueError("TP split crosses an MXFP4 scale group")
    # The checkpoint iterator may reuse its buffer before the matching tensor arrives.
    return tensor.chunk(tp_size, dim)[rank].to("cpu", copy=True, memory_format=torch.contiguous_format)


def dequantize_expert_shard(weight, scale):
    """Each E8M0 scale covers 16 packed bytes. GMM consumes [K, N]."""
    if weight.shape != (scale.size(0), scale.size(1) * 16):
        raise ValueError("Invalid MXFP4 weight/scale geometry")
    return dequantize_mxfp4_e8m0(weight, scale, torch.bfloat16).T


def route_tokens(x, ids, num_experts):
    """Sort token/expert pairs into contiguous groups for both grouped matmuls."""
    top_k = ids.size(1)
    if x.size(0) == 1 and x.device.type == "npu" and ids.device.type == "npu":
        return _route_single_token(x, ids, num_experts, top_k)
    # Upstream marks padding with -1 and zero routing weights. Give those
    # rows a valid group so that the scatter and inverse permutation stay total.
    ids = ids.flatten().long().clamp_min(0)
    order = ids.argsort()
    counts = torch.zeros(num_experts, device=x.device, dtype=torch.int32)
    counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
    return x.index_select(0, order // top_k), order, counts.cumsum(0, dtype=torch.int64)


@triton.jit
def _route_single_token_kernel(
    ids_ptr,
    order_ptr,
    ends_ptr,
    TOPK: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    K_BLOCK: tl.constexpr,
    E_BLOCK: tl.constexpr,
):
    offs_k = tl.arange(0, K_BLOCK)
    mask_k = offs_k < TOPK
    ids = tl.load(ids_ptr + offs_k, mask=mask_k, other=0).to(tl.int32)
    ids = tl.maximum(ids, 0)
    rank = tl.zeros([K_BLOCK], dtype=tl.int32)
    for j in tl.static_range(TOPK):
        other = tl.load(ids_ptr + j).to(tl.int32)
        other = tl.maximum(other, 0)
        rank += (((other < ids) | ((other == ids) & (j < offs_k))) & mask_k).to(tl.int32)
    for pos in tl.static_range(TOPK):
        value = tl.sum(tl.where(mask_k & (rank == pos), offs_k, 0), axis=0)
        tl.store(order_ptr + pos, value.to(tl.int64))
    offs_e = tl.arange(0, E_BLOCK)
    counts = tl.zeros([E_BLOCK], dtype=tl.int32)
    for j in tl.static_range(TOPK):
        other = tl.load(ids_ptr + j).to(tl.int32)
        other = tl.maximum(other, 0)
        counts += (offs_e == other).to(tl.int32)
    ends = tl.cumsum(counts, axis=0)
    tl.store(ends_ptr + offs_e, ends.to(tl.int64), mask=offs_e < NUM_EXPERTS)


def _route_single_token(x, ids, num_experts, top_k):
    ids = ids.reshape(-1).contiguous()
    order = torch.empty(top_k, dtype=torch.int64, device=x.device)
    ends = torch.empty(num_experts, dtype=torch.int64, device=x.device)
    k_block = max(triton.next_power_of_2(top_k), 2)
    e_block = triton.next_power_of_2(num_experts)
    _route_single_token_kernel[(1,)](
        ids,
        order,
        ends,
        TOPK=top_k,
        NUM_EXPERTS=num_experts,
        K_BLOCK=k_block,
        E_BLOCK=e_block,
    )
    return x.expand(top_k, -1).contiguous(), order, ends


def combine_tokens(output, order, scores):
    if (
        scores.size(0) == 1
        and output.device.type == "npu"
        and output.stride(-1) == 1
        and output.stride(0) == output.size(1)
        and scores.is_contiguous()
        and order.is_contiguous()
    ):
        hidden = output.size(1)
        result = torch.empty((1, hidden), dtype=output.dtype, device=output.device)
        block = min(triton.next_power_of_2(hidden), 1024)
        _combine_single_token_kernel[(triton.cdiv(hidden, block),)](
            output,
            order,
            scores,
            result,
            HIDDEN=hidden,
            TOPK=scores.size(1),
            BLOCK=block,
        )
        return result
    restored = torch.empty_like(output).index_copy_(0, order, output)
    weighted = restored.view(*scores.shape, -1).float() * scores.unsqueeze(-1)
    return weighted.sum(1).to(output.dtype)


@triton.jit
def _combine_single_token_kernel(
    output_ptr,
    order_ptr,
    scores_ptr,
    result_ptr,
    HIDDEN: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < HIDDEN
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        pair = tl.load(order_ptr + k).to(tl.int32)
        weight = tl.load(scores_ptr + pair).to(tl.float32)
        value = tl.load(output_ptr + k * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
        acc += value * weight
    tl.store(result_ptr + offs, acc.to(result_ptr.dtype.element_ty), mask=mask)
