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
    if x.device.type == "npu" and x.is_contiguous():
        out = torch.empty_like(x)
        numel = x.numel()
        block = 1024
        _routed_relu2_kernel[(triton.cdiv(numel, block),)](
            x, out, numel, limit, BLOCK=block
        )
        return out
    clamped = (limit * torch.tanh(x.float() / limit)).to(x.dtype)
    return F.relu(clamped).square()


@triton.jit
def _routed_relu2_kernel(x_ptr, out_ptr, numel, limit, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    t = x / limit
    e = tl.exp(-2.0 * tl.abs(t))
    th = (1.0 - e) / (1.0 + e)
    th = tl.where(t >= 0.0, th, -th)
    clamped = (limit * th).to(x_ptr.dtype.element_ty).to(tl.float32)
    relu = tl.maximum(clamped, 0.0)
    tl.store(out_ptr + offs, (relu * relu).to(out_ptr.dtype.element_ty), mask=mask)


def clamped_relu2_dense(x, limit):
    """Clamped squared-ReLU for dense and shared FFNs (fp32 clamp, cast after)."""
    if x.device.type == "npu" and x.is_contiguous():
        out = torch.empty_like(x)
        numel = x.numel()
        block = 1024
        _clamped_relu2_dense_kernel[(triton.cdiv(numel, block),)](
            x, out, numel, limit, BLOCK=block
        )
        return out
    clamped = limit * torch.tanh(x.float() / limit)
    return F.relu(clamped).square().to(x.dtype)


@triton.jit
def _clamped_relu2_dense_kernel(x_ptr, out_ptr, numel, limit, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    t = x / limit
    e = tl.exp(-2.0 * tl.abs(t))
    th = (1.0 - e) / (1.0 + e)
    th = tl.where(t >= 0.0, th, -th)
    clamped = limit * th
    relu = tl.maximum(clamped, 0.0)
    tl.store(out_ptr + offs, (relu * relu).to(out_ptr.dtype.element_ty), mask=mask)


def gdp_gates(decay_beta, a_log, dt_bias, heads, householder, lower_bound):
    """Fused GDP decay/beta projections from w_decay_beta output."""
    tokens = decay_beta.size(0)
    g = torch.empty((tokens, heads), dtype=torch.float32, device=decay_beta.device)
    beta = torch.empty(
        (tokens, heads, householder), dtype=torch.float32, device=decay_beta.device
    )
    if tokens == 0:
        return g, beta
    block_h = triton.next_power_of_2(heads)
    block_b = triton.next_power_of_2(heads * householder)
    lb = -1e30 if lower_bound is None else float(lower_bound)
    _gdp_gates_kernel[(tokens,)](
        decay_beta,
        a_log,
        dt_bias,
        g,
        beta,
        decay_beta.stride(0),
        decay_beta.stride(1),
        g.stride(0),
        g.stride(1),
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        lb,
        HEADS=heads,
        HOUSEHOLDER=householder,
        BLOCK_H=block_h,
        BLOCK_B=block_b,
    )
    return g, beta


@triton.jit
def _gdp_gates_kernel(
    decay_beta_ptr,
    a_log_ptr,
    dt_bias_ptr,
    g_ptr,
    beta_ptr,
    stride_db0,
    stride_db1,
    stride_g0,
    stride_g1,
    stride_b0,
    stride_b1,
    stride_b2,
    lower_bound,
    HEADS: tl.constexpr,
    HOUSEHOLDER: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    tok = tl.program_id(0)
    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < HEADS
    x = tl.load(decay_beta_ptr + tok * stride_db0 + offs_h * stride_db1, mask=mask_h, other=0.0).to(tl.float32)
    a_log = tl.load(a_log_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    z = x + dt_bias
    # F.softplus threshold is 20; avoid exp overflow above it.
    softplus = tl.where(z > 20.0, z, tl.log(1.0 + tl.exp(z)))
    log_decay = -tl.exp(a_log) * softplus
    log_decay = tl.maximum(log_decay, lower_bound)
    tl.store(g_ptr + tok * stride_g0 + offs_h * stride_g1, log_decay, mask=mask_h)

    offs_b = tl.arange(0, BLOCK_B)
    mask_b = offs_b < HEADS * HOUSEHOLDER
    y = tl.load(
        decay_beta_ptr + tok * stride_db0 + (HEADS + offs_b) * stride_db1,
        mask=mask_b,
        other=0.0,
    ).to(tl.float32)
    b = 1.0 / (1.0 + tl.exp(-y))
    h = offs_b // HOUSEHOLDER
    step = offs_b % HOUSEHOLDER
    tl.store(
        beta_ptr + tok * stride_b0 + h * stride_b1 + step * stride_b2,
        b,
        mask=mask_b,
    )


def causal_conv(x, history, weight):
    """Filter real tokens before expanding the Householder steps."""
    if x.device.type == "npu" and weight.dtype == x.dtype:
        # A depthwise conv1d reads the same window without materialising the
        # [tokens, channels, width] fp32 unfold tensor.  The old unfold/cast
        # path was 26 ms per GDP layer at 8K prefill tokens.
        inputs = torch.cat((history.t(), x))
        conv_in = inputs.t().unsqueeze(0).contiguous()
        output = F.conv1d(
            conv_in, weight.unsqueeze(1), bias=None, groups=weight.size(0)
        )
        output = F.silu(output.squeeze(0).t())
        return output, inputs[1 - weight.size(1) :].t()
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


@triton.jit
def _gdp_decode_conv_kernel(
    conv_state_ptr,
    x_ptr,
    weight_ptr,
    out_ptr,
    slots_ptr,
    positions_ptr,
    offsets_ptr,
    stride_cs0,
    stride_cs1,
    stride_cs2,
    stride_x0,
    stride_x1,
    stride_w0,
    stride_w1,
    stride_o0,
    stride_o1,
    num_slots,
    null_block_id,
    DIM: tl.constexpr,
    STATE_LEN: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One-token causal conv directly on the paged cache.

    Reads the conv history from the state cache, computes the depthwise conv
    and SiLU, and writes the shifted history back in the same launch.  This
    replaces the pack/transpose/masked_fill/cat/copy chain used by the
    eager decode path.
    """
    pid = tl.program_id(0)
    num_tiles = tl.cdiv(DIM, BLOCK)
    r = pid // num_tiles
    tile = pid % num_tiles
    c = tile * BLOCK + tl.arange(0, BLOCK)
    mask = c < DIM

    slot = tl.load(slots_ptr + r).to(tl.int64)
    start = tl.load(offsets_ptr + r).to(tl.int64)
    end = tl.load(offsets_ptr + r + 1).to(tl.int64)
    has_tok = end > start
    active = has_tok & (slot >= 0) & (slot < num_slots)
    pos = tl.load(positions_ptr + start, mask=has_tok, other=1)
    safe_slot = tl.where(active, slot, 0)

    hist_base = conv_state_ptr + safe_slot * stride_cs0 + c * stride_cs1
    read_mask = mask & active & (pos != 0)
    h0 = tl.load(hist_base + 0 * stride_cs2, mask=read_mask, other=0.0).to(tl.float32)
    h1 = tl.load(hist_base + 1 * stride_cs2, mask=read_mask, other=0.0).to(tl.float32)
    h2 = tl.load(hist_base + 2 * stride_cs2, mask=read_mask, other=0.0).to(tl.float32)

    x = tl.load(x_ptr + r * stride_x0 + c * stride_x1, mask=mask, other=0.0).to(tl.float32)
    w_ptr = weight_ptr + c * stride_w0
    w0 = tl.load(w_ptr + 0 * stride_w1, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + 1 * stride_w1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + 2 * stride_w1, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + 3 * stride_w1, mask=mask, other=0.0).to(tl.float32)
    acc = h0 * w0 + h1 * w1 + h2 * w2 + x * w3
    y = acc / (1.0 + tl.exp(-acc))
    y = tl.where(active, y, 0.0)
    tl.store(out_ptr + r * stride_o0 + c * stride_o1, y.to(out_ptr.dtype.element_ty), mask=mask)

    write_mask = mask & active & (slot != null_block_id)
    tl.store(hist_base + 0 * stride_cs2, h1.to(conv_state_ptr.dtype.element_ty), mask=write_mask)
    tl.store(hist_base + 1 * stride_cs2, h2.to(conv_state_ptr.dtype.element_ty), mask=write_mask)
    tl.store(hist_base + 2 * stride_cs2, x.to(conv_state_ptr.dtype.element_ty), mask=write_mask)


def gdp_decode_conv(conv_cache, x, weight_t, out, slots, positions, offsets, block=128):
    """Fused decode conv update writing output and history cache in place.

    ``weight_t`` is the transposed conv filter ``[width, dim]`` so that both
    the history rows and the tap loads are contiguous along channels.
    """
    state_len = conv_cache.size(2)
    width = weight_t.size(0)
    requests, dim = x.size(0), x.size(1)
    assert state_len == width - 1 and state_len == 3
    assert weight_t.size(1) == dim
    assert requests == slots.numel()
    grid = (requests * triton.cdiv(dim, block),)
    _gdp_decode_conv_kernel[grid](
        conv_cache,
        x,
        weight_t,
        out,
        slots,
        positions,
        offsets,
        conv_cache.stride(0),
        conv_cache.stride(1),
        conv_cache.stride(2),
        x.stride(0),
        x.stride(1),
        weight_t.stride(1),
        weight_t.stride(0),
        out.stride(0),
        out.stride(1),
        conv_cache.size(0),
        int(NULL_BLOCK_ID),
        DIM=dim,
        STATE_LEN=state_len,
        WIDTH=width,
        BLOCK=block,
    )


@triton.jit
def _gdp_decode_cache_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    state_cache_ptr,
    out_ptr,
    out_rows_ptr,
    slots_ptr,
    positions_ptr,
    offsets_ptr,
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
    stride_sc0,
    stride_sc1,
    stride_sc2,
    stride_sc3,
    stride_or,
    stride_oh,
    num_slots,
    null_block_id,
    scale,
    HEADS: tl.constexpr,
    HOUSEHOLDER: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    HAS_OUT_ROWS: tl.constexpr,
):
    """Decode GDP state update directly on the paged state cache."""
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

    slot = tl.load(slots_ptr + r).to(tl.int64)
    start = tl.load(offsets_ptr + r).to(tl.int64)
    end = tl.load(offsets_ptr + r + 1).to(tl.int64)
    has_tok = end > start
    active = has_tok & (slot >= 0) & (slot < num_slots)
    pos = tl.load(positions_ptr + start, mask=has_tok, other=1)
    safe_slot = tl.where(active, slot, 0)
    cache_ptrs = (
        state_cache_ptr
        + safe_slot * stride_sc0
        + h * stride_sc1
        + offs_v[:, None] * stride_sc2
        + offs_k[None, :] * stride_sc3
    )

    g = tl.load(g_ptr + r * stride_gr + h * stride_gh).to(tl.float32)
    read_mask = mask_h & active & (pos != 0)
    b_h = tl.load(cache_ptrs, mask=read_mask, other=0.0).to(tl.float32) * tl.exp(g)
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
    b_o = tl.where(active, b_o, 0.0)
    if HAS_OUT_ROWS:
        out_row = tl.load(out_rows_ptr + r).to(tl.int64)
    else:
        out_row = r
    tl.store(out_ptr + out_row * stride_or + h * stride_oh + offs_v, b_o.to(out_ptr.dtype.element_ty), mask=mask_v)
    write_mask = mask_h & active & (slot != null_block_id)
    tl.store(cache_ptrs, b_h.to(state_cache_ptr.dtype.element_ty), mask=write_mask)


def gdp_decode_cache(
    q, k, v, log_decay, beta, state_cache, slots, positions, offsets, *, out=None, out_rows=None
):
    """Fused decode output/state update operating directly on state_cache."""
    requests, heads, key_dim = q.size(0), q.size(1), q.size(-1)
    value_dim = v.size(-1)
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    log_decay = log_decay.contiguous()
    beta = beta.contiguous()
    has_out_rows = out is not None
    if out is None:
        out = torch.empty((requests, heads, value_dim), dtype=q.dtype, device=q.device)
    else:
        assert out_rows is not None
        assert out_rows.numel() == requests
    bk = triton.next_power_of_2(key_dim)
    bv = min(64, triton.next_power_of_2(value_dim))
    grid = (requests * heads * triton.cdiv(value_dim, bv),)
    _gdp_decode_cache_kernel[grid](
        q,
        k,
        v,
        log_decay,
        beta,
        state_cache,
        out,
        out_rows if has_out_rows else slots,
        slots,
        positions,
        offsets,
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
        state_cache.stride(0),
        state_cache.stride(1),
        state_cache.stride(2),
        state_cache.stride(3),
        out.stride(0),
        out.stride(1),
        state_cache.size(0),
        int(NULL_BLOCK_ID),
        key_dim**-0.5,
        HEADS=heads,
        HOUSEHOLDER=k.size(2),
        K=key_dim,
        V=value_dim,
        BK=bk,
        BV=bv,
        HAS_OUT_ROWS=has_out_rows,
    )
    return out


@triton.jit
def _gdp_decode_cache_spec_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    state_cache_ptr,
    out_ptr,
    state_indices_ptr,
    qsl_ptr,
    accepted_ptr,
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
    stride_sc0,
    stride_sc1,
    stride_sc2,
    stride_sc3,
    stride_or,
    stride_oh,
    stride_si0,
    stride_si1,
    num_slots,
    scale,
    HEADS: tl.constexpr,
    HOUSEHOLDER: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
):
    """Multi-token GDP verify rolling the FP32 state across accepted slots."""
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

    start = tl.load(qsl_ptr + r).to(tl.int64)
    end = tl.load(qsl_ptr + r + 1).to(tl.int64)
    win_len = end - start
    acc = tl.load(accepted_ptr + r).to(tl.int64)
    read_col = tl.maximum(acc - 1, 0)
    in_slot = tl.load(state_indices_ptr + r * stride_si0 + read_col * stride_si1).to(tl.int64)
    active = (win_len > 0) & (in_slot > 0) & (in_slot < num_slots)
    safe_in = tl.where(active, in_slot, 0)
    base_ptrs = (
        state_cache_ptr
        + safe_in * stride_sc0
        + h * stride_sc1
        + offs_v[:, None] * stride_sc2
        + offs_k[None, :] * stride_sc3
    )
    b_h = tl.load(base_ptrs, mask=mask_h & active, other=0.0).to(tl.float32)
    for tt in tl.static_range(MAX_TOKENS):
        valid = tt < win_len
        row = start + tt
        safe_row = tl.where(valid, row, 0)
        tok_active = active & valid
        g = tl.load(g_ptr + safe_row * stride_gr + h * stride_gh, mask=valid, other=0.0).to(tl.float32)
        b_h = b_h * tl.exp(g)
        k_ptrs = k_ptr + safe_row * stride_kr + h * stride_kh + offs_k
        v_ptrs = v_ptr + safe_row * stride_vr + h * stride_vh + offs_v
        beta_ptrs = beta_ptr + safe_row * stride_br + h * stride_bh
        for step in tl.static_range(HOUSEHOLDER):
            b_k = tl.load(k_ptrs + step * stride_ks, mask=mask_k & valid, other=0.0).to(tl.float32)
            b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, axis=0) + 1e-6)
            b_v = tl.load(v_ptrs + step * stride_vs, mask=mask_v & valid, other=0.0).to(tl.float32)
            b_beta = tl.load(beta_ptrs + step * stride_bs, mask=valid, other=0.0).to(tl.float32)
            prediction = tl.sum(b_h * b_k[None, :], axis=1)
            b_v = (b_v - prediction) * b_beta
            b_h = b_h + b_v[:, None] * b_k[None, :]
        b_q = tl.load(q_ptr + safe_row * stride_qr + h * stride_qh + offs_k, mask=mask_k & valid, other=0.0).to(tl.float32)
        b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q, axis=0) + 1e-6)
        b_o = tl.sum(b_h * b_q[None, :], axis=1) * scale
        b_o = tl.where(tok_active, b_o, 0.0)
        tl.store(
            out_ptr + safe_row * stride_or + h * stride_oh + offs_v,
            b_o.to(out_ptr.dtype.element_ty),
            mask=mask_v & valid,
        )
        out_slot = tl.load(
            state_indices_ptr + r * stride_si0 + tt * stride_si1, mask=valid, other=0
        ).to(tl.int64)
        write_active = tok_active & (out_slot > 0) & (out_slot < num_slots)
        safe_out = tl.where(write_active, out_slot, 0)
        out_ptrs = (
            state_cache_ptr
            + safe_out * stride_sc0
            + h * stride_sc1
            + offs_v[:, None] * stride_sc2
            + offs_k[None, :] * stride_sc3
        )
        tl.store(
            out_ptrs,
            b_h.to(state_cache_ptr.dtype.element_ty),
            mask=mask_h & write_active,
        )


def gdp_spec_cache(
    q,
    k,
    v,
    log_decay,
    beta,
    state_cache,
    state_indices,
    query_start_loc,
    num_accepted_tokens,
    *,
    out=None,
):
    """Verify speculative GDP windows and update per-token state slots."""
    tokens, heads, key_dim = q.size(0), q.size(1), q.size(-1)
    value_dim = v.size(-1)
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    log_decay = log_decay.contiguous()
    beta = beta.contiguous()
    state_indices = state_indices.contiguous()
    query_start_loc = query_start_loc.contiguous()
    num_accepted_tokens = num_accepted_tokens.contiguous()
    if out is None:
        out = torch.empty((tokens, heads, value_dim), dtype=q.dtype, device=q.device)
    num_windows = query_start_loc.numel() - 1
    max_tokens = state_indices.size(1)
    bk = triton.next_power_of_2(key_dim)
    bv = min(64, triton.next_power_of_2(value_dim))
    grid = (num_windows * heads * triton.cdiv(value_dim, bv),)
    _gdp_decode_cache_spec_kernel[grid](
        q,
        k,
        v,
        log_decay,
        beta,
        state_cache,
        out,
        state_indices,
        query_start_loc,
        num_accepted_tokens,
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
        state_cache.stride(0),
        state_cache.stride(1),
        state_cache.stride(2),
        state_cache.stride(3),
        out.stride(0),
        out.stride(1),
        state_indices.stride(0),
        state_indices.stride(1),
        state_cache.size(0),
        key_dim**-0.5,
        HEADS=heads,
        HOUSEHOLDER=k.size(2),
        K=key_dim,
        V=value_dim,
        BK=bk,
        BV=bv,
        MAX_TOKENS=max_tokens,
    )
    return out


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
    if (
        x.device.type == "npu"
        and ids.device.type == "npu"
        and x.size(0) <= _ROUTE_MULTI_MAX_TOKENS
        and x.size(1) <= 1024
    ):
        return _route_multi_token(x, ids, num_experts, top_k)
    # Upstream marks padding with -1 and zero routing weights. Give those
    # rows a valid group so that the scatter and inverse permutation stay total.
    ids = ids.flatten().clamp_min(0)
    # int32/int64 argsort falls back to AI CPU on Ascend.  Expert ids are small
    # integers, so a float32 key is exact and keeps the sort on AI Core.
    order = ids.float().argsort() if ids.device.type == "npu" else ids.long().argsort()
    ids_long = ids.long()
    counts = torch.zeros(num_experts, device=x.device, dtype=torch.int32)
    counts.scatter_add_(0, ids_long, torch.ones_like(ids_long, dtype=torch.int32))
    return x.index_select(0, order // top_k), order, counts.cumsum(0, dtype=torch.int64)


@triton.jit
def _route_single_token_separate_kernel(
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


@triton.jit
def _route_single_token_fused_kernel(
    ids_ptr,
    order_ptr,
    ends_ptr,
    sorted_ids_ptr,
    x_ptr,
    grouped_ptr,
    hidden,
    TOPK: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    K_BLOCK: tl.constexpr,
    E_BLOCK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Program 0 builds order/ends; program 1 expands the single token."""
    pid = tl.program_id(0)
    if pid == 0:
        offs_k = tl.arange(0, K_BLOCK)
        mask_k = offs_k < TOPK
        ids = tl.maximum(tl.load(ids_ptr + offs_k, mask=mask_k, other=0).to(tl.int32), 0)
        j = tl.arange(0, K_BLOCK)
        mask_j = j < TOPK
        less = (ids[None, :] < ids[:, None]) | ((ids[None, :] == ids[:, None]) & (j[None, :] < offs_k[:, None]))
        rank = tl.sum((less & mask_k[:, None] & mask_j[None, :]).to(tl.int32), axis=1)
        tl.store(order_ptr + rank, offs_k.to(tl.int64), mask=mask_k)
        tl.store(sorted_ids_ptr + rank, ids.to(tl.int64), mask=mask_k)
        offs_e = tl.arange(0, E_BLOCK)
        counts = tl.sum(((offs_e[None, :] == ids[:, None]) & mask_k[:, None]).to(tl.int32), axis=0)
        ends = tl.cumsum(counts, axis=0)
        tl.store(ends_ptr + offs_e, ends.to(tl.int64), mask=offs_e < NUM_EXPERTS)
    else:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < hidden
        value = tl.load(x_ptr + offs, mask=mask, other=0.0)
        for k in tl.static_range(TOPK):
            tl.store(grouped_ptr + k * hidden + offs, value, mask=mask)


def _route_single_token(x, ids, num_experts, top_k):
    ids = ids.reshape(-1).contiguous()
    order = torch.empty(top_k, dtype=torch.int64, device=x.device)
    ends = torch.empty(num_experts, dtype=torch.int64, device=x.device)
    k_block = max(triton.next_power_of_2(top_k), 2)
    e_block = triton.next_power_of_2(num_experts)
    hidden = x.size(1)
    if 0 < hidden <= 2048:
        if not x.is_contiguous():
            x = x.contiguous()
        grouped = torch.empty((top_k, hidden), dtype=x.dtype, device=x.device)
        sorted_ids = torch.empty(top_k, dtype=torch.int64, device=x.device)
        _route_single_token_fused_kernel[(2,)](
            ids,
            order,
            ends,
            sorted_ids,
            x,
            grouped,
            hidden,
            TOPK=top_k,
            NUM_EXPERTS=num_experts,
            K_BLOCK=k_block,
            E_BLOCK=e_block,
            BLOCK_H=triton.next_power_of_2(hidden),
        )
        order._sorted_experts = sorted_ids
        return grouped, order, ends
    _route_single_token_separate_kernel[(1,)](
        ids,
        order,
        ends,
        TOPK=top_k,
        NUM_EXPERTS=num_experts,
        K_BLOCK=k_block,
        E_BLOCK=e_block,
    )
    return x.expand(top_k, -1).contiguous(), order, ends


_ROUTE_MULTI_MAX_TOKENS = 128


@triton.jit
def _route_multi_kernel(
    ids_ptr,
    order_ptr,
    inv_ptr,
    ends_ptr,
    P,
    NUM_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Build grouped order/inverse and cumulative expert ends in one launch."""
    pid = tl.program_id(0)
    if pid < P:
        my_id = tl.maximum(tl.load(ids_ptr + pid).to(tl.int32), 0)
        rank = 0
        num_chunks = tl.cdiv(P, BLOCK_P)
        for chunk in range(0, num_chunks):
            offs = chunk * BLOCK_P + tl.arange(0, BLOCK_P)
            mask = offs < P
            other = tl.maximum(tl.load(ids_ptr + offs, mask=mask, other=0).to(tl.int32), 0)
            less = (other < my_id) | ((other == my_id) & (offs < pid))
            rank += tl.sum((less & mask).to(tl.int32), axis=0)
        tl.store(order_ptr + rank, pid.to(tl.int64))
        tl.store(inv_ptr + pid, rank.to(tl.int32))
    else:
        expert = pid - P
        count = 0
        num_chunks = tl.cdiv(P, BLOCK_P)
        for chunk in range(0, num_chunks):
            offs = chunk * BLOCK_P + tl.arange(0, BLOCK_P)
            mask = offs < P
            other = tl.maximum(tl.load(ids_ptr + offs, mask=mask, other=-1).to(tl.int32), 0)
            count += tl.sum(((other <= expert) & mask).to(tl.int32), axis=0)
        tl.store(ends_ptr + expert, count.to(tl.int64))


@triton.jit
def _route_multi_scatter_kernel(
    x_ptr,
    order_ptr,
    grouped_ptr,
    hidden,
    stride_x0,
    stride_x1,
    stride_g0,
    stride_g1,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pos = tl.program_id(0)
    pair = tl.load(order_ptr + pos).to(tl.int32)
    tok = pair // TOPK
    offs = tl.arange(0, BLOCK_H)
    mask = offs < hidden
    value = tl.load(x_ptr + tok * stride_x0 + offs * stride_x1, mask=mask, other=0.0)
    tl.store(grouped_ptr + pos * stride_g0 + offs * stride_g1, value, mask=mask)


def _route_multi_token(x, ids, num_experts, top_k):
    num_tokens, hidden = x.size(0), x.size(1)
    pairs = num_tokens * top_k
    ids_flat = ids.reshape(-1)
    if not ids_flat.is_contiguous():
        ids_flat = ids_flat.contiguous()
    order = torch.empty(pairs, dtype=torch.int64, device=x.device)
    inv = torch.empty(pairs, dtype=torch.int32, device=x.device)
    ends = torch.empty(num_experts, dtype=torch.int64, device=x.device)
    grouped = torch.empty((pairs, hidden), dtype=x.dtype, device=x.device)
    block_p = 128
    _route_multi_kernel[(pairs + num_experts,)](
        ids_flat,
        order,
        inv,
        ends,
        pairs,
        NUM_EXPERTS=num_experts,
        TOPK=top_k,
        BLOCK_P=block_p,
    )
    block_h = triton.next_power_of_2(hidden)
    _route_multi_scatter_kernel[(pairs,)](
        x,
        order,
        grouped,
        hidden,
        x.stride(0),
        x.stride(1),
        grouped.stride(0),
        grouped.stride(1),
        TOPK=top_k,
        BLOCK_H=block_h,
    )
    order._route_inv = inv
    return grouped, order, ends


@triton.jit
def _invert_order_kernel(order_ptr, inv_ptr, P, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < P
    pair = tl.load(order_ptr + offs, mask=mask, other=0).to(tl.int32)
    tl.store(inv_ptr + pair, offs.to(tl.int32), mask=mask)


@triton.jit
def _combine_multi_token_kernel(
    output_ptr,
    inv_ptr,
    scores_ptr,
    result_ptr,
    hidden,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tok = tl.program_id(0)
    tile = tl.program_id(1)
    offs = tile * BLOCK + tl.arange(0, BLOCK)
    mask = offs < hidden
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    base = tok * TOPK
    for k in tl.static_range(TOPK):
        pair = base + k
        pos = tl.load(inv_ptr + pair).to(tl.int32)
        weight = tl.load(scores_ptr + pair).to(tl.float32)
        value = tl.load(output_ptr + pos * hidden + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        acc += value * weight
    tl.store(
        result_ptr + tok * hidden + offs,
        acc.to(result_ptr.dtype.element_ty),
        mask=mask,
    )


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
    if (
        output.device.type == "npu"
        and output.is_contiguous()
        and scores.is_contiguous()
        and order.is_contiguous()
        and output.size(1) <= 1024
        and output.size(0) == scores.size(0) * scores.size(1)
    ):
        num_tokens, top_k = scores.size(0), scores.size(1)
        hidden = output.size(1)
        pairs = num_tokens * top_k
        inv = getattr(order, "_route_inv", None)
        if inv is None or inv.numel() != pairs or inv.device != output.device:
            inv = torch.empty(pairs, dtype=torch.int32, device=output.device)
            block = 256
            _invert_order_kernel[(triton.cdiv(pairs, block),)](
                order, inv, pairs, BLOCK=block
            )
        result = torch.empty(
            (num_tokens, hidden), dtype=output.dtype, device=output.device
        )
        block_h = 256
        grid = (num_tokens, triton.cdiv(hidden, block_h))
        _combine_multi_token_kernel[grid](
            output, inv, scores, result, hidden, TOPK=top_k, BLOCK=block_h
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
