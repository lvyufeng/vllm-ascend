# SPDX-License-Identifier: Apache-2.0
"""Fused Ascend kernels for Mistral 5 wide residual reads, writes and RMSNorm."""

import torch
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.triton_utils import tl, triton


@triton.jit
def _wide_fused_kernel(
    streams_ptr,
    read1_logit_ptr,
    weight1_ptr,
    out1_ptr,
    read2_logit_ptr,
    weight2_ptr,
    out2_ptr,
    update_ptr,
    extra_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    new_streams_ptr,
    eps1,
    eps2,
    max_forget,
    stride_row,
    stride_stream,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    WRITE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
    READ2: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < H
    if WRITE:
        update = tl.load(update_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        if EXTRA_UPDATE:
            update = update + tl.load(extra_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        update = update.to(streams_ptr.dtype.element_ty).to(tl.float32)
    mix1 = tl.zeros([BLOCK], dtype=tl.float32)
    mix2 = tl.zeros([BLOCK], dtype=tl.float32)
    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(streams_ptr + row * stride_row + s * stride_stream + offs, mask=mask, other=0.0).to(tl.float32)
        if WRITE:
            write_logit = tl.load(write_logit_ptr + s).to(tl.float32)
            retention_logit = tl.load(retention_logit_ptr + s).to(tl.float32)
            write = (2.0 / (1.0 + tl.exp(-write_logit))).to(streams_ptr.dtype.element_ty).to(tl.float32)
            retention = (
                (1.0 - max_forget / (1.0 + tl.exp(retention_logit))).to(streams_ptr.dtype.element_ty).to(tl.float32)
            )
            base = (x * retention).to(streams_ptr.dtype.element_ty).to(tl.float32)
            x = base + update * write
            tl.store(
                new_streams_ptr + row * stride_row + s * stride_stream + offs,
                x.to(new_streams_ptr.dtype.element_ty),
                mask=mask,
            )
        x = x.to(streams_ptr.dtype.element_ty).to(tl.float32)
        factor1 = (
            (1.0 / (1.0 + tl.exp(-tl.load(read1_logit_ptr + s).to(tl.float32))))
            .to(streams_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        mix1 += x * factor1
        if READ2:
            factor2 = (
                (1.0 / (1.0 + tl.exp(-tl.load(read2_logit_ptr + s).to(tl.float32))))
                .to(streams_ptr.dtype.element_ty)
                .to(tl.float32)
            )
            mix2 += x * factor2
    mix1 = mix1.to(streams_ptr.dtype.element_ty).to(tl.float32)
    weight1 = tl.load(weight1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    variance1 = tl.sum(mix1 * mix1, axis=0) / H
    out1 = mix1 * tl.rsqrt(variance1 + eps1) * weight1
    tl.store(out1_ptr + row * H + offs, out1.to(out1_ptr.dtype.element_ty), mask=mask)
    if READ2:
        mix2 = mix2.to(streams_ptr.dtype.element_ty).to(tl.float32)
        weight2 = tl.load(weight2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        variance2 = tl.sum(mix2 * mix2, axis=0) / H
        out2 = mix2 * tl.rsqrt(variance2 + eps2) * weight2
        tl.store(out2_ptr + row * H + offs, out2.to(out2_ptr.dtype.element_ty), mask=mask)


def _supported(streams: torch.Tensor, weights: list[torch.Tensor]) -> bool:
    return (
        streams.device.type == "npu"
        and streams.ndim == 2
        and streams.dtype in (torch.bfloat16, torch.float16)
        and streams.stride(-1) == 1
        and streams.stride(0) == streams.size(1)
        and streams.size(-1) % 3 == 0
        and all(w.device == streams.device and w.dtype in (torch.bfloat16, torch.float16) for w in weights)
    )


def _wide_read_only(streams, logit, norm):
    hidden = streams.size(-1) // 3
    out = torch.empty((streams.size(0), hidden), dtype=norm.weight.dtype, device=streams.device)
    block = triton.next_power_of_2(hidden)
    dummy = torch.empty(1, device=streams.device, dtype=streams.dtype)
    _wide_fused_kernel[(streams.size(0),)](
        streams,
        logit,
        norm.weight,
        out,
        logit,
        norm.weight,
        out,
        dummy,
        dummy,
        norm.weight,
        norm.weight,
        dummy,
        norm.variance_epsilon,
        norm.variance_epsilon,
        0.0,
        streams.stride(0),
        hidden,
        H=hidden,
        BLOCK=block,
        NUM_STREAMS=3,
        WRITE=False,
        EXTRA_UPDATE=False,
        READ2=False,
    )
    return out


def _wide_write_read(streams, reads, connection, update, extra_update):
    hidden = streams.size(-1) // 3
    rows = streams.size(0)
    block = triton.next_power_of_2(hidden)
    new_streams = torch.empty_like(streams) if connection is not None else streams
    out1 = torch.empty((rows, hidden), dtype=reads[0].norm.weight.dtype, device=streams.device)
    if len(reads) == 2:
        out2 = torch.empty((rows, hidden), dtype=reads[1].norm.weight.dtype, device=streams.device)
        read2 = reads[1]
        read2_logit, weight2, eps2 = read2.readout.read_logit, read2.norm.weight, read2.norm.variance_epsilon
    else:
        out2 = out1
        read2_logit, weight2, eps2 = reads[0].readout.read_logit, reads[0].norm.weight, reads[0].norm.variance_epsilon
    if connection is not None:
        dummy_update = update.contiguous()
        write_logit = connection.write_logit
        retention_logit = connection.retention_logit
        max_forget = connection.max_forget
        extra = extra_update.contiguous() if extra_update is not None else dummy_update
    else:
        dummy_update = out1
        write_logit = reads[0].norm.weight
        retention_logit = reads[0].norm.weight
        max_forget = 0.0
        extra = out1
    _wide_fused_kernel[(rows,)](
        streams,
        reads[0].readout.read_logit,
        reads[0].norm.weight,
        out1,
        read2_logit,
        weight2,
        out2,
        dummy_update,
        extra,
        write_logit,
        retention_logit,
        new_streams,
        reads[0].norm.variance_epsilon,
        eps2,
        max_forget,
        streams.stride(0),
        hidden,
        H=hidden,
        BLOCK=block,
        NUM_STREAMS=3,
        WRITE=connection is not None,
        EXTRA_UPDATE=connection is not None and extra_update is not None,
        READ2=len(reads) == 2,
    )
    return new_streams, out1, out2 if len(reads) == 2 else None


def install():
    """Install fused kernels into the upstream Mistral 5 wide-residual module."""
    import vllm.models.mistral.mistral5.nvidia.model as upstream_model
    import vllm.models.mistral.mistral5.nvidia.wide_residual as upstream

    if getattr(upstream, "_ascend_fused_wide_residual", False):
        return
    upstream._ascend_fused_wide_residual = True
    original_reads = upstream.wide_reads
    original_read_normed = upstream.WideResidualReadout.read_normed

    def read_normed(self, hidden_states, norm):
        if _supported(hidden_states, [norm.weight]):
            return _wide_read_only(hidden_states, self.read_logit, norm)
        return original_read_normed(self, hidden_states, norm)

    def wide_reads(streams, reads, write=None, *, reduce_update=False):
        connection, update, extra_update = write if write is not None else (None, None, None)
        weights = [r.norm.weight for r in reads]
        if not weights or len(reads) > 2 or not _supported(streams, weights):
            return original_reads(streams, reads, write, reduce_update=reduce_update)
        if connection is not None and reduce_update:
            assert update is not None
            update = tensor_model_parallel_all_reduce(update)
        new_streams, out1, out2 = _wide_write_read(streams, reads, connection, update, extra_update)
        results = [(out1, out1)]
        if out2 is not None:
            results.append((out2, out2))
        return (new_streams if connection is not None else streams), tuple(results)

    upstream.wide_reads = wide_reads
    upstream_model.wide_reads = wide_reads
    upstream.WideResidualReadout.read_normed = read_normed
