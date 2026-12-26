#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline W8A8_DYNAMIC conversion for NemoChonk-Nano (Mistral 5 Nano).

The original Mistral consolidated checkpoint stores the routed experts as
packed MXFP4 (E2M1 values with UE8M0 block scales) and the dense/attention
weights in BF16.  This tool reads such a checkpoint on CPU, dequantizes the
selected MXFP4 experts to FP32, quantizes selected linear projections with
symmetric per-output-channel int8 weights::

    scale[o] = max(|W[o, :]|) / 127
    q[o, k]  = round(W[o, k] / scale[o]).clamp(-127, 127)

and writes a new consolidated checkpoint directory that can be loaded with
``--quantization ascend`` (ModelSlim ``W8A8_DYNAMIC``)::

    <stem>.weight         int8    [out, in]
    <stem>.weight_scale   bf16    [out, 1]
    <stem>.weight_offset  bf16    [out, 1]  (zero for symmetric quantization)

The checkpoint tensor names stay in Mistral consolidated naming so the
existing Mistral loader/weight mapper keeps working.  ``quant_model_description.json``
uses the runtime vLLM module names (``model.layers.N.self_attn.wq.weight`` ...)
expected by ``AscendModelSlimConfig``.  ``.qscale_weight``/``.qscale_act``
tensors (FP8 calibration scales of the original checkpoint) are dropped.

Only selected groups are quantized; everything else (GDP projections,
indexer, router/gate, norms, embeddings/lm_head, vision tower, and the MTP
draft including its MXFP4 experts) is copied byte-for-byte as a tensor.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

# ``python tools/convert_mistral5_w8a8.py`` puts ``tools/`` at sys.path[0];
# this repository has a ``tools/bisect`` package that would otherwise shadow
# the standard-library ``bisect`` module imported by ``torch``.
_SCRIPT_DIR = Path(__file__).resolve().parent
if sys.path and Path(sys.path[0]).resolve() == _SCRIPT_DIR:
    del sys.path[0]

import torch
from safetensors import safe_open
from safetensors.torch import save_file

QMAX = 127
E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
SUPPORTED_GROUPS = ("experts", "shared", "dense", "attention")
_SUBLAYER_WEIGHT = re.compile(r"^layers\.(\d+)\.(.+)$")
_EXPERT_WEIGHT = re.compile(r"^experts\.(\d+)\.(w1|w2)\.weight$")
_ATTN_WEIGHT = re.compile(r"^attention\.(wq|wk|wv|wo)\.weight$")
_SHARED_WEIGHT = re.compile(r"^shared_experts\.(w1|w2)\.weight$")
_DENSE_WEIGHT = re.compile(r"^ffn\.ffn\.(w1|w2)\.weight$")
_QSCALE_SUFFIXES = (".qscale_weight", ".qscale_act")
_OUTPUT_SUFFIXES = (".weight", ".weight_scale", ".weight_offset")


class ConversionError(RuntimeError):
    """Raised for malformed checkpoints or unsupported conversion inputs."""


@dataclass(frozen=True)
class HybridPattern:
    """Mistral 5 hybrid pattern resolved to sublayer/block metadata."""

    pattern: str
    mixer_types: tuple[str, ...]      # per block: "linear" or "full"
    ffn_types: tuple[str, ...]        # per block: "none", "dense" or "moe"
    sublayer_blocks: tuple[int, ...]  # raw sublayer index -> block index
    sublayer_chars: tuple[str, ...]

    @property
    def num_blocks(self) -> int:
        return len(self.mixer_types)

    def block_of(self, sublayer_index: int) -> int:
        if not 0 <= sublayer_index < len(self.sublayer_blocks):
            raise ConversionError(
                f"sublayer index {sublayer_index} exceeds pattern length "
                f"{len(self.sublayer_blocks)}"
            )
        return self.sublayer_blocks[sublayer_index]


def parse_hybrid_pattern(pattern: str) -> HybridPattern:
    """Parse ``M``/``*``/``-``/``E`` into block and sublayer metadata."""
    mixers: list[str] = []
    ffns: list[str] = []
    sublayer_chars: list[str] = []
    sublayer_blocks: list[int] = []
    block = -1
    for index, symbol in enumerate(pattern):
        if symbol in ("M", "*"):
            block += 1
            mixers.append("linear" if symbol == "M" else "full")
            ffns.append("none")
        elif symbol in ("-", "E"):
            if not ffns or ffns[-1] != "none":
                raise ConversionError(
                    f"Unexpected {symbol!r} at {index} of hybrid_layer_pattern "
                    f"{pattern!r}"
                )
            ffns[-1] = "dense" if symbol == "-" else "moe"
        else:
            raise ConversionError(
                f"Unexpected {symbol!r} at {index} of hybrid_layer_pattern "
                f"{pattern!r}"
            )
        sublayer_chars.append(symbol)
        sublayer_blocks.append(block)
    return HybridPattern(
        pattern=pattern,
        mixer_types=tuple(mixers),
        ffn_types=tuple(ffns),
        sublayer_blocks=tuple(sublayer_blocks),
        sublayer_chars=tuple(sublayer_chars),
    )


def dequantize_mxfp4_e8m0(
    weight: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize ``[out, in // 2]`` packed E2M1 bytes with UE8M0 scale.

    The even element of each pair is stored in the low nibble, matching
    vLLM's ``dequantize_mxfp4_e8m0``.  Each UE8M0 exponent covers 16 packed
    bytes (32 values).  Returns ``[out, in]`` in ``out_dtype``.
    """
    if weight.ndim != 2 or scale.ndim != 2:
        raise ConversionError(
            f"MXFP4 tensors must be 2-D, got {tuple(weight.shape)} / "
            f"{tuple(scale.shape)}"
        )
    if weight.dtype != torch.uint8 or scale.dtype != torch.uint8:
        raise ConversionError(
            f"MXFP4 tensors must be uint8, got {weight.dtype} / {scale.dtype}"
        )
    rows, packed_cols = weight.shape
    if packed_cols % 16:
        raise ConversionError(
            f"MXFP4 packed width {packed_cols} is not a multiple of 16 bytes"
        )
    expected_scale_shape = (rows, packed_cols // 16)
    if tuple(scale.shape) != expected_scale_shape:
        raise ConversionError(
            f"MXFP4 scale shape {tuple(scale.shape)} does not match "
            f"{expected_scale_shape}"
        )
    weight = weight.contiguous()
    scale = scale.contiguous()
    exponents = scale.to(torch.int32)
    if (exponents == 0xFF).any().item():
        raise ConversionError("MXFP4 weights contain NaN (0xFF) E8M0 scales")
    raw = weight.to(torch.int16)
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=weight.device)
    low = lut[(raw & 0x0F).to(torch.long)]
    high = lut[(raw >> 4).to(torch.long)]
    values = torch.stack((low, high), dim=-1).reshape(rows, scale.shape[1], 16, 2)
    scale_f = torch.ldexp(
        torch.ones_like(exponents, dtype=torch.float32),
        exponents - 127,
    )
    result = (values.reshape(rows, scale.shape[1], 32) * scale_f.unsqueeze(-1)).reshape(
        rows, packed_cols * 2
    )
    return result.to(out_dtype)


def quantize_w8a8_symmetric(
    weight: torch.Tensor,
    *,
    scale_dtype: torch.dtype = torch.bfloat16,
    qmax: int = QMAX,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric int8 quantization of a ``[out, in]`` weight.

    ``weight_scale``/``weight_offset`` are stored as ``[out, 1]`` tensors in
    ``scale_dtype`` (the runtime parameter dtype for Ascend W8A8_DYNAMIC).
    The scale is rounded before quantizing so the stored int8 values are
    optimal for the rounded scale that the runtime actually multiplies by.
    """
    if weight.ndim != 2:
        raise ConversionError(f"Expected a 2-D linear weight, got {tuple(weight.shape)}")
    if weight.dtype == torch.uint8:
        raise ConversionError("Packed expert weight must be dequantized before int8 conversion")
    if qmax <= 0 or qmax > 127:
        raise ConversionError(f"qmax must be in [1, 127], got {qmax}")
    w = weight.to(torch.float32)
    max_abs = w.abs().amax(dim=1, keepdim=True)
    scale = (max_abs / float(qmax)).to(scale_dtype)
    zero_rows = max_abs == 0
    scale = torch.where(zero_rows, torch.ones_like(scale), scale)
    if scale_dtype == torch.bfloat16:
        min_scale = torch.finfo(torch.bfloat16).tiny
    else:
        min_scale = torch.finfo(torch.float32).tiny
    underflow = (~zero_rows) & (scale == 0)
    if underflow.any().item():
        scale = torch.where(underflow, torch.full_like(scale, min_scale), scale)
    scale_f = scale.to(torch.float32)
    qweight = torch.round(w / scale_f).clamp(-qmax, qmax).to(torch.int8)
    offset = torch.zeros_like(scale)
    return qweight.contiguous(), scale.contiguous(), offset.contiguous()


def blocks_of_sublayers(pattern: str) -> list[int]:
    return list(parse_hybrid_pattern(pattern).sublayer_blocks)


def _map_layer_subname(rest: str) -> str:
    """Mirror vLLM's Mistral5 consolidated -> runtime sublayer mapping."""
    conn = re.match(
        r"^(attention|ffn|shortcut_moe)"
        r"(?:_connection\.(?:reader\.|writer\.|writer\.discount\.)|_reader\.)"
        r"(read|write|retention)_logit$",
        rest,
    )
    if conn is not None:
        branch, kind = conn.groups()
        if branch == "attention":
            return f"attention_wide_residual.{kind}_logit"
        if branch == "ffn":
            return f"ffn_wide_residual.{kind}_logit"
        return f"mlp.shortcut_wide_residual.{kind}_logit"
    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest.removeprefix("attention_norm.")
    if rest.startswith("ffn_norm."):
        return "post_attention_layernorm." + rest.removeprefix("ffn_norm.")
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest.removeprefix("shortcut_moe_pre_norm.")
    if rest == "attention.decay.A_log":
        return "self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return "self_attn.dt_bias"
    if rest.startswith("attention.wo."):
        return "self_attn.o_proj." + rest.removeprefix("attention.wo.")
    if rest.startswith("attention."):
        return "self_attn." + rest.removeprefix("attention.")
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest.removeprefix("ffn.ffn.")
    if rest.startswith("feed_forward."):
        return "mlp." + rest.removeprefix("feed_forward.")
    if rest.startswith(
        (
            "gate.",
            "router_biases",
            "routed_expert_",
            "shared_experts.",
            "experts.",
        )
    ):
        return f"mlp.{rest}"
    return rest


def map_mistral5_weight_name(
    name: str, sublayer_blocks: Sequence[int]
) -> str | None:
    """Map a consolidated Mistral 5 text weight name to runtime vLLM naming."""
    if name.startswith("mtp_") or ".image_tokens_fake_quantizer" in name:
        return None
    if name.startswith(
        (
            "mm_embeddings.vision_encoder.",
            "mm_embeddings.patch_merger.",
            "mm_embeddings.pre_mm_projector_norm.",
            "mm_embeddings.vision_language_projection.",
        )
    ):
        return None
    if name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
        return "model.embed_tokens.weight"
    if name == "norm.weight":
        return "model.norm.weight"
    if name == "output.weight":
        return "lm_head.weight"
    if name == "wide_residual_readout.read_logit":
        return "model.wide_residual_readout.read_logit"
    match = _SUBLAYER_WEIGHT.match(name)
    if match is not None:
        sublayer_idx = int(match.group(1))
        if sublayer_idx >= len(sublayer_blocks):
            raise ConversionError(
                f"Sublayer index {sublayer_idx} in {name!r} exceeds pattern "
                f"length {len(sublayer_blocks)}"
            )
        block_idx = sublayer_blocks[sublayer_idx]
        return f"model.layers.{block_idx}.{_map_layer_subname(match.group(2))}"
    return name


@dataclass(frozen=True)
class TargetInfo:
    group: str
    block: int
    sublayer: int
    is_expert: bool


def classify_quant_target(
    name: str,
    pattern: HybridPattern,
    groups: frozenset[str],
) -> TargetInfo | None:
    """Return target metadata if ``name`` is a quantizable weight key.

    Consolidated Mistral 5 checkpoints name an MoE block's FFN weights with
    the block's mixer sublayer index (e.g. ``layers.12.experts...`` for the
    DSA block whose FFN symbol is at index 13), while dense FFN weights use
    their own ``-`` sublayer index.  Both map to the same decoder block; use
    the block's FFN type rather than the raw symbol to classify them.
    """
    if not name.endswith(".weight"):
        return None
    match = _SUBLAYER_WEIGHT.match(name)
    if match is None:
        return None
    sublayer = int(match.group(1))
    if sublayer >= len(pattern.sublayer_chars):
        return None
    rest = match.group(2)
    block = pattern.block_of(sublayer)
    symbol = pattern.sublayer_chars[sublayer]
    ffn_type = pattern.ffn_types[block]

    if _EXPERT_WEIGHT.match(rest) is not None:
        if "experts" in groups and ffn_type == "moe":
            return TargetInfo("experts", block, sublayer, True)
        return None
    if _ATTN_WEIGHT.match(rest) is not None:
        if "attention" in groups and symbol == "*":
            return TargetInfo("attention", block, sublayer, False)
        return None
    if _SHARED_WEIGHT.match(rest) is not None:
        if "shared" in groups and ffn_type == "moe":
            return TargetInfo("shared", block, sublayer, False)
        return None
    if _DENSE_WEIGHT.match(rest) is not None:
        if "dense" in groups and ffn_type == "dense":
            return TargetInfo("dense", block, sublayer, False)
        return None
    return None


class OutputShardWriter:
    """Buffer tensors into safetensors shards and build the weight map."""

    def __init__(self, output_dir: Path, prefix: str, max_shard_bytes: int) -> None:
        if max_shard_bytes <= 0:
            raise ConversionError("max_shard_bytes must be positive")
        self.output_dir = output_dir
        self.prefix = prefix
        self.max_shard_bytes = max_shard_bytes
        self._buffer: dict[str, torch.Tensor] = {}
        self._buffer_bytes = 0
        self._shards: list[tuple[str, Path]] = []
        self.weight_map: dict[str, str] = {}
        self.total_bytes = 0

    def add(self, name: str, tensor: torch.Tensor) -> None:
        if name in self.weight_map:
            raise ConversionError(f"Duplicate output tensor {name}")
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        nbytes = tensor.numel() * tensor.element_size()
        if self._buffer and self._buffer_bytes + nbytes > self.max_shard_bytes:
            self._flush()
        self._buffer[name] = tensor
        self._buffer_bytes += nbytes

    def _flush(self) -> None:
        if not self._buffer:
            return
        index = len(self._shards) + 1
        tmp_name = f".{self.prefix}-shard-{index:05d}.tmp.safetensors"
        tmp_path = self.output_dir / tmp_name
        save_file(self._buffer, str(tmp_path), metadata={"format": "pt"})
        self._shards.append((tmp_name, tmp_path))
        for name, tensor in self._buffer.items():
            self.weight_map[name] = tmp_name
            self.total_bytes += tensor.numel() * tensor.element_size()
        self._buffer = {}
        self._buffer_bytes = 0

    def finalize(self) -> tuple[int, int]:
        self._flush()
        total = len(self._shards)
        rename: dict[str, str] = {}
        for index, (tmp_name, tmp_path) in enumerate(self._shards, start=1):
            final_name = f"{self.prefix}-{index:05d}-of-{total:05d}.safetensors"
            tmp_path.rename(self.output_dir / final_name)
            rename[tmp_name] = final_name
        self.weight_map = {
            name: rename[tmp_name] for name, tmp_name in self.weight_map.items()
        }
        return total, self.total_bytes


def find_input_index(model_dir: Path) -> Path:
    for name in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
        candidate = model_dir / name
        if candidate.is_file():
            return candidate
    raise ConversionError(
        f"No consolidated.safetensors.index.json or model.safetensors.index.json "
        f"in {model_dir}"
    )


def parse_groups(value: str) -> frozenset[str]:
    if value.strip().lower() == "all":
        return frozenset(SUPPORTED_GROUPS)
    groups = frozenset(part.strip() for part in value.split(",") if part.strip())
    unknown = groups - frozenset(SUPPORTED_GROUPS)
    if unknown or not groups:
        raise ConversionError(
            f"Invalid --groups {value!r}; expected a comma-separated subset of "
            f"{', '.join(SUPPORTED_GROUPS)} or 'all'"
        )
    return groups


def copy_non_weight_files(input_dir: Path, output_dir: Path) -> list[str]:
    copied: list[str] = []
    for entry in sorted(input_dir.iterdir()):
        if not entry.is_file():
            continue
        name = entry.name
        if name.endswith(".safetensors") or name.endswith(".safetensors.index.json"):
            continue
        if name in ("quant_model_description.json", "w8a8_conversion_manifest.json"):
            continue
        shutil.copy2(entry, output_dir / name)
        copied.append(name)
    return copied


def _load_tensor(
    input_dir: Path,
    weight_map: dict[str, str],
    key: str,
    current_shard: str | None = None,
    current_handle=None,
) -> torch.Tensor:
    if key not in weight_map:
        raise ConversionError(f"Missing tensor {key} from checkpoint index")
    shard = weight_map[key]
    if current_handle is not None and shard == current_shard:
        return current_handle.get_tensor(key)
    with safe_open(str(input_dir / shard), framework="pt", device="cpu") as handle:
        return handle.get_tensor(key)


def convert_checkpoint(
    input_dir: Path,
    output_dir: Path,
    *,
    groups: frozenset[str],
    scale_dtype: torch.dtype = torch.bfloat16,
    max_shard_bytes: int = 4 * 1024**3,
    exclude_regex: tuple[re.Pattern[str], ...] = (),
    exclude_blocks: frozenset[int] = frozenset(),
    dry_run: bool = False,
    overwrite: bool = False,
    verbose: bool = True,
) -> dict:
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    if input_dir == output_dir:
        raise ConversionError("Input and output directories must differ")
    if not input_dir.is_dir():
        raise ConversionError(f"Input directory does not exist: {input_dir}")
    index_path = find_input_index(input_dir)
    with index_path.open() as handle:
        input_index = json.load(handle)
    weight_map: dict[str, str] = input_index.get("weight_map", {})
    if not weight_map:
        raise ConversionError(f"Empty weight_map in {index_path}")
    params_path = input_dir / "params.json"
    if not params_path.is_file():
        raise ConversionError(f"Missing params.json in {input_dir}")
    with params_path.open() as handle:
        params = json.load(handle)
    pattern_text = params.get("hybrid_layer_pattern")
    if not pattern_text:
        raise ConversionError("params.json has no hybrid_layer_pattern")
    pattern = parse_hybrid_pattern(pattern_text)
    prefix = index_path.name[: -len(".safetensors.index.json")]

    def excluded(name: str, block: int) -> bool:
        if block in exclude_blocks:
            return True
        return any(regex.search(name) for regex in exclude_regex)

    targets: dict[str, TargetInfo] = {}
    paired_skip: set[str] = set()
    skipped_qscale: list[str] = []
    for key in weight_map:
        if key.endswith(_QSCALE_SUFFIXES):
            skipped_qscale.append(key)
            continue
        info = classify_quant_target(key, pattern, groups)
        if info is None:
            continue
        if excluded(key, info.block):
            continue
        targets[key] = info
        stem = key[: -len(".weight")]
        paired_skip.add(stem + ".weight_scale")
        paired_skip.add(stem + ".weight_offset")

    # MXFP4 expert weights must have their paired E8M0 scale in the index.
    for key, info in targets.items():
        if info.is_expert and key[: -len(".weight")] + ".weight_scale" not in weight_map:
            raise ConversionError(f"Missing MXFP4 scale for {key}")

    seen_in_index = set(weight_map)
    stats = {
        "quantized_weights": {name: 0 for name in SUPPORTED_GROUPS},
        "quantized_tensors": 0,
        "copied_tensors": 0,
        "skipped_qscale_tensors": len(skipped_qscale),
        "skipped_paired_tensors": 0,
        "target_weights_planned": len(targets),
        "output_tensors": 0,
        "output_shards": 0,
        "output_bytes": 0,
        "input_tensors": len(weight_map),
    }
    if dry_run:
        for key in weight_map:
            if key in targets:
                stats["quantized_weights"][targets[key].group] += 1
                stats["quantized_tensors"] += 3
            elif key in paired_skip or key.endswith(_QSCALE_SUFFIXES):
                if key in paired_skip:
                    stats["skipped_paired_tensors"] += 1
            else:
                stats["copied_tensors"] += 1
        stats["output_tensors"] = stats["quantized_tensors"] + stats["copied_tensors"]
        return {
            "dry_run": True,
            "stats": stats,
            "index_path": str(index_path),
            "runtime_names_sample": [
                map_mistral5_weight_name(k, pattern.sublayer_blocks)
                for k in list(targets)[:5]
            ],
        }

    if output_dir.exists():
        if not output_dir.is_dir():
            raise ConversionError(f"Output path is not a directory: {output_dir}")
        if not overwrite:
            if any(output_dir.iterdir()):
                raise ConversionError(
                    f"Output directory exists and is not empty: {output_dir} "
                    "(pass --overwrite to replace it)"
                )
        else:
            # Remove children instead of the directory itself: on network
            # filesystems (e.g. NFS) an immediate rmdir() after unlinking the
            # last child can transiently fail with ENOTEMPTY.
            for child in sorted(output_dir.iterdir()):
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)
    copied_files = copy_non_weight_files(input_dir, output_dir)
    writer = OutputShardWriter(output_dir, prefix, max_shard_bytes)
    description: dict[str, str] = {}
    seen: set[str] = set()
    quantized_count = 0
    copied_count = 0
    skipped_paired = 0
    shard_to_keys: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        shard_to_keys.setdefault(shard, []).append(key)

    for shard in sorted(shard_to_keys):
        with safe_open(str(input_dir / shard), framework="pt", device="cpu") as handle:
            for key in shard_to_keys[shard]:
                if key in seen:
                    continue
                seen.add(key)
                if key.endswith(_QSCALE_SUFFIXES):
                    continue
                if key in paired_skip:
                    skipped_paired += 1
                    continue
                info = targets.get(key)
                if info is not None:
                    stem = key[: -len(".weight")]
                    tensor = handle.get_tensor(key)
                    if tensor.dtype == torch.uint8:
                        scale_key = stem + ".weight_scale"
                        scale_tensor = _load_tensor(
                            input_dir,
                            weight_map,
                            scale_key,
                            current_shard=shard,
                            current_handle=handle,
                        )
                        weight = dequantize_mxfp4_e8m0(
                            tensor, scale_tensor, out_dtype=torch.float32
                        )
                    else:
                        if tensor.ndim != 2:
                            raise ConversionError(
                                f"Expected a 2-D weight for {key}, got {tuple(tensor.shape)}"
                            )
                        if tensor.dtype not in (
                            torch.bfloat16,
                            torch.float16,
                            torch.float32,
                        ):
                            raise ConversionError(
                                f"Unsupported input dtype {tensor.dtype} for {key}"
                            )
                        weight = tensor.to(torch.float32)
                    qweight, qscale, qoffset = quantize_w8a8_symmetric(
                        weight, scale_dtype=scale_dtype
                    )
                    writer.add(key, qweight)
                    writer.add(stem + ".weight_scale", qscale)
                    writer.add(stem + ".weight_offset", qoffset)
                    runtime_name = map_mistral5_weight_name(
                        key, pattern.sublayer_blocks
                    )
                    if runtime_name is None or not runtime_name.endswith(".weight"):
                        raise ConversionError(
                            f"Cannot map quantized weight {key} to a runtime name"
                        )
                    runtime_stem = runtime_name[: -len(".weight")]
                    for suffix in _OUTPUT_SUFFIXES:
                        description[runtime_stem + suffix] = "W8A8_DYNAMIC"
                    stats["quantized_weights"][info.group] += 1
                    quantized_count += 1
                    continue
                tensor = handle.get_tensor(key)
                writer.add(key, tensor)
                copied_count += 1
                if key.endswith(".weight"):
                    runtime_name = map_mistral5_weight_name(
                        key, pattern.sublayer_blocks
                    )
                    if runtime_name is not None and runtime_name.endswith(".weight"):
                        description[runtime_name] = "FLOAT"
                if verbose and copied_count % 1000 == 0:
                    print(
                        f"[convert] copied={copied_count} quantized={quantized_count} "
                        f"shards={len(writer._shards)}",
                        file=sys.stderr,
                        flush=True,
                    )

    # paired scale/offset keys may appear in another shard and were already
    # skipped; make sure every input key was either processed or intentionally
    # skipped.
    unhandled = seen_in_index - seen
    if unhandled:
        raise ConversionError(f"Unhandled input keys: {sorted(unhandled)[:4]}")

    total_shards, total_bytes = writer.finalize()
    output_index = {
        "metadata": {"total_size": total_bytes},
        "weight_map": writer.weight_map,
    }
    output_index_path = output_dir / index_path.name
    with output_index_path.open("w") as handle:
        json.dump(output_index, handle, separators=(",", ":"))
    description_doc = {
        "version": "1.0.0",
        "model_quant_type": "W8A8_DYNAMIC",
    }
    for key in sorted(description):
        description_doc[key] = description[key]
    with (output_dir / "quant_model_description.json").open("w") as handle:
        json.dump(description_doc, handle, separators=(",", ":"))
    stats.update(
        {
            "quantized_tensors": quantized_count * 3,
            "copied_tensors": copied_count,
            "skipped_paired_tensors": skipped_paired,
            "output_tensors": quantized_count * 3 + copied_count,
            "output_shards": total_shards,
            "output_bytes": total_bytes,
        }
    )
    manifest = {
        "format": "mistral5-w8a8-dynamic-v1",
        "groups": sorted(groups),
        "scale_dtype": str(scale_dtype).removeprefix("torch."),
        "qmax": QMAX,
        "input_index": index_path.name,
        "output_index": output_index_path.name,
        "copied_non_weight_files": copied_files,
        "stats": stats,
    }
    with (output_dir / "w8a8_conversion_manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a NemoChonk-Nano / Mistral 5 Nano consolidated checkpoint "
            "to Ascend W8A8_DYNAMIC (int8 per-channel weights)."
        )
    )
    parser.add_argument("input_dir", type=Path, help="Original consolidated checkpoint directory")
    parser.add_argument("output_dir", type=Path, help="Output directory for the W8A8 checkpoint")
    parser.add_argument(
        "--groups",
        default="experts",
        help=(
            "Comma-separated groups to quantize: experts,shared,dense,attention "
            "or 'all' (default: experts)"
        ),
    )
    parser.add_argument(
        "--scale-dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
        help="Dtype for weight_scale/weight_offset (default: bfloat16)",
    )
    parser.add_argument(
        "--max-shard-size-bytes",
        type=int,
        default=4 * 1024**3,
        help="Maximum output safetensors shard size in bytes (default: 4GiB)",
    )
    parser.add_argument(
        "--exclude-regex",
        action="append",
        default=[],
        help="Regex of raw checkpoint weight names to keep in BF16 (repeatable)",
    )
    parser.add_argument(
        "--exclude-blocks",
        default="",
        help="Comma-separated decoder block indices to keep in BF16",
    )
    parser.add_argument("--dry-run", action="store_true", help="Plan only; do not write files")
    parser.add_argument("--overwrite", action="store_true", help="Replace a non-empty output directory")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        groups = parse_groups(args.groups)
        scale_dtype = {
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[args.scale_dtype]
        exclude_blocks = frozenset(
            int(part) for part in args.exclude_blocks.split(",") if part.strip()
        )
        regex = tuple(re.compile(pattern) for pattern in args.exclude_regex)
        result = convert_checkpoint(
            args.input_dir,
            args.output_dir,
            groups=groups,
            scale_dtype=scale_dtype,
            max_shard_bytes=args.max_shard_size_bytes,
            exclude_regex=regex,
            exclude_blocks=exclude_blocks,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
            verbose=not args.quiet,
        )
    except (ConversionError, ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
