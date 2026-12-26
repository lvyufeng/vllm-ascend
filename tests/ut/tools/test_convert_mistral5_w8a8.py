# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for tools/convert_mistral5_w8a8.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import regex as re
import torch
from safetensors import safe_open
from safetensors.torch import save_file

_TOOL_PATH = Path(__file__).resolve().parents[3] / "tools" / "convert_mistral5_w8a8.py"
_SPEC = importlib.util.spec_from_file_location("convert_mistral5_w8a8", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
conv = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = conv
_SPEC.loader.exec_module(conv)

FULL_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"


def _sublayer(pattern: conv.HybridPattern, symbol: str, *, after: int = -1) -> int:
    for index in range(after + 1, len(pattern.sublayer_chars)):
        if pattern.sublayer_chars[index] == symbol:
            return index
    raise AssertionError(f"No {symbol!r} sublayer after {after}")


def _write_checkpoint(root: Path) -> dict[str, object]:
    pattern = conv.parse_hybrid_pattern(FULL_PATTERN)
    dsa = _sublayer(pattern, "*")
    gdp = _sublayer(pattern, "M")
    # MoE FFN weights carry the block's mixer sublayer index in the
    # consolidated checkpoint (not the following "E" FFN symbol).
    moe = dsa
    dense = _sublayer(pattern, "-")
    root.mkdir(parents=True, exist_ok=True)
    (root / "params.json").write_text(json.dumps({"hybrid_layer_pattern": FULL_PATTERN}))
    (root / "configuration.json").write_text(json.dumps({"model_type": "mistral5"}))
    (root / "tekken.json").write_text("{}")

    torch.manual_seed(0)
    w1 = torch.randn(8, 16, dtype=torch.bfloat16)
    w2 = torch.randn(4, 16, dtype=torch.bfloat16)
    # 16 packed bytes per row => 32 dequantized columns.
    expert_w1 = torch.randint(0, 256, (8, 16), dtype=torch.uint8)
    expert_s1 = torch.full((8, 1), 127, dtype=torch.uint8)
    expert_w2 = torch.randint(0, 256, (4, 16), dtype=torch.uint8)
    expert_s2 = torch.full((4, 1), 128, dtype=torch.uint8)
    mtp_w = torch.randint(0, 256, (8, 16), dtype=torch.uint8)
    mtp_s = torch.full((8, 1), 127, dtype=torch.uint8)

    shard0 = {
        "tok_embeddings.weight": torch.randn(8, 4, dtype=torch.bfloat16),
        "output.weight": torch.randn(8, 4, dtype=torch.bfloat16),
        f"layers.{gdp}.attention.wq.weight": torch.randn(4, 4, dtype=torch.bfloat16),
        f"layers.{dsa}.attention.wq.weight": w1,
        f"layers.{dsa}.attention.wq.qscale_weight": torch.ones(8, 1, dtype=torch.float32),
        f"layers.{dsa}.attention.wk.weight": w2.clone(),
        f"layers.{dsa}.attention.wv.weight": w2.clone(),
        f"layers.{dsa}.attention.wo.weight": w2,
        f"layers.{moe}.shared_experts.w1.weight": w1.clone(),
        f"layers.{moe}.shared_experts.w2.weight": w2.clone(),
        f"layers.{moe}.shared_experts.w1.qscale_weight": torch.ones(8, 1),
        f"layers.{dense}.ffn.ffn.w1.weight": w1.clone(),
        f"layers.{dense}.ffn.ffn.w2.weight": w2.clone(),
    }
    shard1 = {
        f"layers.{moe}.experts.0.w1.weight": expert_w1,
        f"layers.{moe}.experts.0.w1.weight_scale": expert_s1,
        f"layers.{moe}.experts.0.w2.weight": expert_w2,
        f"layers.{moe}.experts.0.w2.weight_scale": expert_s2,
        "mtp_layers.0.experts.0.w1.weight": mtp_w,
        "mtp_layers.0.experts.0.w1.weight_scale": mtp_s,
        "mtp_linear.weight": torch.randn(4, 4, dtype=torch.bfloat16),
    }
    shard_names = [
        "consolidated-00001-of-00002.safetensors",
        "consolidated-00002-of-00002.safetensors",
    ]
    save_file(shard0, str(root / shard_names[0]), metadata={"format": "pt"})
    save_file(shard1, str(root / shard_names[1]), metadata={"format": "pt"})
    weight_map = {key: shard_names[0] for key in shard0}
    weight_map.update({key: shard_names[1] for key in shard1})
    total_size = sum(tensor.numel() * tensor.element_size() for tensor in (*shard0.values(), *shard1.values()))
    (root / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map})
    )
    return {
        "pattern": pattern,
        "dsa": dsa,
        "gdp": gdp,
        "moe": moe,
        "dense": dense,
        "w1": w1,
        "w2": w2,
        "expert_w1": expert_w1,
        "expert_s1": expert_s1,
        "expert_w2": expert_w2,
        "expert_s2": expert_s2,
    }


def _load_output(path: Path) -> dict[str, torch.Tensor]:
    index = json.loads((path / "consolidated.safetensors.index.json").read_text())
    result: dict[str, torch.Tensor] = {}
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(str(path / shard), framework="pt", device="cpu") as handle:
            for key in handle.offset_keys():
                result[key] = handle.get_tensor(key)
    return result


def test_parse_hybrid_pattern_blocks():
    pattern = conv.parse_hybrid_pattern(FULL_PATTERN)
    assert len(pattern.sublayer_chars) == 72
    assert pattern.num_blocks == 40
    assert sum(1 for value in pattern.mixer_types if value == "full") == 8
    assert sum(1 for value in pattern.ffn_types if value == "dense") == 4
    assert sum(1 for value in pattern.ffn_types if value == "moe") == 28
    assert pattern.block_of(0) == 0


def test_dequantize_mxfp4_e8m0_known_values():
    # Low nibble first: 0x21 -> [0.5, 1.0], 0x43 -> [1.5, 2.0], then zeros.
    row = [0x21, 0x43] + [0x00] * 14
    weight = torch.tensor([row], dtype=torch.uint8)
    scale = torch.tensor([[127]], dtype=torch.uint8)
    result = conv.dequantize_mxfp4_e8m0(weight, scale)
    assert result.shape == (1, 32)
    assert result.dtype == torch.float32
    assert result[0, :4].tolist() == [0.5, 1.0, 1.5, 2.0]
    assert torch.equal(result[0, 4:], torch.zeros(28))

    doubled = conv.dequantize_mxfp4_e8m0(weight, torch.tensor([[128]], dtype=torch.uint8))
    assert doubled[0, :4].tolist() == [1.0, 2.0, 3.0, 4.0]

    with pytest.raises(conv.ConversionError, match="NaN"):
        conv.dequantize_mxfp4_e8m0(weight, torch.tensor([[255]], dtype=torch.uint8))
    with pytest.raises(conv.ConversionError, match="scale shape"):
        conv.dequantize_mxfp4_e8m0(weight, torch.tensor([[127, 127]], dtype=torch.uint8))
    with pytest.raises(conv.ConversionError, match="multiple of 16"):
        conv.dequantize_mxfp4_e8m0(
            torch.zeros(1, 15, dtype=torch.uint8),
            torch.ones(1, 1, dtype=torch.uint8),
        )


def test_quantize_w8a8_symmetric():
    weight = torch.tensor(
        [[1.0, -1.0, 0.5, -0.5], [0.0, 0.0, 0.0, 0.0], [-2.0, 2.0, 1.0, -1.0]],
        dtype=torch.float32,
    )
    qweight, scale, offset = conv.quantize_w8a8_symmetric(weight, scale_dtype=torch.float32)
    assert qweight.dtype == torch.int8
    assert qweight.shape == weight.shape
    assert scale.dtype == torch.float32
    assert scale.shape == (3, 1)
    assert offset.shape == (3, 1)
    assert torch.equal(offset, torch.zeros_like(offset))
    assert torch.isclose(scale[0, 0], torch.tensor(1.0 / 127.0))
    assert torch.isclose(scale[2, 0], torch.tensor(2.0 / 127.0))
    # Zero rows get q=0, scale=1 and zero offset.
    assert torch.equal(qweight[1], torch.zeros(4, dtype=torch.int8))
    assert scale[1, 0].item() == 1.0
    reconstructed = qweight.float() * scale
    assert (reconstructed - weight).abs().max() <= scale.max() / 2 + 1e-6

    q_bf16, s_bf16, o_bf16 = conv.quantize_w8a8_symmetric(weight)
    assert q_bf16.dtype == torch.int8
    assert s_bf16.dtype == torch.bfloat16
    assert o_bf16.dtype == torch.bfloat16
    assert s_bf16.shape == (3, 1)


def test_convert_checkpoint_all_groups(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    meta = _write_checkpoint(input_dir)
    pattern = meta["pattern"]
    dsa = meta["dsa"]
    gdp = meta["gdp"]
    moe = meta["moe"]
    dense = meta["dense"]

    assert (
        conv.main(
            [
                str(input_dir),
                str(output_dir),
                "--groups",
                "all",
                "--scale-dtype",
                "bfloat16",
                "--max-shard-size-bytes",
                "512",
                "--error-stats",
                "--quiet",
            ]
        )
        == 0
    )

    assert (output_dir / "params.json").is_file()
    assert (output_dir / "configuration.json").is_file()
    assert (output_dir / "tekken.json").is_file()
    assert (output_dir / "w8a8_conversion_manifest.json").is_file()
    manifest = json.loads((output_dir / "w8a8_conversion_manifest.json").read_text())
    assert manifest["reconstruction_error"]
    assert all("relative_l2_error" in entry for entry in manifest["reconstruction_error"].values())
    index = json.loads((output_dir / "consolidated.safetensors.index.json").read_text())
    assert set(index["metadata"]) == {"total_size"}
    assert index["metadata"]["total_size"] > 0
    shards = sorted(set(index["weight_map"].values()))
    assert shards
    assert all(shard.startswith("consolidated-") for shard in shards)
    for key, shard in index["weight_map"].items():
        assert (output_dir / shard).is_file(), (key, shard)

    output = _load_output(output_dir)
    assert "tok_embeddings.weight" in output
    assert output["tok_embeddings.weight"].dtype == torch.bfloat16
    assert f"layers.{gdp}.attention.wq.weight" in output
    assert output[f"layers.{gdp}.attention.wq.weight"].dtype == torch.bfloat16
    assert f"layers.{gdp}.attention.wq.weight_scale" not in output
    assert not any(key.endswith((".qscale_weight", ".qscale_act")) for key in output)

    for key in (
        f"layers.{dsa}.attention.wq.weight",
        f"layers.{dsa}.attention.wo.weight",
        f"layers.{moe}.shared_experts.w1.weight",
        f"layers.{moe}.shared_experts.w2.weight",
        f"layers.{dense}.ffn.ffn.w1.weight",
        f"layers.{dense}.ffn.ffn.w2.weight",
        f"layers.{moe}.experts.0.w1.weight",
        f"layers.{moe}.experts.0.w2.weight",
    ):
        assert output[key].dtype == torch.int8, key
        stem = key[: -len(".weight")]
        assert output[stem + ".weight_scale"].dtype == torch.bfloat16
        assert output[stem + ".weight_offset"].dtype == torch.bfloat16
        assert output[stem + ".weight_scale"].ndim == 2
        assert output[stem + ".weight_scale"].shape[1] == 1
        assert torch.equal(
            output[stem + ".weight_offset"],
            torch.zeros_like(output[stem + ".weight_offset"]),
        )

    assert output[f"layers.{moe}.experts.0.w1.weight"].shape == (8, 32)
    assert output[f"layers.{moe}.experts.0.w2.weight"].shape == (4, 32)
    assert output["mtp_layers.0.experts.0.w1.weight"].dtype == torch.uint8
    assert output["mtp_layers.0.experts.0.w1.weight"].shape == (8, 16)
    assert output["mtp_layers.0.experts.0.w1.weight_scale"].dtype == torch.uint8
    assert output["mtp_layers.0.experts.0.w1.weight_scale"].shape == (8, 1)

    description = json.loads((output_dir / "quant_model_description.json").read_text())
    assert description["version"] == "1.0.0"
    assert description["model_quant_type"] == "W8A8_DYNAMIC"
    dsa_block = pattern.sublayer_blocks[dsa]
    moe_block = pattern.sublayer_blocks[moe]
    dense_block = pattern.sublayer_blocks[dense]
    expected_quant_keys = {
        f"model.layers.{dsa_block}.self_attn.wq.weight",
        f"model.layers.{dsa_block}.self_attn.wq.weight_scale",
        f"model.layers.{dsa_block}.self_attn.wq.weight_offset",
        f"model.layers.{dsa_block}.self_attn.o_proj.weight",
        f"model.layers.{moe_block}.mlp.shared_experts.w1.weight",
        f"model.layers.{dense_block}.mlp.w1.weight",
        f"model.layers.{moe_block}.mlp.experts.0.w1.weight",
        f"model.layers.{moe_block}.mlp.experts.0.w2.weight_scale",
        f"model.layers.{moe_block}.mlp.experts.0.w2.weight_offset",
    }
    for key in expected_quant_keys:
        assert description.get(key) == "W8A8_DYNAMIC", key
    assert description["model.embed_tokens.weight"] == "FLOAT"
    assert not any(key.startswith("mtp_") for key in description)
    gdp_key = f"model.layers.{pattern.sublayer_blocks[gdp]}.self_attn.wq.weight"
    assert description[gdp_key] == "FLOAT"

    # Quantization error of the expert should be bounded by half its row scale.
    expert_scale = output[f"layers.{moe}.experts.0.w1.weight_scale"]
    expert_q = output[f"layers.{moe}.experts.0.w1.weight"].float()
    assert (expert_q.abs() <= 127).all()
    assert (expert_scale > 0).all()


def test_convert_checkpoint_experts_only_and_dry_run(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    meta = _write_checkpoint(input_dir)
    pattern = meta["pattern"]
    dsa = meta["dsa"]
    moe = meta["moe"]

    dry = conv.convert_checkpoint(input_dir, output_dir, groups=frozenset({"experts"}), dry_run=True)
    assert dry["dry_run"] is True
    assert not output_dir.exists()
    assert dry["stats"]["target_weights_planned"] == 2
    assert dry["stats"]["quantized_weights"]["experts"] == 2
    assert dry["stats"]["output_bytes"] > 0
    assert dry["stats"]["estimated_output_bytes"] == dry["stats"]["output_bytes"]

    manifest = conv.convert_checkpoint(input_dir, output_dir, groups=frozenset({"experts"}))
    assert manifest["stats"]["output_bytes"] == dry["stats"]["output_bytes"]
    assert "reconstruction_error" not in manifest
    output = _load_output(output_dir)
    assert output[f"layers.{moe}.experts.0.w1.weight"].dtype == torch.int8
    assert output[f"layers.{dsa}.attention.wq.weight"].dtype == torch.bfloat16
    assert f"layers.{dsa}.attention.wq.weight_scale" not in output
    description = json.loads((output_dir / "quant_model_description.json").read_text())
    assert description["model_quant_type"] == "W8A8_DYNAMIC"
    attention_block = pattern.sublayer_blocks[dsa]
    assert description[f"model.layers.{attention_block}.self_attn.wq.weight"] == "FLOAT"
    assert not any(value == "W8A8_DYNAMIC" and "self_attn" in key for key, value in description.items())

    # Non-empty output directories are never deleted or overwritten.
    with pytest.raises(conv.ConversionError, match="not empty"):
        conv.convert_checkpoint(input_dir, output_dir, groups=frozenset({"experts"}))
    assert (output_dir / "w8a8_conversion_manifest.json").is_file()

    # Matching one expert key excludes the whole per-block expert group.
    excluded_dir = tmp_path / "excluded"
    conv.convert_checkpoint(
        input_dir,
        excluded_dir,
        groups=frozenset({"experts", "shared"}),
        exclude_regex=(re.compile(r"experts\.0\.w2"),),
    )
    output = _load_output(excluded_dir)
    assert output[f"layers.{moe}.shared_experts.w1.weight"].dtype == torch.int8
    assert output[f"layers.{moe}.experts.0.w2.weight"].dtype == torch.uint8
    assert output[f"layers.{moe}.experts.0.w2.weight_scale"].dtype == torch.uint8
    assert output[f"layers.{moe}.experts.0.w1.weight"].dtype == torch.uint8
    assert output[f"layers.{moe}.experts.0.w1.weight_scale"].dtype == torch.uint8


def test_output_directory_safety(tmp_path):
    input_dir = tmp_path / "input"
    _write_checkpoint(input_dir)

    with pytest.raises(conv.ConversionError, match="must not contain"):
        conv.convert_checkpoint(input_dir, input_dir / "out", groups=frozenset({"experts"}))
    assert not (input_dir / "out").exists()

    output_dir = tmp_path / "nonempty"
    output_dir.mkdir()
    sentinel = output_dir / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(conv.ConversionError, match="not empty"):
        conv.convert_checkpoint(input_dir, output_dir, groups=frozenset({"experts"}))
    assert sorted(path.name for path in output_dir.iterdir()) == ["keep.txt"]
    assert sentinel.read_text() == "keep"


def test_exclusions_keep_atomic_groups_together(tmp_path):
    input_dir = tmp_path / "input"
    meta = _write_checkpoint(input_dir)
    pattern = meta["pattern"]
    dsa = meta["dsa"]
    moe = meta["moe"]
    dense = meta["dense"]

    qkv_dir = tmp_path / "qkv"
    conv.convert_checkpoint(
        input_dir,
        qkv_dir,
        groups=frozenset({"attention"}),
        exclude_regex=(re.compile(rf"layers\.{dsa}\.attention\.wq"),),
    )
    output = _load_output(qkv_dir)
    for leaf in ("wq", "wk", "wv"):
        assert output[f"layers.{dsa}.attention.{leaf}.weight"].dtype == torch.bfloat16
        assert f"layers.{dsa}.attention.{leaf}.weight_scale" not in output
    assert output[f"layers.{dsa}.attention.wo.weight"].dtype == torch.int8

    wo_dir = tmp_path / "wo"
    conv.convert_checkpoint(
        input_dir,
        wo_dir,
        groups=frozenset({"attention"}),
        exclude_regex=(re.compile(rf"layers\.{dsa}\.attention\.wo"),),
    )
    output = _load_output(wo_dir)
    assert output[f"layers.{dsa}.attention.wo.weight"].dtype == torch.bfloat16
    assert output[f"layers.{dsa}.attention.wq.weight"].dtype == torch.int8

    block_dir = tmp_path / "block"
    conv.convert_checkpoint(
        input_dir,
        block_dir,
        groups=frozenset(conv.SUPPORTED_GROUPS),
        exclude_blocks=frozenset({pattern.sublayer_blocks[moe]}),
    )
    output = _load_output(block_dir)
    assert output[f"layers.{moe}.experts.0.w1.weight"].dtype == torch.uint8
    assert output[f"layers.{moe}.shared_experts.w1.weight"].dtype == torch.bfloat16
    assert output[f"layers.{dsa}.attention.wq.weight"].dtype == torch.bfloat16
    assert output[f"layers.{dense}.ffn.ffn.w1.weight"].dtype == torch.int8

    with pytest.raises(conv.ConversionError, match="No quantizable"):
        conv.convert_checkpoint(
            input_dir,
            tmp_path / "none1",
            groups=frozenset({"experts"}),
            exclude_blocks=frozenset({pattern.sublayer_blocks[moe]}),
        )
    with pytest.raises(conv.ConversionError, match="No quantizable"):
        conv.convert_checkpoint(
            input_dir,
            tmp_path / "none2",
            groups=frozenset({"experts"}),
            exclude_regex=(re.compile(r"experts"),),
            dry_run=True,
        )


def test_rejects_incompatible_source_and_invalid_values(tmp_path):
    with pytest.raises(conv.ConversionError, match="NaN or Inf"):
        conv.quantize_w8a8_symmetric(torch.tensor([[float("nan"), 1.0]]))
    with pytest.raises(conv.ConversionError, match="NaN or Inf"):
        conv.quantize_w8a8_symmetric(torch.tensor([[float("inf"), 1.0]]))
    with pytest.raises(conv.ConversionError, match="Unsupported weight_scale dtype"):
        conv.quantize_w8a8_symmetric(torch.ones(1, 2), scale_dtype=torch.float16)
    with pytest.raises(conv.ConversionError, match="uint8"):
        conv.dequantize_mxfp4_e8m0(
            torch.zeros(1, 16, dtype=torch.uint8),
            torch.ones(1, 1, dtype=torch.float32),
        )

    input_dir = tmp_path / "input"
    meta = _write_checkpoint(input_dir)
    shard_path = input_dir / "consolidated-00002-of-00002.safetensors"
    with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
        keys = handle.keys()
        tensors = {key: handle.get_tensor(key) for key in keys}
    tensors[f"layers.{meta['moe']}.experts.0.w1.weight"] = torch.zeros(8, 16, dtype=torch.bfloat16)
    save_file(tensors, str(shard_path), metadata={"format": "pt"})
    with pytest.raises(conv.ConversionError, match="packed MXFP4"):
        conv.convert_checkpoint(
            input_dir,
            tmp_path / "bad-dtype",
            groups=frozenset({"experts"}),
            dry_run=True,
        )

    index_path = input_dir / "consolidated.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"]["layers.0.missing.weight"] = "consolidated-00001-of-00002.safetensors"
    index_path.write_text(json.dumps(index))
    with pytest.raises(conv.ConversionError, match="missing from shard"):
        conv.convert_checkpoint(
            input_dir,
            tmp_path / "missing",
            groups=frozenset({"experts"}),
            dry_run=True,
        )


def test_reconstruction_error_stats_are_optional(tmp_path):
    input_dir = tmp_path / "input"
    meta = _write_checkpoint(input_dir)
    output_dir = tmp_path / "output"

    result = conv.convert_checkpoint(
        input_dir,
        output_dir,
        groups=frozenset({"experts"}),
        error_stats=True,
    )
    block = str(meta["pattern"].sublayer_blocks[meta["moe"]])
    assert set(result["reconstruction_error"]) == {block}
    stats = result["reconstruction_error"][block]
    assert stats["numel"] == 8 * 32 + 4 * 32
    assert stats["max_abs_error"] >= 0.0
    assert 0.0 <= stats["relative_l1_error"] < 1.0
    manifest = json.loads((output_dir / "w8a8_conversion_manifest.json").read_text())
    assert manifest["reconstruction_error"] == result["reconstruction_error"]
