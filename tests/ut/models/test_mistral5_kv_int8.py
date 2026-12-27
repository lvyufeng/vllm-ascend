# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the Nano sparse MQA INT8 (C8) KV cache."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.kv_cache_planning import _get_kv_cache_groups_uniform_page_size, unify_kv_cache_spec_page_size
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.models.mistral5 import sparse_mqa
from vllm_ascend.models.mistral5.config import Mistral5NanoConfig
from vllm_ascend.worker.v2 import attn_utils


def _cache_spec(**overrides):
    kwargs = dict(
        block_size=128,
        num_kv_heads=1,
        head_size=256,
        head_size_v=256,
        dtype=torch.int8,
    )
    kwargs.update(overrides)
    return sparse_mqa.AscendMistral5SparseMQACacheSpec(**kwargs)


class TestSparseMQAInt8Cache(unittest.TestCase):
    def test_cache_layout_keeps_indexer_bf16_and_counts_scales(self):
        spec = _cache_spec()
        self.assertEqual(spec.state_content_size_bytes, 528 + 128 * 2)
        self.assertEqual(spec.page_size_bytes, 128 * (528 + 128 * 2))
        shapes, dtypes = spec.get_packed_cache_layout(128)
        self.assertEqual(shapes, ((128, 1, 528), (128, 1, 128)))
        self.assertEqual(dtypes, (torch.int8, torch.bfloat16))
        runtime_shapes, runtime_dtypes = sparse_mqa.AscendMistral5SparseMQABackend.get_runtime_shapes_and_dtypes(
            spec, 5, kernel_block_size=128
        )
        self.assertEqual(runtime_shapes, ((5, 128, 1, 528), (5, 128, 1, 128)))
        self.assertEqual(runtime_dtypes, (torch.int8, torch.bfloat16))
        self.assertIn("int8", sparse_mqa.AscendMistral5SparseMQABackend.supported_kv_cache_dtypes)

        with self.assertRaisesRegex(ValueError, "one KV head"):
            self.assertEqual(_cache_spec(num_kv_heads=2).state_content_size_bytes, 0)
        with self.assertRaisesRegex(ValueError, "head_dim 256"):
            _cache_spec(head_size=128).get_packed_cache_layout(128)

    def test_customize_spec_maps_scheduler_int8_to_packed_layout(self):
        base = AttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=256,
            head_size_v=256,
            dtype=torch.int8,
        )
        spec = sparse_mqa.AscendMistral5SparseMQABackend.customize_spec(base)
        self.assertIsInstance(spec, sparse_mqa.AscendMistral5SparseMQACacheSpec)
        self.assertTrue(spec.is_int8())
        self.assertEqual(spec.state_content_size_bytes, 784)
        self.assertEqual(spec.page_size_bytes, 128 * 784)

    def test_allocator_views_are_contiguous_with_expected_strides(self):
        spec = _cache_spec()
        raw = torch.zeros(2 * spec.page_size_bytes, dtype=torch.int8)
        main, indexer = attn_utils._reshape_packed_attention_cache(raw, spec, 128, True)
        self.assertEqual(main.shape, (2, 128, 1, 528))
        self.assertEqual(main.dtype, torch.int8)
        self.assertTrue(main.is_contiguous())
        self.assertEqual(main.stride(), (128 * 528, 528, 528, 1))
        self.assertEqual(indexer.shape, (2, 128, 1, 128))
        self.assertEqual(indexer.dtype, torch.bfloat16)
        self.assertTrue(indexer.is_contiguous())
        self.assertEqual(indexer.storage_offset(), 2 * 128 * 528 // 2)

    def test_bf16_layout_is_unchanged(self):
        spec = _cache_spec(dtype=torch.bfloat16)
        self.assertEqual(spec.state_content_size_bytes, 1280)
        shapes, dtypes = spec.get_packed_cache_layout(128)
        self.assertEqual(shapes, ((128, 1, 512), (128, 1, 128)))
        self.assertEqual(dtypes, (torch.bfloat16, torch.bfloat16))

    def test_quantize_dequantize_matches_bf16_reference(self):
        torch.manual_seed(1234)
        tokens = 32
        key = torch.randn(tokens, 1, 256, dtype=torch.bfloat16)
        value = torch.randn(tokens, 1, 256, dtype=torch.bfloat16)
        key[0].zero_()
        value[0].zero_()
        key[1, 0, 0] = 100.0
        rows = torch.cat((key.reshape(tokens, 256), value.reshape(tokens, 256)), dim=-1)
        quantized, scales = sparse_mqa._quantize_sparse_mqa_rows_int8(rows)
        self.assertEqual(quantized.shape, (tokens, 512))
        self.assertEqual(quantized.dtype, torch.int8)
        self.assertEqual(scales.shape, (tokens, 4))
        self.assertEqual(scales.dtype, torch.float32)
        self.assertTrue(torch.isfinite(scales).all())
        self.assertTrue((scales > 0).all())

        packed = sparse_mqa.pack_sparse_mqa_kv_int8(quantized, scales)
        self.assertEqual(packed.shape, (tokens, 528))
        self.assertEqual(packed.dtype, torch.int8)
        self.assertTrue(torch.equal(packed[:, :512].view(torch.int8), quantized))
        self.assertTrue(torch.equal(packed[:, 512:].contiguous().view(torch.float32), scales))
        payload, unpacked_scales = sparse_mqa.unpack_sparse_mqa_kv_int8(packed)
        self.assertTrue(torch.equal(payload, quantized))
        self.assertTrue(torch.equal(unpacked_scales, scales))

        dequantized = (payload.float().reshape(tokens, 4, 128) * unpacked_scales.reshape(tokens, 4, 1)).reshape(
            tokens, 512
        )
        reference = rows.float()
        error = (dequantized - reference).abs().reshape(tokens, 4, 128)
        # Symmetric rounding to nearest leaves at most half an INT8 step.
        self.assertTrue((error <= unpacked_scales.reshape(tokens, 4, 1) / 2 + 1e-5).all())
        self.assertTrue(torch.equal(dequantized[0], torch.zeros(512)))
        self.assertLess((dequantized - reference).abs().mean().item() / reference.abs().mean().item(), 0.01)

    def test_scale_view_layout_and_stride(self):
        cache = torch.zeros(2, 4, 1, 528, dtype=torch.int8)
        scale_view = sparse_mqa.sparse_mqa_int8_scale_view(cache)
        self.assertEqual(scale_view.shape, (2, 4, 1, 4))
        self.assertEqual(scale_view.dtype, torch.float32)
        self.assertEqual(scale_view.stride(0), 4 * 132)
        self.assertEqual(scale_view.stride(1), 132)
        self.assertEqual(scale_view.stride(-1), 1)
        self.assertEqual(scale_view.storage_offset(), 128)

        expected = torch.tensor([1.0, -2.0, 3.5, -4.25], dtype=torch.float32)
        scale_view[1, 2, 0] = expected
        row_slot = 1 * 4 + 2
        raw_row = cache.view(-1, 528)[row_slot]
        self.assertTrue(torch.equal(raw_row[:512], torch.zeros(512, dtype=torch.int8)))
        self.assertTrue(torch.equal(raw_row[512:].contiguous().view(torch.float32), expected))
        self.assertTrue(torch.equal(raw_row[512:], expected.view(torch.int8)))

        with self.assertRaisesRegex(ValueError, "last dim"):
            sparse_mqa.sparse_mqa_int8_scale_view(torch.zeros(2, 4, 1, 520, dtype=torch.int8))
        misaligned = torch.zeros(2 * 4 * 528 + 1, dtype=torch.int8)[1:].view(2, 4, 1, 528)
        with self.assertRaisesRegex(ValueError, "aligned"):
            sparse_mqa.sparse_mqa_int8_scale_view(misaligned)

    def test_cache_write_boundaries_and_slot_filtering(self):
        torch.manual_seed(5)
        cache = torch.full((2, 4, 1, 528), 0x5A, dtype=torch.int8)
        indexer = torch.full((2, 4, 1, 128), -3.0, dtype=torch.bfloat16)
        tokens = 7
        key = torch.randn(tokens, 1, 256, dtype=torch.bfloat16)
        value = torch.randn(tokens, 1, 256, dtype=torch.bfloat16)
        indexer_key = torch.randn(tokens, 128, dtype=torch.bfloat16)
        slots = torch.tensor([0, 3, 4, 7, -1, 8, 2], dtype=torch.int32)

        sparse_mqa._write_sparse_mqa_int8_cache(key, value, indexer_key, cache, indexer, slots, tokens)

        rows = torch.cat((key.reshape(tokens, 256), value.reshape(tokens, 256)), dim=-1)
        quantized, scales = sparse_mqa._quantize_sparse_mqa_rows_int8(rows)
        packed = sparse_mqa.pack_sparse_mqa_kv_int8(quantized, scales)
        expected_cache = torch.full_like(cache, 0x5A)
        expected_indexer = torch.full_like(indexer, -3.0)
        for token, slot in ((0, 0), (1, 3), (2, 4), (3, 7), (6, 2)):
            block, offset = divmod(slot, 4)
            expected_cache[block, offset, 0] = packed[token]
            expected_indexer[block, offset, 0] = indexer_key[token]
        self.assertTrue(torch.equal(cache, expected_cache))
        self.assertTrue(torch.equal(indexer, expected_indexer))

        # Zero tokens and invalid-only slots are no-ops.
        before_cache, before_indexer = cache.clone(), indexer.clone()
        sparse_mqa._write_sparse_mqa_int8_cache(key, value, indexer_key, cache, indexer, slots, 0)
        sparse_mqa._write_sparse_mqa_int8_cache(
            key[:2], value[:2], indexer_key[:2], cache, indexer, torch.tensor([-1, 99], dtype=torch.int32), 2
        )
        self.assertTrue(torch.equal(cache, before_cache))
        self.assertTrue(torch.equal(indexer, before_indexer))

        # Block boundaries map logical slots 3 -> (0, 3) and 4 -> (1, 0).
        block_table = torch.tensor([[0, 1]], dtype=torch.int32)
        req_key, req_value = sparse_mqa._dequantize_sparse_mqa_selected_rows_cpu(cache, block_table[0], 8)
        self.assertEqual(req_key.shape, (8, 256))
        for token, slot in ((0, 0), (1, 3), (2, 4), (3, 7), (6, 2)):
            expected = (quantized[token].float().reshape(4, 128) * scales[token].reshape(4, 1)).reshape(512).bfloat16()
            self.assertTrue(torch.equal(req_key[slot], expected[:256]))
            self.assertTrue(torch.equal(req_value[slot], expected[256:]))

    def test_c8_forward_dispatches_quantized_attention_and_keeps_indexer(self):
        torch.manual_seed(9)
        tokens, blocks, block_size = 3, 2, 4
        impl = sparse_mqa.AscendMistral5SparseMQABackendImpl(
            num_heads=16, head_size=256, scale=16**-0.5, num_kv_heads=1, kv_cache_dtype="int8"
        )
        query = torch.randn(tokens, 16, 256, dtype=torch.bfloat16)
        key = torch.randn(tokens, 1, 256, dtype=torch.bfloat16)
        value = torch.randn(tokens, 1, 256, dtype=torch.bfloat16)
        main_cache = torch.zeros(blocks, block_size, 1, 528, dtype=torch.int8)
        indexer_cache = torch.zeros(blocks, block_size, 1, 128, dtype=torch.bfloat16)
        output = torch.zeros(tokens, 16, 256, dtype=torch.bfloat16)
        metadata = SimpleNamespace(
            num_actual_tokens=tokens,
            query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
            seq_lens=torch.tensor([tokens], dtype=torch.int32),
            block_tables=torch.tensor([[0, 1]], dtype=torch.int32),
            slot_mapping=torch.tensor([0, 1, 2], dtype=torch.int32),
        )
        impl._pending_indexer = (
            torch.randn(tokens, 4, 128, dtype=torch.bfloat16),
            torch.randn(tokens, 128, dtype=torch.bfloat16),
            torch.randn(tokens, 4, dtype=torch.float32),
        )
        quant_result = torch.ones(tokens, 16, 512, dtype=torch.bfloat16)
        quant_attention = Mock(return_value=(quant_result, torch.empty(0), torch.empty(0)))
        plain_attention = Mock()
        indexer = Mock(return_value=(torch.zeros(tokens, 1, 2, dtype=torch.int32), None))
        with (
            patch.object(sparse_mqa.torch_npu, "npu_lightning_indexer", indexer),
            patch.object(
                torch.ops._C_ascend,
                "npu_kv_quant_sparse_flash_attention_vllm",
                quant_attention,
                create=True,
            ),
            patch.object(torch.ops._C_ascend, "npu_sparse_flash_attention", plain_attention, create=True),
        ):
            result = impl.forward(None, query, key, value, (main_cache, indexer_cache), metadata, output=output)
        self.assertIs(result, output)
        quant_attention.assert_called_once()
        plain_attention.assert_not_called()
        indexer.assert_called_once()
        kwargs = quant_attention.call_args.kwargs
        self.assertIs(kwargs["key"], main_cache)
        self.assertIs(kwargs["value"], main_cache)
        self.assertEqual(kwargs["key_quant_mode"], 2)
        self.assertEqual(kwargs["value_quant_mode"], 2)
        self.assertEqual(kwargs["quant_scale_repo_mode"], 1)
        self.assertEqual(kwargs["tile_size"], 128)
        self.assertEqual(kwargs["rope_head_dim"], 0)
        self.assertEqual(kwargs["layout_kv"], "PA_BSND")
        self.assertEqual(kwargs["sparse_mode"], 3)
        self.assertEqual(kwargs["attention_mode"], 2)
        self.assertFalse(kwargs["return_softmax_lse"])
        self.assertIs(indexer.call_args.kwargs["key"], indexer_cache)
        self.assertEqual(indexer.call_args.kwargs["key"].dtype, torch.bfloat16)
        self.assertTrue(torch.equal(output, torch.ones_like(output)))
        self.assertTrue((main_cache[0, 0, 0] != 0).any())
        self.assertTrue((indexer_cache[0, 0, 0] != 0).any())
        self.assertIsNone(impl._pending_indexer)

    def test_bf16_forward_stays_on_plain_path(self):
        tokens = 2
        impl = sparse_mqa.AscendMistral5SparseMQABackendImpl(
            num_heads=16, head_size=256, scale=16**-0.5, num_kv_heads=1, kv_cache_dtype="auto"
        )
        query = torch.randn(tokens, 16, 256, dtype=torch.bfloat16)
        key = torch.randn(tokens, 1, 256, dtype=torch.bfloat16)
        value = torch.randn(tokens, 1, 256, dtype=torch.bfloat16)
        main_cache = torch.zeros(1, 4, 1, 512, dtype=torch.bfloat16)
        indexer_cache = torch.zeros(1, 4, 1, 128, dtype=torch.bfloat16)
        metadata = SimpleNamespace(
            num_actual_tokens=tokens,
            query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
            seq_lens=torch.tensor([tokens], dtype=torch.int32),
            block_tables=torch.tensor([[0]], dtype=torch.int32),
            slot_mapping=torch.tensor([0, 1], dtype=torch.int32),
        )
        impl._pending_indexer = (
            torch.randn(tokens, 4, 128, dtype=torch.bfloat16),
            torch.randn(tokens, 128, dtype=torch.bfloat16),
            torch.randn(tokens, 4, dtype=torch.float32),
        )
        plain_attention = Mock(
            return_value=(torch.ones(tokens, 16, 512, dtype=torch.bfloat16), torch.empty(0), torch.empty(0))
        )
        quant_attention = Mock()
        write_plain = Mock()
        write_int8 = Mock()
        indexer = Mock(return_value=(torch.zeros(tokens, 1, 2, dtype=torch.int32), None))
        with (
            patch.object(sparse_mqa.torch_npu, "npu_lightning_indexer", indexer),
            patch.object(
                torch.ops._C_ascend,
                "npu_kv_quant_sparse_flash_attention_vllm",
                quant_attention,
                create=True,
            ),
            patch.object(
                torch.ops._C_ascend,
                "npu_sparse_flash_attention",
                plain_attention,
                create=True,
            ),
            patch.object(sparse_mqa, "_write_sparse_mqa_cache", write_plain),
            patch.object(sparse_mqa, "_write_sparse_mqa_int8_cache", write_int8),
        ):
            output = impl.forward(
                None,
                query,
                key,
                value,
                (main_cache, indexer_cache),
                metadata,
                output=torch.zeros(tokens, 16, 256, dtype=torch.bfloat16),
            )
        self.assertIsNotNone(output)
        write_plain.assert_called_once()
        write_int8.assert_not_called()
        plain_attention.assert_called_once()
        quant_attention.assert_not_called()

    def test_config_accepts_int8_and_rejects_other_kv_dtypes(self):
        def make_config(cache_dtype):
            return SimpleNamespace(
                model_config=SimpleNamespace(
                    enforce_eager=True,
                    hf_text_config=SimpleNamespace(ascend_index_topk=2048),
                ),
                compilation_config=SimpleNamespace(mode=None, cudagraph_mode=None),
                cache_config=SimpleNamespace(
                    enable_prefix_caching=False,
                    cache_dtype=cache_dtype,
                    mamba_cache_dtype="auto",
                    mamba_ssm_cache_dtype="auto",
                ),
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=8,
                    enable_expert_parallel=False,
                    data_parallel_size=1,
                    pipeline_parallel_size=1,
                    decode_context_parallel_size=1,
                    prefill_context_parallel_size=1,
                ),
                speculative_config=None,
            )

        for dtype in ("auto", "bfloat16", "int8"):
            config = make_config(dtype)
            Mistral5NanoConfig.verify_and_update_config(config)
            self.assertEqual(config.cache_config.mamba_ssm_cache_dtype, "float32")
            text_config = config.model_config.hf_text_config
            if dtype == "int8":
                # The packed hybrid block-size hook keys off index_topk.
                self.assertEqual(text_config.index_topk, text_config.ascend_index_topk)
            else:
                self.assertFalse(hasattr(text_config, "index_topk"))
        with self.assertRaisesRegex(ValueError, "BF16 or int8"):
            Mistral5NanoConfig.verify_and_update_config(make_config("fp8"))

    def test_packed_hybrid_sizing_keeps_128_token_blocks_and_shrinks_common_page(self):
        from vllm.models.mistral.common.layer_pattern import parse_hybrid_layer_pattern
        from vllm.models.mistral.mistral5.nvidia.model import Mistral5ForConditionalGeneration

        pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        mixers, _ = parse_hybrid_layer_pattern(pattern)
        config = SimpleNamespace(
            model_type="mistral5",
            num_hidden_layers=len(mixers),
            hybrid_layer_pattern=pattern,
            layer_types=None,
            ffn_layer_types=None,
            index_topk=2048,
            index_head_dim=128,
            dsa_fp8_indexer=False,
            index_topk_pattern=["F" if mixer == "full_attention" else "D" for mixer in mixers],
        )
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=config),
            cache_config=SimpleNamespace(block_size=128),
            speculative_config=None,
        )
        c8_spec = sparse_mqa.AscendMistral5SparseMQABackend.customize_spec(
            AttentionSpec(block_size=1, num_kv_heads=1, head_size=256, dtype=torch.int8)
        )
        self.assertEqual(c8_spec.page_size_bytes, 784)
        block_size = Mistral5ForConditionalGeneration.get_packed_hybrid_block_size(
            vllm_config, c8_spec.page_size_bytes, 123648, 128
        )
        self.assertEqual(block_size, 128)
        # The packed hook is what stops the generic hybrid alignment from
        # doubling the C8 block to 256 tokens (which let the BF16 MTP draft
        # page grow to 256 KiB and padded every page to it).
        config.index_topk = None
        self.assertIsNone(
            Mistral5ForConditionalGeneration.get_packed_hybrid_block_size(
                vllm_config, c8_spec.page_size_bytes, 123648, 128
            )
        )

    def test_private_planes_match_planner_and_do_not_alias_gdp(self):
        for dtype, page_bytes in ((torch.int8, 128 * 1024), (torch.bfloat16, 160 * 1024)):
            with self.subTest(dtype=dtype):
                self._check_split_allocation(dtype, page_bytes)

    @staticmethod
    def _hybrid_layers(dtype, state_block_size):
        full = FullAttentionManager.config()
        layers = {f"dsa.{index}": KVCacheLayerConfig(full, _cache_spec(dtype=dtype)) for index in range(8)}
        layers["mtp"] = KVCacheLayerConfig(
            full,
            AttentionSpec(block_size=128, num_kv_heads=1, head_size=256, head_size_v=256, dtype=torch.bfloat16),
            is_draft=True,
        )
        mamba = MambaSpec(shapes=((123648,),), dtypes=(torch.int8,), block_size=state_block_size)
        for index in range(32):
            layers[f"gdn.{index}"] = MambaManager.layer_config(
                mamba, enable_prefix_caching=False, num_speculative_blocks=3
            )
        return layers

    @staticmethod
    def _hybrid_runtime(length):
        return SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="pixtral"),
                hf_text_config=SimpleNamespace(model_type="mistral5"),
                original_max_model_len=length,
                max_model_len=length,
            ),
            cache_config=SimpleNamespace(
                get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
                prefix_cache_retention_interval=0,
                kv_cache_layout=KVCacheLayout.LBNHC,
                enable_extensible_kv_cache=False,
                num_gpu_blocks_override=None,
            ),
            max_in_flight_tokens=8192,
            parallel_config=SimpleNamespace(
                tensor_parallel_size=8, decode_context_parallel_size=1, pipeline_parallel_size=1
            ),
            kv_transfer_config=None,
            additional_config={},
            speculative_config=None,
            attention_config=SimpleNamespace(hisparse_config=None),
        )

    def test_admission_reserves_null_block_and_budgets_private_planes(self):
        # Plan only, without allocating a 1M cache or claiming kernel support.
        builder = AscendKVCacheConfigBuilder()
        for dtype, page_bytes in ((torch.int8, 128 * 1024), (torch.bfloat16, 160 * 1024)):
            for length in (131072, 1048576):
                with (
                    self.subTest(dtype=dtype, length=length),
                    patch.object(kv_cache_planning, "get_kv_cache_config_builder", return_value=builder),
                ):
                    config = self._hybrid_runtime(length)
                    layers = self._hybrid_layers(dtype, length)
                    groups = _get_kv_cache_groups_uniform_page_size(unify_kv_cache_spec_page_size(layers))
                    # Attention pages + four GDP groups with one live and three draft slots + null.
                    required = length // 128 + 4 * (1 + 3) + 1
                    per_block = 18 * page_bytes
                    budgets = [required * per_block] * 8
                    scheduler, workers = kv_cache_planning.plan_kv_cache(config, [layers] * 8, budgets, groups)
                    self.assertEqual(scheduler.num_blocks, required)
                    self.assertEqual([worker.num_blocks for worker in workers], [required] * 8)
                    config.cache_config.num_gpu_blocks_override = required - 1
                    with self.assertRaisesRegex(ValueError, "larger than the available KV cache"):
                        kv_cache_planning.plan_kv_cache(config, [layers] * 8, budgets, groups)

    def _check_split_allocation(self, dtype, page_bytes):
        unified = unify_kv_cache_spec_page_size(self._hybrid_layers(dtype, 128))
        self.assertEqual({layer.spec.page_size_bytes for layer in unified.values()}, {page_bytes})
        self.assertEqual({layer.spec.block_size for layer in unified.values()}, {128})
        groups = _get_kv_cache_groups_uniform_page_size(unified)
        self.assertEqual([len(group.layer_names) for group in groups], [9, 8, 8, 8, 8])
        config = self._hybrid_runtime(131072)
        builder = AscendKVCacheConfigBuilder()
        blocks = 3
        plan = builder.get_kv_cache_config_from_groups(config, groups, blocks)
        attn_groups = [
            SimpleNamespace(
                kv_cache_group_id=0,
                layer_names=[name],
                kernel_block_size=128,
                kv_cache_spec=unified[name].spec,
                backend=sparse_mqa.AscendAttentionBackend,
            )
            for name in ("dsa.7", "mtp")
        ]
        with (
            patch.object(attn_utils, "get_current_vllm_config", return_value=config),
            patch.object(attn_utils, "enable_sfa", return_value=False),
        ):
            raw = attn_utils._allocate_kv_cache(plan, {}, torch.device("cpu"))
            views = attn_utils._reshape_kv_cache_v2(attn_groups, raw, "auto", [128], {}, plan)
        for name in ("dsa.7", "mtp"):
            first, second = views[name]
            self.assertTrue(first.is_contiguous() and second.is_contiguous())
            self.assertEqual(second.data_ptr() - first.data_ptr(), first.nbytes)
            self.assertEqual(first.shape[0], blocks)
        # Eight DSA slots, one draft slot, and nine shared hybrid slots. The
        # previous MTP backing reserved the entire pool for one draft layer.
        storage = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in raw.values()}
        self.assertEqual(sorted(storage.values()), [blocks * page_bytes * n for n in (1, 8, 9)])
        self.assertEqual(sum(storage.values()), blocks * builder._get_pool_bytes_per_block(config, groups))
        raw["dsa.7"][-1] = 1
        raw["mtp"][-1] = 2
        raw["gdn.0"][-1] = 3
        self.assertEqual([raw[name][-1].item() for name in ("dsa.7", "mtp", "gdn.0", "dsa.0")], [1, 2, 3, 0])

    def test_c8_attention_reference_tracks_bf16_reference(self):
        torch.manual_seed(17)
        tokens, heads = 4, 2
        key = torch.randn(tokens, 1, 256, dtype=torch.bfloat16)
        value = torch.randn(tokens, 1, 256, dtype=torch.bfloat16)
        query = torch.randn(tokens, heads, 256, dtype=torch.bfloat16)
        cache = torch.zeros(1, 4, 1, 528, dtype=torch.int8)
        indexer = torch.zeros(1, 4, 1, 128, dtype=torch.bfloat16)
        slots = torch.arange(tokens, dtype=torch.int32)
        sparse_mqa._write_sparse_mqa_int8_cache(key, value, None, cache, indexer, slots, tokens)
        block_table = torch.tensor([[0]], dtype=torch.int32)
        actual_query = torch.tensor([tokens], dtype=torch.int32)
        seq_lens = torch.tensor([tokens], dtype=torch.int32)
        topk = torch.arange(tokens, dtype=torch.int32).view(1, 1, tokens).expand(tokens, 1, tokens)
        output = sparse_mqa._c8_sparse_attention_reference(
            query=query,
            topk_indices=topk,
            block_table=block_table,
            actual_query=actual_query,
            seq_lens=seq_lens,
            scale=16**-0.5,
            kv_cache=cache,
            apply_causal=True,
        )
        self.assertEqual(output.shape, query.shape)
        self.assertTrue(torch.isfinite(output).all())
        # Re-run the same dense reference over the original BF16 rows.
        reference = torch.zeros_like(output)
        for token in range(tokens):
            selected = topk[token, 0, : token + 1].long()
            scores = (query[token].float() @ key[selected, 0].float().T) * (16**-0.5)
            probs = torch.softmax(scores, dim=-1)
            reference[token] = (probs @ value[selected, 0].float()).to(torch.bfloat16)
        self.assertTrue(torch.allclose(output.float(), reference.float(), atol=0.08, rtol=0.08))


if __name__ == "__main__":
    unittest.main()
