# SPDX-License-Identifier: Apache-2.0
import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from vllm import ModelRegistry
from vllm.config import CacheConfig, CompilationConfig, CompilationMode, CUDAGraphMode, ParallelConfig

from vllm_ascend.models.mistral5.config import Mistral5NanoConfig
from vllm_ascend.models.mistral5.gdp_metadata import NanoGDPMetadataBuilder
from vllm_ascend.models.mistral5.ops import (
    batch_causal_conv,
    combine_tokens,
    copy_expert_shard,
    dequantize_expert_shard,
    route_tokens,
    routed_clamped_relu2,
    write_decode_states,
)


def _cpu_copy_conv_state(cache, packed, cache_indices, query_start_loc, packed_indices, *, write_back):
    active = (cache_indices >= 0) & (cache_indices < cache.shape[0])
    active = active & (query_start_loc[1:] > query_start_loc[:-1])
    rows = torch.nonzero(active, as_tuple=False).flatten()
    if write_back:
        cache[cache_indices[rows]] = packed[rows]
        return
    packed.zero_()
    packed[rows] = cache[cache_indices[rows]]
    packed_indices.copy_(
        torch.where(
            active, torch.arange(cache_indices.numel(), device=packed_indices.device), cache_indices.numel()
        ).to(packed_indices.dtype)
    )


class TestMistral5Nano(unittest.TestCase):
    def _import_nano(self, module):
        if "Mistral5ForCausalLM" not in ModelRegistry.get_supported_archs():
            self.skipTest("requires vLLM's Mistral 5 implementation")
        return import_module(f"vllm_ascend.models.mistral5.{module}")

    def test_upstream_construction_restores_factories_on_failure(self):
        model = self._import_nano("model")
        config = SimpleNamespace()
        vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=config))
        original_attention = model.mistral5.MistralSparseMQAAttention
        original_experts = model.moe.FusedMoEFactory

        def fail_after_construction_starts(instance, *, vllm_config, prefix):
            self.assertIs(model.mistral5.MistralSparseMQAAttention, model.NanoSparseMQA)
            self.assertIs(model.moe.FusedMoEFactory, model.NanoExperts)
            self.assertEqual(vllm_config.model_config.hf_text_config.index_topk, 0)
            raise RuntimeError("failed to allocate layer")

        with (
            patch.object(model.mistral5.Mistral5ForCausalLM, "__init__", fail_after_construction_starts),
            self.assertRaisesRegex(RuntimeError, "failed to allocate layer"),
        ):
            model.AscendMistral5NanoForCausalLM(vllm_config=vllm_config)
        self.assertIs(model.mistral5.MistralSparseMQAAttention, original_attention)
        self.assertIs(model.moe.FusedMoEFactory, original_experts)
        self.assertFalse(hasattr(config, "index_topk"))

    def test_dsa_config_keeps_indexer_topk_for_128k(self):
        quant = {"quant_method": "mistral5", "mxfp8_linears": True}
        text = SimpleNamespace(
            hidden_size=3072,
            moe_latent_size=768,
            linear_num_householder=3,
            index_topk=2048,
            max_position_embeddings=131072,
            quantization_config=quant,
        )
        model = SimpleNamespace(
            hf_text_config=text,
            hf_config=SimpleNamespace(quantization_config=quant),
            model_arch_config=SimpleNamespace(quantization_config=quant),
            enforce_eager=False,
            dtype=torch.bfloat16,
            multimodal_config=SimpleNamespace(language_model_only=True),
            quantization=None,
            quantization_config=None,
            max_model_len=131072,
        )
        Mistral5NanoConfig.verify_and_update_model_config(model)
        self.assertEqual(text.ascend_index_topk, 2048)
        self.assertFalse(hasattr(text, "index_topk"))
        self.assertFalse(text.dsa_fp8_indexer)
        self.assertFalse(text.dsa_fp8_kv_cache)
        self.assertIsNone(text.index_kv_dtype)
        self.assertIsNone(model.model_arch_config.quantization_config)
        self.assertFalse(hasattr(model.hf_config, "quantization_config"))
        self.assertFalse(hasattr(text, "quantization_config"))

        text.index_topk = 2048
        text.max_position_embeddings = 131072
        model.max_model_len = 131073
        with self.assertRaisesRegex(ValueError, "max-model-len"):
            Mistral5NanoConfig.verify_and_update_model_config(model)

    def test_sparse_mqa_cache_spec_layout(self):
        sparse = self._import_nano("sparse_mqa")
        spec = sparse.AscendMistral5SparseMQACacheSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=256,
            head_size_v=256,
            dtype=torch.bfloat16,
        )
        self.assertEqual(spec.page_size_bytes, 128 * 1 * (256 + 256 + 128) * 2)
        shapes, dtypes = spec.get_packed_cache_layout(128)
        self.assertEqual(shapes, ((128, 1, 512), (128, 1, 128)))
        self.assertEqual(dtypes, (torch.bfloat16, torch.bfloat16))
        runtime_shapes, runtime_dtypes = sparse.AscendMistral5SparseMQABackend.get_runtime_shapes_and_dtypes(
            spec, 5, kernel_block_size=128
        )
        self.assertEqual(
            runtime_shapes,
            ((5, 128, 1, 512), (5, 128, 1, 128)),
        )
        self.assertEqual(runtime_dtypes, (torch.bfloat16, torch.bfloat16))
        self.assertEqual(sparse.AscendMistral5SparseMQABackend.get_kv_cache_shape(5, 128, 1, 256), (5, 128, 1, 640))

    def test_sparse_mqa_impl_slices_metadata(self):
        sparse = self._import_nano("sparse_mqa")
        impl_cls = sparse.AscendMistral5SparseMQABackendImpl
        metadata = SimpleNamespace(
            query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32),
            seq_lens=torch.tensor([4, 7], dtype=torch.int32),
            block_tables=torch.arange(8, dtype=torch.int32).view(2, 4),
            slot_mapping=torch.arange(5, dtype=torch.int32),
        )
        block_table, seq_lens, actual_query, slot_mapping = impl_cls._unpack_metadata(metadata, 5)
        self.assertEqual(block_table.tolist(), [[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertEqual(seq_lens.tolist(), [4, 7])
        self.assertEqual(actual_query.tolist(), [2, 5])
        self.assertEqual(slot_mapping.tolist(), [0, 1, 2, 3, 4])

    def test_nano_decode_graph_is_opt_in(self):
        config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True),
            compilation_config=CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL),
            cache_config=CacheConfig(enable_prefix_caching=False),
            parallel_config=ParallelConfig(tensor_parallel_size=4, distributed_executor_backend="mp"),
            speculative_config=None,
        )
        # --enforce-eager takes precedence even when a graph mode was supplied.
        Mistral5NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.cache_config.mamba_ssm_cache_dtype, "float32")

        config.model_config.enforce_eager = False
        config.compilation_config = CompilationConfig()
        Mistral5NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.compilation_config.cudagraph_mode, CUDAGraphMode.NONE)
        config.compilation_config = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
        Mistral5NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.compilation_config.mode, CompilationMode.NONE)
        self.assertEqual(config.compilation_config.cudagraph_mode, CUDAGraphMode.FULL_DECODE_ONLY)
        for mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_AND_PIECEWISE):
            config.compilation_config = CompilationConfig(cudagraph_mode=mode)
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "FULL_DECODE_ONLY"):
                Mistral5NanoConfig.verify_and_update_config(config)

    def test_prefix_caching_keeps_cache_dtypes_and_aligns_mamba_blocks(self):
        def make_config(speculative_config=None, **cache_kwargs):
            return SimpleNamespace(
                model_config=SimpleNamespace(enforce_eager=True),
                compilation_config=CompilationConfig(),
                cache_config=CacheConfig(**cache_kwargs),
                parallel_config=ParallelConfig(tensor_parallel_size=4, distributed_executor_backend="mp"),
                speculative_config=speculative_config,
            )

        disabled = make_config(enable_prefix_caching=False, block_size=128)
        Mistral5NanoConfig.verify_and_update_config(disabled)
        self.assertIsNone(disabled.cache_config.mamba_block_size)
        self.assertEqual(disabled.cache_config.mamba_ssm_cache_dtype, "float32")

        enabled = make_config(enable_prefix_caching=True, block_size=128)
        Mistral5NanoConfig.verify_and_update_config(enabled)
        self.assertEqual(enabled.cache_config.mamba_block_size, 128)
        self.assertEqual(enabled.cache_config.mamba_ssm_cache_dtype, "float32")

        for vision, dtype in ((True, "auto"), (False, "int8")):
            unsupported = make_config(enable_prefix_caching=True)
            # The Ascend platform registers int8 at startup, outside this unit test.
            unsupported.cache_config.cache_dtype = dtype
            unsupported.model_config.multimodal_config = SimpleNamespace(language_model_only=not vision)
            with (
                self.subTest(vision=vision, dtype=dtype),
                self.assertRaisesRegex(ValueError, "text-only mode with BF16 KV"),
            ):
                Mistral5NanoConfig.verify_and_update_config(unsupported)

        explicit = make_config(enable_prefix_caching=True, block_size=128, mamba_block_size=256)
        Mistral5NanoConfig.verify_and_update_config(explicit)
        # The platform hybrid alignment rewrites mamba_block_size to the final
        # attention block size when prefix caching is enabled.
        self.assertEqual(explicit.cache_config.mamba_block_size, 256)

        mtp = SimpleNamespace(
            method="mtp",
            num_speculative_tokens=3,
            draft_model_config=SimpleNamespace(architectures=["Mistral5MTP"]),
        )
        with_mtp = make_config(speculative_config=mtp, enable_prefix_caching=True, block_size=128)
        Mistral5NanoConfig.verify_and_update_config(with_mtp)
        self.assertEqual(with_mtp.cache_config.mamba_block_size, 128)

    def test_prefill_chunks_follow_householder_steps_per_request(self):
        builder = object.__new__(NanoGDPMetadataBuilder)
        text = SimpleNamespace(linear_num_householder=3, linear_num_value_heads=24)
        builder.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=4), model_config=SimpleNamespace(hf_text_config=text)
        )
        # One decode followed by three prompts. Only the last spans two 64-step chunks.
        starts = (0, 10, 20, 42)
        meta = SimpleNamespace(
            num_prefills=3,
            non_spec_query_start_loc=torch.tensor([0, 1, 11, 21, 43]),
            prefill_query_start_loc=torch.tensor(starts),
            has_initial_state=None,
            non_spec_prefill_metadata=None,
        )
        builder._attach_non_spec_prefill_metadata(meta, SimpleNamespace(cu_seqlens_host=starts), torch.arange(4))
        prefill = meta.non_spec_prefill_metadata
        self.assertEqual(prefill.chunk.cu_seqlens_host, starts)
        self.assertEqual(prefill.step_offsets.tolist(), [0, 30, 60, 126])
        self.assertEqual(prefill.step_chunks.cu_seqlens_host, (0, 30, 60, 126))
        self.assertEqual(prefill.step_chunks.chunk_indices_chunk64.tolist(), [[0, 0], [1, 0], [2, 0], [2, 1]])
        self.assertIsNone(prefill.short_plan)

    def test_short_prefill_plan_uses_step_tokens_and_slots(self):
        builder = object.__new__(NanoGDPMetadataBuilder)
        text = SimpleNamespace(linear_num_householder=3, linear_num_value_heads=24)
        builder.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=4), model_config=SimpleNamespace(hf_text_config=text)
        )
        starts = (0, 1, 3, 6)
        qsl = torch.tensor([0, 1, 3, 6])
        meta = SimpleNamespace(
            num_prefills=3,
            num_decodes=0,
            num_spec_decodes=0,
            num_actual_tokens=6,
            non_spec_query_start_loc=qsl,
            prefill_query_start_loc=qsl,
            has_initial_state=torch.tensor([False, False, False]),
            non_spec_prefill_metadata=None,
            non_spec_state_indices_tensor=torch.tensor([5, 7, 9], dtype=torch.int32),
        )
        builder._attach_non_spec_prefill_metadata(
            meta, SimpleNamespace(cu_seqlens_host=starts), torch.tensor([5, 7, 9])
        )
        prefill = meta.non_spec_prefill_metadata
        self.assertIsNone(prefill.step_chunks)
        self.assertIsNotNone(prefill.short_plan)
        steps, tokens, slots, out_rows, offsets = prefill.short_plan
        self.assertEqual(steps, 3)
        self.assertEqual(tokens.tolist(), [[0, 1, 3], [0, 2, 4], [0, 0, 5]])
        self.assertEqual(slots.tolist(), [[5, 7, 9], [-1, 7, 9], [-1, -1, 9]])
        self.assertEqual(out_rows.tolist(), [[0, 1, 3], [6, 2, 4], [6, 7, 5]])
        self.assertEqual(offsets.tolist(), [0, 1, 2, 3])

    def test_mixed_batch_convolution_keeps_separate_histories(self):
        x = torch.arange(21).view(7, 3).float() / 10
        weight = torch.arange(12).view(3, 4).float() / 10
        history = torch.arange(27).view(3, 3, 3).float()
        inputs = [torch.cat((prev, part.T), dim=1) for prev, part in zip(history, x.split([1, 2, 4]))]
        expected = [F.conv1d(seq, weight[:, None], groups=3).T for seq in inputs]
        output = batch_causal_conv(x, history, weight, 1, (0, 2, 6))
        torch.testing.assert_close(output, F.silu(torch.cat(expected)))
        torch.testing.assert_close(history, torch.stack([seq[:, -3:] for seq in inputs]))

    def test_gdp_prefill_pads_kernel_values_only(self):
        attention = self._import_nano("attention")
        layer = SimpleNamespace(num_householder=3)
        q = torch.randn(2, 1, 128)
        k = torch.randn(2, 1, 3, 128)
        v = torch.randn(2, 1, 3, 64)
        state = torch.randn(1, 1, 64, 128)

        def chunk(*, v, initial_state, **kwargs):
            self.assertEqual(v.shape, (1, 6, 1, 128))
            self.assertEqual(initial_state.shape, (1, 1, 128, 128))
            self.assertEqual(v[..., 64:].count_nonzero(), 0)
            self.assertEqual(initial_state[..., 64:].count_nonzero(), 0)
            return v, initial_state + 1

        with patch.object(attention, "chunk_gated_delta_rule", chunk):
            out, final = attention.NanoGDP._prefill(
                layer, q, k, v, torch.zeros(2, 1), torch.ones(2, 1, 3), state, torch.tensor([0, 6]), None
            )
        torch.testing.assert_close(out, v[:, :, -1])
        torch.testing.assert_close(final, state + 1)

    def test_gdp_prefill_hands_off_both_caches_to_decode(self):
        attention = self._import_nano("attention")
        ops = self._import_nano("ops")

        def chunk_reference(q, k, v, g, beta, *, initial_state, cu_seqlens, **kwargs):
            self.assertEqual(cu_seqlens.tolist(), [0, 66])
            q = q.double() / (q.double().square().sum(-1, keepdim=True) + 1e-6).sqrt()
            k = k.double() / (k.double().square().sum(-1, keepdim=True) + 1e-6).sqrt()
            state, outputs = initial_state.double(), []
            for i in range(66):
                key, strength = k[:, i, :, :, None], beta[:, i, :, None, None]
                state = g[:, i, :, None, None].exp() * ((torch.eye(2) - strength * key @ key.mT) @ state)
                state = state + strength * key @ v[:, i, :, None, :].double()
                outputs.append((q[:, i, :, None, :] @ state).squeeze(-2) / 2**0.5)
            return torch.stack(outputs, dim=1).float(), state.float()

        # The two non-null slots begin dirty. The unequal K/V dimensions expose state layout errors.
        hidden = torch.randn(23, 11, generator=torch.Generator().manual_seed(21))
        conv, state = torch.ones(3, 11, 1), torch.ones(3, 1, 1, 2)
        weight = torch.tensor([[0.2, 0.5]]).expand(11, 2)
        prefill = SimpleNamespace(
            chunk=SimpleNamespace(cu_seqlens_host=(0, 22)), step_offsets=torch.tensor([0, 66]), step_chunks=None
        )

        def split(x):
            q, k, v = x.split((2, 6, 3), dim=1)
            return q.reshape(-1, 1, 2), k.reshape(-1, 1, 3, 2), v.reshape(-1, 1, 3, 1)

        layer = SimpleNamespace(
            num_householder=3,
            local_v_heads=1,
            head_v_dim=1,
            kv_cache=(conv, state),
            vllm_config=SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE)),
            _project=lambda x, qkv_gate_input=None: (x, None, -x[:, :1].abs(), x[:, None, :3].sigmoid()),
            _split_qkv=split,
            _conv_state_and_weight=lambda: (conv, weight),
            o_norm=lambda x, _: x,
            o_proj=lambda x: (x, None),
        )
        layer._prefill = attention.NanoGDP._prefill.__get__(layer)
        layer._forward_non_spec = attention.NanoGDP._forward_non_spec.__get__(layer)
        layer._forward_mixed_spec = attention.NanoGDP._forward_mixed_spec.__get__(layer)

        def run(start, end, slot):
            decode = int(end - start == 1)
            meta = SimpleNamespace(
                num_decodes=decode,
                num_decode_tokens=decode,
                num_prefills=1 - decode,
                num_actual_tokens=end - start,
                non_spec_prefill_metadata=prefill,
                non_spec_query_start_loc=torch.tensor([0, end - start]),
                non_spec_state_indices_tensor=torch.tensor([slot]),
            )
            layer._metadata = lambda: meta
            return attention.NanoGDP.forward(layer, torch.arange(start, end), hidden[start:end])

        with (
            patch.object(attention, "chunk_gated_delta_rule", chunk_reference),
            patch.object(ops, "copy_conv_state", _cpu_copy_conv_state),
        ):
            chunked = torch.cat((run(0, 22, 1), run(22, 23, 1)))
            tokenwise = torch.cat([run(i, i + 1, 2) for i in range(23)])
        torch.testing.assert_close(chunked, tokenwise)
        torch.testing.assert_close((conv[1], state[1]), (conv[2], state[2]))

    def test_decode_writeback_skips_null_and_empty_rows(self):
        def copy_rows(cache, packed, indices, starts, packed_indices, *, write_back):
            self.assertTrue(write_back)
            self.assertTrue(packed.is_contiguous())
            active = (indices >= 0) & (starts[1:] > starts[:-1])
            cache[indices[active]] = packed[active]

        slots = torch.tensor([2, 0, 1, 3])
        offsets = torch.tensor([0, 1, 2, 3, 3], dtype=torch.int32)
        history = torch.arange(60).view(4, 5, 3).bfloat16()
        state = torch.arange(96).view(4, 2, 3, 4).float()
        conv_cache = torch.full((4, 3, 5), -1, dtype=torch.bfloat16).transpose(1, 2)
        pages = torch.full((4, 28), -1.0)
        state_cache = pages[:, :24].view_as(state)
        with patch("vllm_ascend.models.mistral5.ops.copy_conv_state", copy_rows):
            write_decode_states(conv_cache, state_cache, history, state, slots, offsets)
        for cache, updates in ((conv_cache, history), (state_cache, state)):
            torch.testing.assert_close(cache[[2, 1]], updates[[0, 2]])
            self.assertTrue((cache[[0, 3]] == -1).all())
        self.assertTrue((pages[:, 24:] == -1).all())

    def test_gdp_decode_kernel_matches_reference(self):
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            self.skipTest("requires an Ascend NPU")
        ops = self._import_nano("ops")
        generator = torch.Generator().manual_seed(123)
        requests, heads, steps, key_dim, value_dim = 2, 3, 3, 128, 64
        q = torch.randn(requests, heads, key_dim, generator=generator).to("npu").bfloat16()
        k = torch.randn(requests, heads, steps, key_dim, generator=generator).to("npu").bfloat16()
        v = torch.randn(requests, heads, steps, value_dim, generator=generator).to("npu").bfloat16()
        log_decay = -torch.rand(requests, heads, generator=generator).to("npu").float()
        beta = torch.rand(requests, heads, steps, generator=generator).to("npu")
        state = torch.randn(requests, heads, value_dim, key_dim, generator=generator).to("npu").float()
        expected_out, expected_state = ops._gdp_decode_ref(q, k, v, log_decay, beta, state.clone())
        out, new_state = ops.gdp_decode(q, k, v, log_decay, beta, state)
        torch.testing.assert_close(new_state, expected_state, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(out, expected_out, rtol=2e-2, atol=2e-2)

    def test_tp_experts_preserve_mx_groups_in_matmul_layout(self):
        buffer = torch.empty(8, 64, dtype=torch.uint8)
        scales = torch.arange(32, dtype=torch.uint8).view(8, 4) % 7 + 124
        # Low and high nibbles decode to 0.5 and 1.0. Each scale covers 32 values.
        values = torch.tensor([0.5, 1.0]).repeat(64)
        expected = values * torch.exp2(scales.float() - 127).repeat_interleave(32, dim=1)
        for projection, axis in (("w1", 1), ("w2", 0)):
            shards = []
            for rank in range(4):
                weight = copy_expert_shard(buffer.fill_(0x21), projection, rank, 4)
                # Reuse the same loader buffer for the scale tensor.
                scale = copy_expert_shard(buffer[:, :4].copy_(scales), projection, rank, 4)
                shards.append(dequantize_expert_shard(weight, scale))
            torch.testing.assert_close(torch.cat(shards, axis), expected.T.bfloat16(), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "scale group"):
            copy_expert_shard(scales, "w2", 0, 8)

    def test_expert_loader_stages_weights_first_within_host_budget(self):
        model = self._import_nano("model")
        loader = torch.nn.Module()
        loader.config = SimpleNamespace(hybrid_layer_pattern="ME")
        loader.num_moe_layers = loader.num_routed_experts = 1
        loader._packed_weights_mapper = lambda: None
        loader.model = torch.nn.Module()
        layer = torch.nn.Module()
        loader.model.layers = torch.nn.ModuleList([layer])
        layer.mlp = torch.nn.Module()
        experts = torch.nn.ParameterDict(
            {p: torch.nn.Parameter(torch.zeros(1, 32, 1, dtype=torch.bfloat16)) for p in ("w1", "w2")}
        )
        layer.mlp.experts = experts

        def checkpoint():
            for projection in ("w1", "w2"):
                yield f"layers.1.experts.0.{projection}.weight", torch.full((1, 16), 0x21, dtype=torch.uint8)
            self.assertFalse(experts.w1.any())
            self.assertTrue(experts.w2.any())
            for projection in ("w1", "w2"):
                yield f"layers.1.experts.0.{projection}.weight_scale", torch.full((1, 1), 127, dtype=torch.uint8)

        with (
            patch.object(model, "get_tensor_model_parallel_rank", return_value=0),
            patch.object(model, "get_tensor_model_parallel_world_size", return_value=1),
            patch.object(model, "_MAX_PENDING_EXPERT_BYTES", 16),
        ):
            model.AscendMistral5NanoForCausalLM.load_weights(loader, checkpoint())
        expected = torch.tensor([0.5, 1.0] * 16, dtype=torch.bfloat16).view(1, 32, 1)
        for expert in experts.values():
            torch.testing.assert_close(expert, expected)

    def test_routing_restores_order_with_padding_and_unused_experts(self):
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        ids = torch.tensor([[3, 1], [1, 0], [-1, -1]])
        scores = torch.tensor([[0.25, 0.75], [0.6, 0.4], [0.0, 0.0]])
        grouped, order, ends = route_tokens(x, ids, 5)
        self.assertEqual(ends.tolist(), [3, 5, 5, 6, 6])
        gains = torch.tensor([2, 3, 5, 7, 11])
        result = grouped * gains.repeat_interleave(torch.diff(ends, prepend=ends.new_zeros(1)))[:, None]
        expected = x * (scores * gains[ids]).sum(1, keepdim=True)
        torch.testing.assert_close(combine_tokens(result, order, scores), expected)

    def test_single_token_routing_matches_reference(self):
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            self.skipTest("requires an Ascend NPU")
        ops = self._import_nano("ops")
        ids = torch.tensor([[3, 1, 7, 0, 9, 4, 11, 2, 8, 5]], dtype=torch.int32, device="npu")
        x = torch.randn(1, 64, dtype=torch.bfloat16, device="npu")
        grouped, order, ends = ops.route_tokens(x, ids, 512)
        flat = ids.flatten().long()
        expected_order = flat.argsort()
        expected_ends = torch.zeros(512, dtype=torch.int64, device="npu")
        expected_ends.scatter_add_(0, flat, torch.ones_like(flat))
        expected_ends = expected_ends.cumsum(0)
        self.assertEqual(order.tolist(), expected_order.tolist())
        self.assertEqual(ends.tolist(), expected_ends.tolist())
        torch.testing.assert_close(grouped, x.expand(10, -1))
        output = torch.randn(10, 64, dtype=torch.bfloat16, device="npu")
        scores = torch.rand(1, 10, dtype=torch.float32, device="npu")
        expected = (
            (torch.empty_like(output).index_copy_(0, order, output).view(1, 10, -1).float() * scores.unsqueeze(-1))
            .sum(1)
            .to(output.dtype)
        )
        torch.testing.assert_close(ops.combine_tokens(output, order, scores), expected)

    def test_multi_token_routing_matches_reference(self):
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            self.skipTest("requires an Ascend NPU")
        ops = self._import_nano("ops")
        torch.manual_seed(0)
        tokens, top_k, experts, hidden = 4, 10, 512, 64
        x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="npu")
        ids = torch.randint(0, experts, (tokens, top_k), dtype=torch.int32, device="npu")
        ids[0, 0] = -1
        scores = torch.rand(tokens, top_k, dtype=torch.float32, device="npu")
        grouped, order, ends = ops.route_tokens(x, ids, experts)
        flat_ids = ids.flatten().long().clamp_min(0)
        expected_ends = torch.zeros(experts, dtype=torch.int64, device="npu")
        expected_ends.scatter_add_(0, flat_ids, torch.ones_like(flat_ids))
        self.assertEqual(ends.tolist(), expected_ends.cumsum(0).tolist())
        self.assertEqual(sorted(order.tolist()), list(range(tokens * top_k)))
        torch.testing.assert_close(grouped, x.index_select(0, order // top_k))
        output = torch.randn(tokens * top_k, hidden, dtype=torch.bfloat16, device="npu")
        expected = (
            (
                torch.empty_like(output).index_copy_(0, order, output).view(tokens, top_k, hidden).float()
                * scores.unsqueeze(-1)
            )
            .sum(1)
            .to(output.dtype)
        )
        torch.testing.assert_close(ops.combine_tokens(output, order, scores), expected)

    def test_fused_gdp_gates_and_dense_activation(self):
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            self.skipTest("requires an Ascend NPU")
        ops = self._import_nano("ops")
        torch.manual_seed(1)
        tokens, heads, householder = 3, 3, 3
        decay_beta = torch.randn(
            tokens,
            heads + heads * householder,
            dtype=torch.bfloat16,
            device="npu",
        )
        a_log = torch.randn(heads, dtype=torch.float32, device="npu")
        dt_bias = torch.randn(heads, dtype=torch.float32, device="npu")
        g, beta = ops.gdp_gates(decay_beta, a_log, dt_bias, heads, householder, -5.0)
        expected_g = (
            -a_log.float().exp() * torch.nn.functional.softplus(decay_beta[:, :heads].float() + dt_bias)
        ).clamp_min(-5.0)
        expected_beta = decay_beta[:, heads:].float().sigmoid().view(tokens, heads, householder)
        torch.testing.assert_close(g, expected_g)
        torch.testing.assert_close(beta, expected_beta)
        x = torch.randn(128, 64, dtype=torch.bfloat16, device="npu") * 4.0
        expected = torch.relu(7.0 * torch.tanh(x.float() / 7.0)).square().to(x.dtype)
        torch.testing.assert_close(ops.clamped_relu2_dense(x, 7.0), expected)

    def test_gdp_decode_cache_scatter_rows_and_inactive_slots(self):
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            self.skipTest("requires an Ascend NPU")
        ops = self._import_nano("ops")
        torch.manual_seed(4)
        heads, key_dim, value_dim, householder = 2, 8, 4, 2
        tokens, slots_count = 3, 4
        q = torch.randn(tokens, heads, key_dim, dtype=torch.bfloat16, device="npu")
        k = torch.randn(tokens, heads, householder, key_dim, dtype=torch.bfloat16, device="npu")
        v = torch.randn(tokens, heads, householder, value_dim, dtype=torch.bfloat16, device="npu")
        g = torch.randn(tokens, heads, dtype=torch.float32, device="npu")
        beta = torch.randn(tokens, heads, householder, dtype=torch.float32, device="npu")
        initial = torch.randn(slots_count, heads, value_dim, key_dim, dtype=torch.float32, device="npu")
        state = initial.clone()
        out = torch.empty(tokens + 2, heads, value_dim, dtype=torch.bfloat16, device="npu")
        step_offsets = torch.tensor([0, 1, 2], dtype=torch.int32, device="npu")
        # Request 0 has one token in slot 1; request 1 has two tokens in slot 3.
        for step, (token_idx, slots, positions, rows) in enumerate(
            (
                ([0, 1], [1, 3], [0, 0], [0, 1]),
                ([0, 2], [-1, 3], [0, 1], [4, 2]),
            )
        ):
            idx = torch.tensor(token_idx, device="npu")
            ops.gdp_decode_cache(
                q.index_select(0, idx),
                k.index_select(0, idx),
                v.index_select(0, idx),
                g.index_select(0, idx),
                beta.index_select(0, idx),
                state,
                torch.tensor(slots, dtype=torch.int64, device="npu"),
                torch.tensor(positions, dtype=torch.int64, device="npu"),
                step_offsets,
                out=out,
                out_rows=torch.tensor(rows, dtype=torch.int64, device="npu"),
            )
        reference_state = initial.clone()
        reference_out = torch.empty(tokens, heads, value_dim, dtype=torch.bfloat16, device="npu")
        single_offsets = torch.tensor([0, 1], dtype=torch.int32, device="npu")
        for request, (indices, slot) in enumerate((([0], 1), ([1, 2], 3))):
            for pos, idx in enumerate(indices):
                ops.gdp_decode_cache(
                    q[idx : idx + 1],
                    k[idx : idx + 1],
                    v[idx : idx + 1],
                    g[idx : idx + 1],
                    beta[idx : idx + 1],
                    reference_state,
                    torch.tensor([slot], dtype=torch.int64, device="npu"),
                    torch.tensor([pos], dtype=torch.int64, device="npu"),
                    single_offsets,
                    out=reference_out,
                    out_rows=torch.tensor([idx], dtype=torch.int64, device="npu"),
                )
        torch.testing.assert_close(out[:tokens], reference_out)
        torch.testing.assert_close(state, reference_state)

    def test_gdp_spec_cache_rolls_window_states(self):
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            self.skipTest("requires an Ascend NPU")
        ops = self._import_nano("ops")
        torch.manual_seed(5)
        heads, key_dim, value_dim, householder = 2, 8, 4, 2
        tokens, slots_count = 6, 9
        q = torch.randn(tokens, heads, key_dim, dtype=torch.bfloat16, device="npu")
        k = torch.randn(tokens, heads, householder, key_dim, dtype=torch.bfloat16, device="npu")
        v = torch.randn(tokens, heads, householder, value_dim, dtype=torch.bfloat16, device="npu")
        g = torch.randn(tokens, heads, dtype=torch.float32, device="npu")
        beta = torch.randn(tokens, heads, householder, dtype=torch.float32, device="npu")
        initial = torch.randn(slots_count, heads, value_dim, key_dim, dtype=torch.float32, device="npu")
        # Slot 0 is the null state page and must stay untouched.
        state_indices = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32, device="npu")
        query_start_loc = torch.tensor([0, 4, 6], dtype=torch.int32, device="npu")
        accepted = torch.tensor([1, 2], dtype=torch.int32, device="npu")
        state = initial.clone()
        out = ops.gdp_spec_cache(q, k, v, g, beta, state, state_indices, query_start_loc, accepted)

        reference_state = initial.clone()
        reference_out = torch.empty_like(out)
        for request, (start, end) in enumerate(((0, 4), (4, 6))):
            initial_slot = int(state_indices[request, int(accepted[request].item()) - 1].item())
            running = initial[initial_slot : initial_slot + 1].clone()
            for token in range(start, end):
                token_out, running = ops._gdp_decode_ref(
                    q[token : token + 1],
                    k[token : token + 1],
                    v[token : token + 1],
                    g[token : token + 1],
                    beta[token : token + 1],
                    running,
                )
                reference_out[token : token + 1] = token_out
                slot = int(state_indices[request, token - start].item())
                reference_state[slot] = running[0]
        torch.testing.assert_close(out, reference_out)
        torch.testing.assert_close(state, reference_state, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(state[0], initial[0])
        torch.testing.assert_close(state[7:], initial[7:])

    def test_routed_experts_round_before_squaring(self):
        x = torch.linspace(-20, 20, 128).bfloat16()
        expected = (16.0 * torch.tanh(x.float() / 16.0)).bfloat16().relu().square()
        torch.testing.assert_close(routed_clamped_relu2(x, 16.0), expected, rtol=0, atol=0)
