# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the Nano hybrid prefix-cache plan and GDP state handoff."""

import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm import ModelRegistry
from vllm.v1.core.kv_cache_utils import get_block_hash
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import RequestStatus

from vllm_ascend.core.kv_cache_compat import (
    KVCacheGroupSpec,
    LegacyMambaSpec,
    register_all_kvcache_specs,
)
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import AscendHybridKVCacheCoordinator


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


class TestNanoHybridPrefixCache(unittest.TestCase):
    def _import_nano(self, module):
        if "Mistral5ForCausalLM" not in ModelRegistry.get_supported_archs():
            self.skipTest("requires vLLM's Mistral 5 implementation")
        return import_module(f"vllm_ascend.models.mistral5.{module}")

    def test_coordinator_reuses_dsa_and_gdp_blocks(self):
        sparse = self._import_nano("sparse_mqa")
        register_all_kvcache_specs(None)
        dsa = sparse.AscendMistral5SparseMQACacheSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=256,
            head_size_v=256,
            dtype=torch.bfloat16,
        )
        # Per-rank GDP state at TP8: conv history [3, 576] and FP32 state
        # [3, 64, 128].  The manager only inspects shapes/dtypes and block size.
        gdp = LegacyMambaSpec(
            block_size=128,
            shapes=((3, 576), (3, 64, 128)),
            dtypes=(torch.bfloat16, torch.float32),
            mamba_cache_mode="align",
        )
        config = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(["dsa"], dsa),
                KVCacheGroupSpec(["gdp"], gdp),
            ],
        )
        coordinator = AscendHybridKVCacheCoordinator(
            config,
            max_model_len=4096,
            max_in_flight_tokens=512,
            enable_caching=True,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            scheduler_block_size=128,
            hash_block_size=128,
        )
        self.assertEqual([manager.block_size for manager in coordinator.single_type_managers], [128, 128])

        hashes = [bytes([index + 1]) * 32 for index in range(4)]
        seed = SimpleNamespace(
            request_id="seed",
            block_hashes=hashes,
            num_prompt_tokens=257,
            shared_prefix_boundary=None,
            status=RequestStatus.RUNNING,
        )
        # A longer prompt split into 128-token prefill chunks materializes a
        # GDP state block at each chunk end, so both boundaries are cacheable.
        for manager in coordinator.single_type_managers:
            manager.allocate_new_blocks("seed", 128, 128)
        coordinator.cache_blocks(seed, 128)
        for manager in coordinator.single_type_managers:
            manager.allocate_new_blocks("seed", 256, 256)
        coordinator.cache_blocks(seed, 256)
        self.assertTrue(all(len(manager.num_cached_block) == 1 for manager in coordinator.single_type_managers))
        coordinator.free(seed)

        hits, hit_length, _ = coordinator.find_longest_cache_hit(hashes[:2], 256)
        self.assertEqual(hit_length, 256)
        # Attention returns both blocks; Mamba returns the checkpoint block at
        # the hit boundary, with null gap blocks omitted.
        self.assertEqual(len(hits[0]), 2)
        self.assertEqual(sum(not block.is_null for block in hits[1]), 1)

        # A request sharing only the first block gets the longest common
        # prefix, not the diverged second block.
        partial = hashes[:1] + [b"x" * 32]
        _, hit_length, _ = coordinator.find_longest_cache_hit(partial, 256)
        self.assertEqual(hit_length, 128)

        # A completely different prefix misses both groups.
        _, hit_length, _ = coordinator.find_longest_cache_hit([b"z" * 32], 256)
        self.assertEqual(hit_length, 0)

    def test_gdp_save_restore_matches_full_recompute(self):
        attention = self._import_nano("attention")
        ops = self._import_nano("ops")
        torch.manual_seed(7)
        block_size = 8
        # Slot 0 is vLLM's null block and must stay untouched.
        num_blocks = 7
        householder = 3
        heads, key_dim, value_dim = 1, 2, 1
        conv_dim = 11  # q(2) + k(6) + v(3)
        history_len = 3
        weight = torch.randn(conv_dim, history_len + 1)
        conv = torch.zeros(num_blocks, history_len, conv_dim)
        state = torch.zeros(num_blocks, heads, value_dim, key_dim)
        hidden = torch.randn(24, conv_dim)

        def chunk_reference(q, k, v, g, beta, *, initial_state, cu_seqlens, **kwargs):
            del kwargs
            q = q.double() / (q.double().square().sum(-1, keepdim=True) + 1e-6).sqrt()
            k = k.double() / (k.double().square().sum(-1, keepdim=True) + 1e-6).sqrt()
            state_cur = initial_state.double()
            outputs = []
            assert cu_seqlens.tolist() == [0, q.size(1)]
            for i in range(q.size(1)):
                key = k[:, i, :, :, None]
                strength = beta[:, i, :, None, None]
                state_cur = g[:, i, :, None, None].exp() * ((torch.eye(key_dim) - strength * key @ key.mT) @ state_cur)
                state_cur = state_cur + strength * key @ v[:, i, :, None, :].double()
                outputs.append((q[:, i, :, None, :] @ state_cur).squeeze(-2) / key_dim**0.5)
            return torch.stack(outputs, dim=1).float(), state_cur.float()

        def split(x):
            q, k, v = x.split((2, 6, 3), dim=1)
            return (
                q.reshape(-1, 1, key_dim),
                k.reshape(-1, 1, householder, key_dim),
                v.reshape(-1, 1, householder, value_dim),
            )

        layer = SimpleNamespace(
            num_householder=householder,
            local_v_heads=heads,
            head_v_dim=value_dim,
            kv_cache=(conv.transpose(-1, -2), state),
            vllm_config=SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mode=0)),
            _project=lambda x, qkv_gate_input=None: (
                x,
                None,
                -x[:, :1].abs(),
                x[:, None, :householder].sigmoid(),
            ),
            _split_qkv=split,
            _conv_state_and_weight=lambda: (conv.transpose(-1, -2), weight),
            o_norm=lambda x, _: x,
            o_proj=lambda x: (x, None),
        )
        layer._prefill = attention.NanoGDP._prefill.__get__(layer)
        layer._forward_non_spec = attention.NanoGDP._forward_non_spec.__get__(layer)
        layer._forward_mixed_spec = attention.NanoGDP._forward_mixed_spec.__get__(layer)

        def run(start, end, slot):
            length = end - start
            prefill = SimpleNamespace(
                chunk=SimpleNamespace(cu_seqlens_host=(0, length)),
                step_offsets=torch.tensor([0, length * householder]),
                step_chunks=None,
            )
            meta = SimpleNamespace(
                num_decodes=0,
                num_decode_tokens=0,
                num_prefills=1,
                num_actual_tokens=length,
                non_spec_prefill_metadata=prefill,
                non_spec_query_start_loc=torch.tensor([0, length]),
                non_spec_state_indices_tensor=torch.tensor([slot]),
                num_spec_decodes=0,
            )
            layer._metadata = lambda: meta
            return attention.NanoGDP.forward(layer, torch.arange(start, end), hidden[start:end])

        with (
            patch.object(attention, "chunk_gated_delta_rule", chunk_reference),
            patch.object(ops, "copy_conv_state", _cpu_copy_conv_state),
        ):
            # Seed a cached state at the block boundary after 8 tokens.
            run(0, block_size, slot=1)
            cached_conv, cached_state = conv[1].clone(), state[1].clone()

            # Restore the cached boundary into a fresh working block and
            # prefill only the suffix.
            conv[2].copy_(cached_conv)
            state[2].copy_(cached_state)
            suffix = run(block_size, 2 * block_size, slot=2)

            # Full recomputation of the same 16 tokens must agree with the
            # restored suffix on output and final state.
            full = run(0, 2 * block_size, slot=3)
            torch.testing.assert_close(suffix, full[block_size:], rtol=2e-3, atol=2e-3)
            torch.testing.assert_close(conv[2], conv[3], rtol=0, atol=0)
            torch.testing.assert_close(state[2], state[3], rtol=0, atol=0)
            # The committed cache block was not mutated by the working block.
            torch.testing.assert_close(conv[1], cached_conv, rtol=0, atol=0)
            torch.testing.assert_close(state[1], cached_state, rtol=0, atol=0)

            # A reused slot with stale data is reset for a position-0 miss.
            conv[4].copy_(cached_conv)
            state[4].copy_(cached_state)
            miss = run(0, 2 * block_size, slot=4)
            torch.testing.assert_close(miss, full, rtol=0, atol=0)
            torch.testing.assert_close(conv[4], conv[3], rtol=0, atol=0)
            torch.testing.assert_close(state[4], state[3], rtol=0, atol=0)

    def test_speculative_tail_is_not_published_as_prefix(self):
        # The chunked MTP path advances GDP state in the speculative state
        # columns.  The invariant is asserted through the manager: only
        # main-model tokens are cached, so rejected draft rows never become a
        # reusable prefix.
        register_all_kvcache_specs(None)
        mamba = LegacyMambaSpec(
            block_size=128,
            shapes=((3, 576), (3, 64, 128)),
            dtypes=(torch.bfloat16, torch.float32),
            mamba_cache_mode="align",
            num_speculative_blocks=3,
        )
        config = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["gdp"], mamba)],
        )
        coordinator = AscendHybridKVCacheCoordinator(
            config,
            max_model_len=4096,
            max_in_flight_tokens=512,
            enable_caching=True,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            scheduler_block_size=128,
            hash_block_size=128,
        )
        manager = coordinator.single_type_managers[0]
        # A 128-token committed prefix is followed by draft tokens.  The
        # scheduler passes only main-model tokens to the cache manager.
        manager.allocate_new_blocks("request", 128, 128)
        hashes = [bytes([1]) * 32, bytes([2]) * 32]
        request = SimpleNamespace(
            request_id="request",
            block_hashes=hashes,
            num_prompt_tokens=128,
            shared_prefix_boundary=None,
            status=RequestStatus.RUNNING,
        )
        coordinator.cache_blocks(request, 128)
        self.assertEqual(manager.num_cached_block[request.request_id], 1)
        self.assertTrue(all(block.block_hash is None for block in manager.req_to_blocks[request.request_id][1:]))
        coordinator.new_step_starts()
        _, hit_length, _ = coordinator.find_longest_cache_hit(hashes, 256)
        self.assertEqual(hit_length, 128)

    def test_mtp3_prompt_prefix_hit_matches_cold_tail_layout(self):
        """An 8011-token prefill split at the 7936 cache boundary must give the
        hit request the same slot layout as the cold request's last chunk.

        This locks two properties that are easy to break with speculative
        blocks: the GDP state block at the hit boundary is moved to the same
        column on both paths, and the cached boundary block itself is never
        overwritten or relocated by the suffix prefill.
        """
        sparse = self._import_nano("sparse_mqa")
        register_all_kvcache_specs(None)
        dsa = sparse.AscendMistral5SparseMQACacheSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=256,
            head_size_v=256,
            dtype=torch.bfloat16,
        )
        gdp = LegacyMambaSpec(
            block_size=128,
            shapes=((6, 576), (3, 64, 128)),
            dtypes=(torch.bfloat16, torch.float32),
            mamba_cache_mode="align",
            num_speculative_blocks=3,
        )
        config = KVCacheConfig(
            num_blocks=512,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(["dsa"], dsa),
                KVCacheGroupSpec(["gdp"], gdp),
            ],
        )
        coordinator = AscendHybridKVCacheCoordinator(
            config,
            max_model_len=16384,
            max_in_flight_tokens=512,
            enable_caching=True,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            scheduler_block_size=128,
            hash_block_size=128,
        )
        managers = coordinator.single_type_managers
        dsa_manager, mamba_manager = managers
        prompt_len, split = 8011, 7936
        hashes = [bytes([(index + 1) % 256]) * 32 for index in range(64)]
        cold = SimpleNamespace(
            request_id="cold",
            block_hashes=hashes,
            num_prompt_tokens=prompt_len,
            shared_prefix_boundary=None,
            status=RequestStatus.RUNNING,
        )

        # Cold prefill: first chunk ends at the 7936 cache boundary and
        # materializes the GDP state block used by the cache.
        for manager in managers:
            manager.allocate_new_blocks("cold", split, split)
        coordinator.cache_blocks(cold, split)
        cold_after_first = list(mamba_manager.req_to_blocks["cold"])
        self.assertEqual(len(cold_after_first), (split + 127) // 128 + 3)
        self.assertTrue(cold_after_first[0].is_null)
        cached_state_block = cold_after_first[split // 128 - 1]
        self.assertFalse(cached_state_block.is_null)
        self.assertIsNotNone(cached_state_block.block_hash)
        self.assertEqual(sum(not block.is_null for block in cold_after_first), 4)

        # Second chunk crosses into token block 62 and writes the running
        # state to a new column, leaving the cached boundary block in place.
        for manager in managers:
            manager.allocate_new_blocks("cold", prompt_len, prompt_len)
        coordinator.cache_blocks(cold, prompt_len)
        cold_dsa = list(dsa_manager.req_to_blocks["cold"])
        cold_mamba = list(mamba_manager.req_to_blocks["cold"])
        self.assertEqual(len(cold_dsa), (prompt_len + 127) // 128)
        self.assertEqual(len(cold_mamba), (prompt_len + 127) // 128 + 3)
        self.assertIs(cold_mamba[split // 128 - 1], cached_state_block)
        self.assertFalse(cold_mamba[split // 128].is_null)
        self.assertEqual(mamba_manager.last_state_block_idx["cold"], split // 128 - 1)

        # Hit path: find the prefix, adopt the cached blocks, and run only the
        # 75-token suffix.  The manager must append four speculative columns on
        # top of the 62 hit columns, exactly like the cold path's final layout.
        hits, hit_length, _ = coordinator.find_longest_cache_hit(hashes, prompt_len)
        self.assertEqual(hit_length, split)
        self.assertIs(hits[1][split // 128 - 1], cached_state_block)
        self.assertEqual(sum(not block.is_null for block in hits[1]), 1)
        coordinator.allocate_new_computed_blocks(
            "hit",
            hits,
            num_local_computed_tokens=split,
            num_external_computed_tokens=0,
            num_tokens_main_model=prompt_len,
        )
        for manager in managers:
            manager.allocate_new_blocks("hit", prompt_len, prompt_len)

        hit_dsa = list(dsa_manager.req_to_blocks["hit"])
        hit_mamba = list(mamba_manager.req_to_blocks["hit"])
        self.assertEqual(len(hit_dsa), len(cold_dsa))
        self.assertEqual(len(hit_mamba), len(cold_mamba))
        self.assertIs(hit_mamba[split // 128 - 1], cached_state_block)
        self.assertIsNot(hit_mamba[split // 128], cached_state_block)
        self.assertFalse(hit_mamba[split // 128].is_null)
        self.assertEqual(mamba_manager.last_state_block_idx["hit"], split // 128 - 1)

        # Releasing the request-side references must not mutate or drop the
        # cached boundary state block.
        manager_hash = get_block_hash(cached_state_block.block_hash)
        manager_group = mamba_manager.kv_cache_group_id
        coordinator.free(cold)
        cached_after_free = mamba_manager.block_pool.get_cached_block(manager_hash, [manager_group])
        self.assertIsNotNone(cached_after_free)
        self.assertIs(
            cached_after_free[0],
            cached_state_block,
        )


if __name__ == "__main__":
    unittest.main()
