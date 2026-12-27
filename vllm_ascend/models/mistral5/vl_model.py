# SPDX-License-Identifier: Apache-2.0
"""Ascend multimodal wrapper for Mistral 5 Nano (Pixtral vision + patch_merge)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import fields

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.pixtral import (
    PATCH_MERGE,
    PixtralDummyInputsBuilder,
    PixtralImagePixelInputs,
    PixtralMultiModalProcessor,
    PixtralProcessingInfo,
    VisionEncoderArgs,
)
from vllm.model_executor.models.utils import StageMissingLayer, init_vllm_registered_model, maybe_prefix
from vllm.models.mistral.mistral5.nvidia.model import (  # type: ignore[import-not-found]
    Mistral5ForConditionalGeneration,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.parse import ImageProcessorItems
from vllm.multimodal.processing import PromptUpdateDetails
from vllm.multimodal.processing.processor import PromptReplacement, PromptUpdate

from .vision import (
    AscendPatchMerger,
    AscendPixtralVisionTransformer,
    AscendVisionLanguageAdapter,
)

_IMAGE_TOKEN_ID = 10
_IMAGE_BREAK_TOKEN_ID = 12
_IMAGE_END_TOKEN_ID = 13


def _is_stage_missing(module: nn.Module | None) -> bool:
    return module is None or isinstance(module, StageMissingLayer)


class AscendPixtralMultiModalProcessor(PixtralMultiModalProcessor):
    """Validate the Nano image token layout and expose the Pixtral replacements."""

    def _get_prompt_updates(
        self,
        mm_items,
        hf_processor_mm_kwargs,
        out_mm_kwargs,
    ) -> Sequence[PromptUpdate]:
        del out_mm_kwargs
        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        ids = (processor.image_token_id, processor.image_break_id, processor.image_end_id)
        expected = (_IMAGE_TOKEN_ID, _IMAGE_BREAK_TOKEN_ID, _IMAGE_END_TOKEN_ID)
        if ids != expected:
            raise ValueError(
                "Mistral 5 Nano expects image token ids (token, break, end) = "
                f"{expected}, got {ids}; check that the checkpoint uses tekken.json"
            )

        image_break_id = processor.image_break_id
        image_token_id = processor.image_token_id
        image_end_id = processor.image_end_id

        def get_replacement(item_idx: int):
            images = mm_items.get_items("image", ImageProcessorItems)
            image_size = images.get_image_size(item_idx)
            _, nrows, ncols = processor.image_processor.get_number_of_image_patches(
                image_size.height,
                image_size.width,
            )
            tokens = ([image_token_id] * ncols + [image_break_id]) * nrows
            tokens[-1] = image_end_id
            return PromptUpdateDetails.select_token_id(tokens, image_token_id)

        return [
            PromptReplacement(
                modality="image",
                target=[],  # The chat template already inserted the real tokens.
                replacement=get_replacement,
            )
        ]


@MULTIMODAL_REGISTRY.register_processor(
    AscendPixtralMultiModalProcessor,
    info=PixtralProcessingInfo,
    dummy_inputs=PixtralDummyInputsBuilder,
)
class AscendMistral5NanoForConditionalGeneration(Mistral5ForConditionalGeneration):
    """Text decoder identity plus an NPU-friendly Pixtral vision tower.

    The wrapper inherits upstream multimodal registration, hybrid-cache hooks
    and encoder-cache handling.  It only swaps the text decoder constructor
    and the vision tower/projector implementations, keeping their state-dict
    names unchanged.  In ``--language-model-only`` mode ``_mark_tower_model``
    replaces the tower modules with ``StageMissingLayer`` placeholders, so the
    existing text-only launch path behaves as before.
    """

    hf_to_vllm_mapper = Mistral5ForConditionalGeneration.hf_to_vllm_mapper
    packed_modules_mapping = Mistral5ForConditionalGeneration.packed_modules_mapping
    supports_tower_connector_lora = True
    supports_encoder_tp_data = True
    encoder_cudagraph_pixel_key = "images"
    language_model: nn.Module

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        self.config = config
        self.multimodal_config = vllm_config.model_config.multimodal_config

        dataclass_fields = {field.name for field in fields(VisionEncoderArgs)}
        vision_args = {key: value for key, value in config.vision_config.to_dict().items() if key in dataclass_fields}
        self.vision_args = VisionEncoderArgs(**vision_args)

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )
        if hasattr(self.language_model, "get_model_state_cls"):
            self.get_model_state_cls = self.language_model.get_model_state_cls
        # Keep the text decoder's hybrid contiguous-cache layout explicit on
        # the wrapper as well (the text model sets this in its own __init__).
        from vllm_ascend.attention.attention_v1 import AscendAttentionBackend

        AscendAttentionBackend.uses_contiguous_cache_components = True

        with self._mark_tower_model(vllm_config, "image"):
            self.vision_encoder = AscendPixtralVisionTransformer(
                self.vision_args,
                prefix=maybe_prefix(prefix, "vision_encoder"),
            )
            self.pre_mm_projector_norm = (
                RMSNorm(self.vision_args.hidden_size, eps=1e-5)
                if self.vision_args.add_pre_mm_projector_layer_norm
                else None
            )
            self.patch_merger = (
                AscendPatchMerger(
                    vision_encoder_dim=self.vision_args.hidden_size,
                    spatial_merge_size=self.vision_args.spatial_merge_size,
                    use_mlp_bias=False,
                    prefix=maybe_prefix(prefix, "patch_merger"),
                )
                if self.vision_args.mm_projector_id == PATCH_MERGE
                else None
            )
            self.vision_language_adapter = AscendVisionLanguageAdapter(
                self.vision_args,
                dim=config.text_config.hidden_size,
                prefix=maybe_prefix(prefix, "vision_language_adapter"),
            )

        if isinstance(self.vision_language_adapter, AscendVisionLanguageAdapter):
            self.vision_language_adapter.gelu.approximate = (
                "tanh" if getattr(config.vision_config, "projector_gelu_tanh_approximate", False) else "none"
            )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors
        self._sync_moe_metadata_from_language_model()

    def _sync_moe_metadata_from_language_model(self) -> None:
        lm = self.language_model
        for name in (
            "expert_weights",
            "moe_layers",
            "num_moe_layers",
            "num_expert_groups",
            "num_shared_experts",
            "num_routed_experts",
            "num_logical_experts",
            "num_physical_experts",
            "num_local_physical_experts",
            "num_redundant_experts",
        ):
            setattr(self, name, getattr(lm, name, 0 if name.startswith("num_") else []))

    def set_eplb_state(self, expert_load_view, logical_to_physical_map, logical_replica_count) -> None:
        self.language_model.set_eplb_state(expert_load_view, logical_to_physical_map, logical_replica_count)
        self._sync_moe_metadata_from_language_model()

    def update_physical_experts_metadata(self, num_physical_experts: int, num_local_physical_experts: int) -> None:
        self.language_model.update_physical_experts_metadata(num_physical_experts, num_local_physical_experts)
        self._sync_moe_metadata_from_language_model()

    def _parse_and_validate_image_input(self, **kwargs: object) -> PixtralImagePixelInputs | None:
        images = kwargs.pop("images", None)
        if images is None:
            return None
        return PixtralImagePixelInputs(type="pixel_values", images=images)  # type: ignore[arg-type]

    def encode_images(self, images: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        if _is_stage_missing(self.vision_encoder):
            return ()
        image_features = self.vision_encoder(list(images))
        feature_sizes = [feature.shape[0] for feature in image_features]
        features = torch.cat(image_features)
        if not _is_stage_missing(self.pre_mm_projector_norm):
            features = self.pre_mm_projector_norm(features)
        if not _is_stage_missing(self.patch_merger):
            merge_square = self.vision_args.spatial_merge_size**2
            patch_size = self.vision_args.patch_size
            grid_sizes = [(img.shape[-2] // patch_size, img.shape[-1] // patch_size) for img in images]
            feature_sizes = [size // merge_square for size in feature_sizes]
            features = self.patch_merger(features, image_sizes=grid_sizes)
        embeds = self.vision_language_adapter(features)
        return tuple(torch.split(embeds, feature_sizes, dim=0))

    def embed_multimodal(self, **kwargs: object):
        image_input = self._parse_and_validate_image_input(**kwargs)
        if image_input is None:
            return []
        return self.embed_images(image_input["images"])

    def get_mm_mapping(self):
        from vllm.model_executor.models.module_mapping import MultiModelKeys

        return MultiModelKeys.from_string_field(
            language_model="language_model.",
            connector="vision_language_adapter.",
            tower_model="vision_encoder",
        )

    def get_mm_lora_token_counts(self, *, modality: str, mm_kwargs, num_mm_embeds: int) -> tuple[int, int | None]:
        del modality, mm_kwargs
        if _is_stage_missing(self.patch_merger):
            return num_mm_embeds, num_mm_embeds
        merge_size = self.vision_args.spatial_merge_size
        return num_mm_embeds * (merge_size**2), num_mm_embeds

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load Mistral-native text weights and Pixtral vision/connector weights."""
        vision_stacked_params = (
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
            (".qkv_proj", ".wq", "q"),
            (".qkv_proj", ".wk", "k"),
            (".qkv_proj", ".wv", "v"),
            (".gate_up_proj", ".w1", 0),
            (".gate_up_proj", ".w3", 1),
        )
        vision_name_remap = {".wo.": ".o_proj.", ".w2.": ".down_proj."}

        def is_vision_encoder(name: str) -> bool:
            return name.startswith(("vision_encoder.", "vision_tower."))

        def is_patch_merger(name: str) -> bool:
            return name.startswith("patch_merger.")

        def is_pre_norm(name: str) -> bool:
            return name.startswith("pre_mm_projector_norm.")

        def is_adapter(name: str) -> bool:
            return name.startswith(("vision_language_adapter.", "multi_modal_projector."))

        vision_encoder_params = (
            dict(self.vision_encoder.named_parameters()) if not _is_stage_missing(self.vision_encoder) else {}
        )
        patch_merger_params = (
            dict(self.patch_merger.named_parameters()) if not _is_stage_missing(self.patch_merger) else {}
        )
        pre_norm_params = (
            dict(self.pre_mm_projector_norm.named_parameters())
            if not _is_stage_missing(self.pre_mm_projector_norm)
            else {}
        )
        adapter_params = (
            dict(self.vision_language_adapter.named_parameters())
            if not _is_stage_missing(self.vision_language_adapter)
            else {}
        )
        loaded: set[str] = set()

        def normalize_name(name: str) -> str | None:
            if name.startswith("mm_embeddings."):
                name = name[len("mm_embeddings.") :]
            if name.startswith("model.language_model."):
                name = name[len("model.") :]
            elif name.startswith("model.vision_tower."):
                name = "vision_encoder." + name[len("model.vision_tower.") :]
            elif name.startswith("model.multi_modal_projector."):
                name = "vision_language_adapter." + name[len("model.multi_modal_projector.") :]
            if name.startswith("image_tokens_fake_quantizer") or ".image_tokens_fake_quantizer" in name:
                return None
            if name.startswith("mtp_"):
                return None
            name = name.replace(".linear_1.", ".w_in.").replace(".linear_2.", ".w_out.")
            name = name.replace("vision_language_projection.0.", "vision_language_adapter.w_in.")
            name = name.replace("vision_language_projection.2.", "vision_language_adapter.w_out.")
            if name == "vision_language_projection.2.weight":
                name = "vision_language_adapter.w_out.weight"
            return name

        def text_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for raw_name, weight in weights:
                name = normalize_name(raw_name)
                if name is None:
                    continue
                if is_vision_encoder(name):
                    if _is_stage_missing(self.vision_encoder):
                        continue
                    trimmed = name.split(".", 1)[1]
                    for param_name, shard_name, shard_id in vision_stacked_params:
                        if shard_name in trimmed:
                            trimmed = trimmed.replace(shard_name, param_name)
                            param = vision_encoder_params.get(trimmed)
                            if param is None:
                                raise KeyError(f"Unmapped vision encoder parameter {trimmed} from {raw_name}")
                            param.weight_loader(param, weight, shard_id)
                            loaded.add(f"vision_encoder.{trimmed}")
                            break
                    else:
                        for old, new in vision_name_remap.items():
                            if old in trimmed:
                                trimmed = trimmed.replace(old, new)
                                break
                        param = vision_encoder_params.get(trimmed)
                        if param is None:
                            raise KeyError(f"Unmapped vision encoder parameter {trimmed} from {raw_name}")
                        loader = getattr(param, "weight_loader", default_weight_loader)
                        loader(param, weight)
                        loaded.add(f"vision_encoder.{trimmed}")
                    continue
                if is_patch_merger(name):
                    if _is_stage_missing(self.patch_merger):
                        continue
                    trimmed = name.split(".", 1)[1]
                    param = patch_merger_params[trimmed]
                    loader = getattr(param, "weight_loader", default_weight_loader)
                    loader(param, weight)
                    loaded.add(f"patch_merger.{trimmed}")
                    continue
                if is_pre_norm(name):
                    if _is_stage_missing(self.pre_mm_projector_norm):
                        continue
                    trimmed = name.split(".", 1)[1]
                    param = pre_norm_params[trimmed]
                    default_weight_loader(param, weight)
                    loaded.add(f"pre_mm_projector_norm.{trimmed}")
                    continue
                if is_adapter(name):
                    if _is_stage_missing(self.vision_language_adapter):
                        continue
                    trimmed = name.split(".", 1)[1]
                    if name.startswith("multi_modal_projector."):
                        rest = name[len("multi_modal_projector.") :]
                        if rest.startswith("linear_1."):
                            trimmed = "w_in." + rest.rsplit(".", 1)[-1]
                        elif rest.startswith("linear_2."):
                            trimmed = "w_out." + rest.rsplit(".", 1)[-1]
                    param = adapter_params.get(trimmed)
                    if param is None:
                        raise KeyError(f"Unmapped vision adapter parameter {trimmed} from {raw_name}")
                    loader = getattr(param, "weight_loader", default_weight_loader)
                    loader(param, weight)
                    loaded.add(f"vision_language_adapter.{trimmed}")
                    continue
                yield name.removeprefix("language_model."), weight

        text_loaded = self.language_model.load_weights(text_weights())
        if text_loaded:
            loaded.update(f"language_model.{name}" for name in text_loaded)
        return loaded


__all__ = ["AscendMistral5NanoForConditionalGeneration", "AscendPixtralMultiModalProcessor"]
