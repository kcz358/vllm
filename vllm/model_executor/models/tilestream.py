# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers import BatchFeature
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.qwen2_audio.modeling_qwen2_audio import Qwen2AudioEncoder
from transformers.models.voxtral_realtime.feature_extraction_voxtral_realtime import (
    VoxtralRealtimeFeatureExtractor,
)

from vllm.config import VllmConfig
from vllm.model_executor.layers.attention.mm_encoder_attention import (
    MMEncoderAttention,
)
from vllm.model_executor.models.aero_realtime import (
    AeroRealtimeDummyInputsBuilder,
    AeroRealtimeForConditionalGeneration,
    AeroRealtimeMultiModalProcessor,
    AeroRealtimeProcessingInfo,
)
from vllm.model_executor.models.causal_audio import (
    CausalAudioAttention,
    CausalAudioState,
    causal_audio_conv,
    encode_causal_audio,
)
from vllm.model_executor.models.interfaces import IsHybrid
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLM
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3LLMForCausalLM,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import (
    DictEmbeddingItems,
    ModalityDataItems,
    MultiModalDataParser,
)
from vllm.multimodal.processing import PromptReplacement, PromptUpdate
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.tilestream import TileStreamConfig
from vllm.transformers_utils.processor import cached_get_processor
from vllm.transformers_utils.processors.tilestream import TileStreamProcessor
from vllm.utils.cache import LRUCache
from vllm.utils.torch_utils import async_tensor_h2d


def _stream_video_field_config(
    inputs: Mapping[str, torch.Tensor],
) -> Mapping[str, MultiModalFieldConfig]:
    patch_counts = inputs["video_num_patches"].reshape(-1)
    frame_counts = inputs["video_num_frames"].reshape(-1)
    return {
        "pixel_values_videos": MultiModalFieldConfig.flat_from_sizes(
            "video", patch_counts
        ),
        "video_patch_positions": MultiModalFieldConfig.flat_from_sizes(
            "video", patch_counts, keep_on_cpu=True
        ),
        "video_frame_patch_counts": MultiModalFieldConfig.flat_from_sizes(
            "video", frame_counts, keep_on_cpu=True
        ),
        "video_source_grid_hw": MultiModalFieldConfig.flat_from_sizes(
            "video", frame_counts, keep_on_cpu=True
        ),
        "video_frame_pts": MultiModalFieldConfig.flat_from_sizes(
            "video", frame_counts, keep_on_cpu=True
        ),
        "video_num_patches": MultiModalFieldConfig.batched(
            "video", keep_on_cpu=True
        ),
        "video_num_frames": MultiModalFieldConfig.batched(
            "video", keep_on_cpu=True
        ),
    }


class TileStreamMultiModalDataParser(MultiModalDataParser):
    def _parse_video_data(self, data: object) -> ModalityDataItems[Any, Any] | None:
        if isinstance(data, dict):
            fields = {
                "pixel_values_videos",
                "video_patch_positions",
                "video_frame_patch_counts",
                "video_source_grid_hw",
                "video_frame_pts",
                "video_num_patches",
                "video_num_frames",
            }
            return DictEmbeddingItems(
                data,
                modality="video",
                required_fields=fields,
                fields_factory=_stream_video_field_config,
            )
        return super()._parse_video_data(data)


class TileStreamProcessingInfo(AeroRealtimeProcessingInfo):
    def get_hf_config(self) -> TileStreamConfig:
        return self.ctx.get_hf_config(TileStreamConfig)

    def get_hf_processor(self, **kwargs: object) -> TileStreamProcessor:
        kwargs.pop("aero_text_stream_id", None)
        return self.ctx.get_hf_processor(
            TileStreamProcessor,
            causal_audio=bool(self.get_hf_config().audio_causal_window),
            **kwargs,
        )

    def get_feature_extractor(
        self, **kwargs: object
    ) -> VoxtralRealtimeFeatureExtractor:
        return self.get_hf_processor(**kwargs).feature_extractor

    def _audio_profile_tokens(self) -> int:
        extractor = self.get_feature_extractor()
        return extractor.sampling_rate // (4 * extractor.hop_length)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        limits = dict(super().get_supported_mm_limits())
        if not self.get_hf_config().enable_audio:
            limits.pop("audio")
        return limits

    def get_data_parser(self):
        target_sr = (
            self.get_feature_extractor().sampling_rate
            if self.get_hf_config().enable_audio
            else None
        )
        parser = TileStreamMultiModalDataParser(
            target_sr=target_sr,
            target_channels=1,
        )
        parse_audio = parser._parse_audio_data

        def parse_audio_data(data):
            if isinstance(data, dict) and "audio_chunks_per_item" in data:
                return DictEmbeddingItems(
                    data,
                    modality="audio",
                    required_fields={
                        "input_features",
                        "audio_attention_mask",
                        "audio_chunks_per_item",
                    },
                    fields_factory=lambda fields: {
                        "input_features": MultiModalFieldConfig.batched("audio"),
                        "audio_attention_mask": MultiModalFieldConfig.batched("audio"),
                        "audio_chunks_per_item": MultiModalFieldConfig.batched(
                            "audio", keep_on_cpu=True
                        ),
                    },
                )
            return parse_audio(data)

        parser._parse_audio_data = parse_audio_data
        return parser


class TileStreamMultiModalProcessor(AeroRealtimeMultiModalProcessor):
    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        fields: dict[str, MultiModalFieldConfig] = {}
        if "audio_chunks_per_item" in hf_inputs:
            fields.update(
                input_features=MultiModalFieldConfig.batched("audio"),
                audio_attention_mask=MultiModalFieldConfig.batched("audio"),
                audio_chunks_per_item=MultiModalFieldConfig.batched(
                    "audio", keep_on_cpu=True
                ),
            )
        if "video_num_patches" in hf_inputs:
            fields.update(_stream_video_field_config(hf_inputs))
        return fields or super()._get_mm_fields_config(
            hf_inputs, hf_processor_mm_kwargs
        )

    def _get_prompt_updates(
        self,
        mm_items,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        config = self.info.get_hf_config()
        updates: list[PromptUpdate] = []
        video_items = out_mm_kwargs.get_data().get("video_num_patches")
        if video_items is None:
            return super()._get_prompt_updates(
                mm_items, hf_processor_mm_kwargs, out_mm_kwargs
            )
        if video_items is not None:
            video_counts = [
                int(value) // config.codec_block_size**2
                for value in video_items
            ]

            def replace_video(item_idx: int) -> list[int]:
                return [config.video_token_index] * video_counts[item_idx]

            updates.append(
                PromptReplacement(
                    modality="video",
                    target=[config.video_token_index],
                    replacement=replace_video,
                )
            )
        audio_items = out_mm_kwargs.get_data().get("audio_chunks_per_item")
        if audio_items is not None:
            audio_counts = [int(value) for value in audio_items]

            def replace_audio(item_idx: int) -> list[int]:
                return [config.audio_token_index] * audio_counts[item_idx]

            updates.append(
                PromptReplacement(
                    modality="audio",
                    target=[config.audio_token_index],
                    replacement=replace_audio,
                )
            )
        return updates


class ChunkedQwen2AudioEncoder(Qwen2AudioEncoder):
    def forward(self, input_features, attention_mask=None, **kwargs):
        features = input_features.to(self.conv1.weight.dtype)
        hidden = nn.functional.gelu(self.conv1(features))
        hidden = nn.functional.gelu(self.conv2(hidden)).transpose(1, 2)
        hidden = hidden + self.embed_positions.weight[: hidden.shape[1]]
        hidden = nn.functional.dropout(hidden, p=self.dropout, training=self.training)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=None, **kwargs)
        hidden = self.avg_pooler(hidden.transpose(1, 2)).transpose(1, 2)
        return BaseModelOutput(last_hidden_state=self.layer_norm(hidden))

    def _causal_positions(self, start, end):
        weight = self.embed_positions.weight
        if end <= len(weight):
            return weight[start:end]
        steps = torch.arange(max(start, len(weight)), end, device=weight.device)
        half = weight.shape[-1] // 2
        inv_freq = torch.exp(
            torch.arange(half, device=weight.device) * (-np.log(10000) / (half - 1))
        )
        angles = steps.float()[:, None] * inv_freq
        extra = torch.cat((angles.sin(), angles.cos()), dim=-1).to(weight.dtype)
        return torch.cat((weight[start:], extra), dim=0)

    def forward_causal(self, mel, state: CausalAudioState | None, window: int):
        x, tails = causal_audio_conv(self.conv1, self.conv2, mel, state)
        start = state.position if state is not None else 0
        end = start + x.shape[1]
        hidden = x + self._causal_positions(start, end)
        attend = CausalAudioAttention(x, state, window)
        for layer in self.layers:
            attn = layer.self_attn
            normed = layer.self_attn_layer_norm(hidden)
            q = attn._shape(attn.q_proj(normed) * attn.scaling, x.shape[1], 1)
            k = attn._shape(attn.k_proj(normed), x.shape[1], 1)
            v = attn._shape(attn.v_proj(normed), x.shape[1], 1)
            output = attend(q, k, v, scale=1.0)
            hidden = hidden + attn.out_proj(output.transpose(1, 2).reshape_as(x))
            normed = layer.final_layer_norm(hidden)
            hidden = hidden + layer.fc2(layer.activation_fn(layer.fc1(normed)))
            if hidden.dtype == torch.float16:
                limit = torch.finfo(hidden.dtype).max - 1000
                hidden = hidden.clamp(-limit, limit)
        hidden = self.avg_pooler(hidden.transpose(1, 2)).transpose(1, 2)
        return self.layer_norm(hidden), CausalAudioState(end, tails, attend.kv)


class TileStreamSparseVisionTransformer(Qwen3_VisionTransformer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sparse_grid_cache = LRUCache(capacity=16)

    def _grid_interpolation(self, grid_h: int, grid_w: int):
        key = (grid_h, grid_w, self.device, self.pos_embed.weight.dtype)
        cached = self._sparse_grid_cache.get(key)
        if cached is not None:
            return cached
        h = torch.linspace(
            0, self.num_grid_per_side - 1, grid_h, device=self.device
        )
        w = torch.linspace(
            0, self.num_grid_per_side - 1, grid_w, device=self.device
        )
        hf, wf = h.floor().long(), w.floor().long()
        hc = (hf + 1).clamp(max=self.num_grid_per_side - 1)
        wc = (wf + 1).clamp(max=self.num_grid_per_side - 1)
        dh, dw = h - hf, w - wf
        rows = torch.arange(grid_h, device=self.device).repeat_interleave(grid_w)
        cols = torch.arange(grid_w, device=self.device).repeat(grid_h)
        corners = torch.stack(
            [
                hf[rows] * self.num_grid_per_side + wf[cols],
                hf[rows] * self.num_grid_per_side + wc[cols],
                hc[rows] * self.num_grid_per_side + wf[cols],
                hc[rows] * self.num_grid_per_side + wc[cols],
            ]
        )
        weights = torch.stack(
            [
                (1 - dh[rows]) * (1 - dw[cols]),
                (1 - dh[rows]) * dw[cols],
                dh[rows] * (1 - dw[cols]),
                dh[rows] * dw[cols],
            ]
        ).to(self.pos_embed.weight.dtype)
        self._sparse_grid_cache[key] = (corners, weights)
        return corners, weights

    def _sparse_pos_embed(
        self,
        positions: torch.Tensor,
        grids: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        positions_cpu = positions.to(device="cpu", dtype=torch.long).numpy()
        grids_cpu = grids.to(device="cpu", dtype=torch.long).numpy()
        patch_grids = grids_cpu[positions_cpu[:, 0]]
        output = torch.empty(
            positions.shape[0], self.hidden_size, device=self.device, dtype=dtype
        )
        unique_grids = np.unique(patch_grids, axis=0)
        for grid in unique_grids:
            grid_h, grid_w = (int(value) for value in grid)
            indices = np.flatnonzero((patch_grids == grid).all(axis=-1))
            coords = positions_cpu[indices, 1:]
            flat = async_tensor_h2d(
                coords[:, 0] * grid_w + coords[:, 1], self.device
            )
            corners, weights = self._grid_interpolation(grid_h, grid_w)
            embedded = (
                (
                    self.pos_embed(corners.index_select(1, flat))
                    * weights.index_select(1, flat)[..., None]
                )
                .sum(0)
                .to(dtype)
            )
            if len(unique_grids) == 1:
                return embedded
            output.index_copy_(0, async_tensor_h2d(indices, self.device), embedded)
        return output

    def forward_sparse(
        self,
        patches: torch.Tensor,
        positions: torch.Tensor,
        frame_patch_counts: torch.Tensor,
        source_grid_hw: torch.Tensor,
    ) -> torch.Tensor:
        patches = patches.to(device=self.device, dtype=self.dtype, non_blocking=True)
        positions = positions.to(device="cpu", dtype=torch.long)
        frame_patch_counts = frame_patch_counts.to(device="cpu", dtype=torch.long)
        source_grid_hw = source_grid_hw.to(device="cpu", dtype=torch.long)
        if patches.ndim == 5:
            patches = patches.reshape(patches.shape[0], -1)
        hidden = self.patch_embed(patches)
        hidden = hidden + self._sparse_pos_embed(
            positions, source_grid_hw, hidden.dtype
        )

        selected = async_tensor_h2d(positions[:, 1:].contiguous(), self.device)
        max_grid = int(source_grid_hw.max().item())
        cos, sin = self.rotary_pos_emb.get_cos_sin(max_grid)
        rotary_cos = cos[selected].flatten(1)
        rotary_sin = sin[selected].flatten(1)
        counts = frame_patch_counts.numpy().astype(np.int32)
        cu = np.concatenate([np.zeros(1, dtype=np.int32), counts.cumsum()])
        device = self.device
        cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(
            self.attn_backend,
            cu,
            self.hidden_size,
            self.tp_size,
            device,
            fp8_padded_hidden_size=self.fp8_padded_hidden_size,
        )
        cu_seqlens = cu_seqlens.to(device=device, dtype=torch.int32)
        metadata = {
            "cu_seqlens": cu_seqlens,
            "sequence_lengths": MMEncoderAttention.maybe_compute_seq_lens(
                self.attn_backend, cu, device
            ),
            "max_seqlen": torch.tensor(
                MMEncoderAttention.compute_max_seqlen(self.attn_backend, cu),
                dtype=torch.int32,
            ),
        }
        hidden = hidden.unsqueeze(1)
        for block in self.blocks:
            hidden = block(
                hidden,
                cu_seqlens=metadata["cu_seqlens"],
                rotary_pos_emb_cos=rotary_cos,
                rotary_pos_emb_sin=rotary_sin,
                max_seqlen=metadata["max_seqlen"],
                sequence_lengths=metadata["sequence_lengths"],
            )
        return self.merger(hidden)


@MULTIMODAL_REGISTRY.register_processor(
    TileStreamMultiModalProcessor,
    info=TileStreamProcessingInfo,
    dummy_inputs=AeroRealtimeDummyInputsBuilder,
)
class TileStreamForConditionalGeneration(
    AeroRealtimeForConditionalGeneration
):
    supports_incremental_mrope = True
    supports_mm_encoder_reordering = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        nn.Module.__init__(self)
        config: TileStreamConfig = vllm_config.model_config.hf_config
        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = vllm_config.model_config.multimodal_config
        self.video_processor = cached_get_processor(
            self.model_config.model,
            revision=self.model_config.revision,
            trust_remote_code=self.model_config.trust_remote_code,
            processor_cls=TileStreamProcessor,
        ).video_processor
        self.supports_mm_encoder_reordering = vllm_config.lora_config is None
        self.use_data_parallel = self.multimodal_config.mm_encoder_tp_mode == "data"
        self._init_video_pruning(self.multimodal_config)
        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = TileStreamSparseVisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "visual"),
            )
        self.use_deepstack = False
        self.deepstack_num_level = 0
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = 0
        if config.enable_audio:
            with self._mark_tower_model(vllm_config, "audio"):
                self.audio_tower = ChunkedQwen2AudioEncoder(config.audio_config)
                self.multi_modal_projector = nn.Linear(
                    config.audio_hidden_size, config.hidden_size
                )
        with self._mark_language_model(vllm_config):
            lm_cls = (
                Qwen3_5ForCausalLM
                if config.backbone_family == "qwen3_5"
                else Qwen3LLMForCausalLM
            )
            lm_config = (
                vllm_config
                if config.backbone_family == "qwen3_5"
                else vllm_config.with_hf_config(config.text_config)
            )
            self.language_model = lm_cls(
                vllm_config=lm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]:
        if self.config.enable_audio:
            return super().load_weights(weights)
        direct_weights = []
        other_weights = []
        for name, weight in weights:
            if name.startswith("lm_head."):
                direct_weights.append((f"language_model.{name}", weight))
            else:
                other_weights.append((name, weight))
        loader = AutoWeightsLoader(self)
        return loader.load_weights(direct_weights) | loader.load_weights(
            other_weights, mapper=self.hf_to_vllm_mapper
        )

    def get_mm_mapping(self) -> MultiModelKeys:
        if self.config.enable_audio:
            return super().get_mm_mapping()
        return MultiModelKeys.from_string_field(
            language_model="language_model", tower_model="visual."
        )

    @staticmethod
    def _get_video_token_count(processor: object, video: object) -> int:
        if isinstance(video, Mapping) and "video_num_patches" in video:
            patches = torch.as_tensor(video["video_num_patches"])
            return int(patches.sum().item()) // int(
                processor.image_processor.merge_size**2
            )
        return AeroRealtimeForConditionalGeneration._get_video_token_count(
            processor, video
        )

    @classmethod
    def _build_realtime_delta(
        cls,
        tokenizer: object,
        state,
        *,
        num_audio_tokens: int,
        video_token_id: int,
        num_video_tokens: int = 0,
        text_prefix: str = "",
        timestamp: float | None = None,
    ) -> list[int]:
        parts: list[str] = []
        if not state.chat_started:
            parts.append(
                "<|im_start|>system\nYou are a helpful assistant"
                "<|im_end|>\n<|im_start|>user\n"
            )
            state.chat_started = True
        if text_prefix:
            if state.audio_segment_open:
                parts.append("<|audio_end|>")
                state.audio_segment_open = False
            parts.append(text_prefix)
        if num_audio_tokens > 0:
            if not state.audio_segment_open:
                parts.append("<|audio_start|>")
                state.audio_segment_open = True
            parts.append("<|audio_pad|>")
        if num_video_tokens > 0:
            if state.audio_segment_open:
                parts.append("<|audio_end|>")
                state.audio_segment_open = False
            if timestamp is not None:
                parts.append(f"<{timestamp:.1f} seconds>")
            parts.append("<|vision_start|>")
            parts.extend(["<|video_pad|>"] * num_video_tokens)
            parts.append("<|vision_end|>")
        return tokenizer.encode("".join(parts)) if parts else []

    def _parse_and_validate_multimodal_inputs(self, **kwargs: object):
        patches = kwargs.pop("pixel_values_videos", None)
        positions = kwargs.pop("video_patch_positions", None)
        parsed: dict[str, object] = {}
        image = self._parse_and_validate_image_input(**kwargs)
        if image is not None:
            parsed["image"] = image
        audio = self._parse_and_validate_audio_input(**kwargs)
        if audio is not None:
            parsed["audio"] = audio
            text_stream_ids = kwargs.pop("text_stream_ids", None)
            if text_stream_ids is not None:
                parsed["text_stream_ids"] = text_stream_ids
        if patches is not None and positions is not None:
            parsed["video"] = {
                "pixel_values_videos": patches,
                "video_patch_positions": positions,
                "video_frame_patch_counts": kwargs.pop(
                    "video_frame_patch_counts"
                ),
                "video_source_grid_hw": kwargs.pop("video_source_grid_hw"),
                "video_num_patches": kwargs.pop("video_num_patches", None),
                "video_num_frames": kwargs.pop("video_num_frames", None),
            }
        else:
            video = self._parse_and_validate_video_input(
                pixel_values_videos=patches, **kwargs
            )
            if video is not None:
                parsed["video"] = video
        return parsed

    def get_mrope_input_positions(self, input_tokens, mm_features):
        codec_features = [
            feature
            for feature in mm_features
            if feature.modality == "video"
            and "video_patch_positions" in feature.data
        ]
        if not codec_features:
            return super().get_mrope_input_positions(input_tokens, mm_features)

        positions: list[np.ndarray] = []
        cursor = 0
        token_offset = 0
        block_size = self.config.codec_block_size
        for feature in sorted(codec_features, key=lambda item: item.mm_position.offset):
            offset = feature.mm_position.offset
            text_len = offset - token_offset
            if text_len:
                text = np.arange(cursor, cursor + text_len, dtype=np.int64)
                positions.append(np.broadcast_to(text, (3, text_len)))
                cursor += text_len

            patch_positions = feature.data["video_patch_positions"].data
            frame_counts = feature.data["video_frame_patch_counts"].data
            grid_hw = feature.data["video_source_grid_hw"].data
            patch_positions = torch.as_tensor(patch_positions).reshape(-1, 3)
            frame_counts = torch.as_tensor(frame_counts).reshape(-1)
            grid_hw = torch.as_tensor(grid_hw).reshape(-1, 2)
            unit = block_size**2
            block_counts = frame_counts // unit
            merged = patch_positions[:, 1:] // block_size
            block_coords = merged[::unit]
            frame_ids = torch.repeat_interleave(
                torch.arange(frame_counts.numel()), block_counts
            )
            # Per-frame starts advance by the full merged grid extent, matching
            # dense Qwen3-VL get_vision_position_ids.  Zero-block frames emit no
            # tokens and therefore consume no span.
            extents = (grid_hw.max(dim=1).values // block_size).tolist()
            frame_starts = np.empty(len(extents), dtype=np.int64)
            span = cursor
            for index, count in enumerate(block_counts.tolist()):
                frame_starts[index] = span
                if count:
                    span += int(extents[index])
            cursor = span
            temporal = frame_starts[frame_ids.cpu().numpy()]
            coords = block_coords.cpu().numpy()
            visual = np.stack(
                [temporal, coords[:, 0] + temporal, coords[:, 1] + temporal],
                axis=0,
            )
            positions.append(visual)
            token_offset = offset + feature.mm_position.length

        if token_offset < len(input_tokens):
            text_len = len(input_tokens) - token_offset
            text = np.arange(cursor, cursor + text_len, dtype=np.int64)
            positions.append(np.broadcast_to(text, (3, text_len)))
            cursor += text_len
        result = np.concatenate(positions, axis=1)
        delta = cursor - len(input_tokens)
        return torch.from_numpy(result), delta

    def _process_video_input(self, video_input) -> tuple[torch.Tensor, ...]:
        if "video_patch_positions" not in video_input:
            return super()._process_video_input(video_input)
        patches = video_input["pixel_values_videos"]
        positions = video_input["video_patch_positions"]
        frame_counts = video_input["video_frame_patch_counts"]
        grids = video_input["video_source_grid_hw"]
        patch_sizes = video_input.get("video_num_patches")
        frame_sizes = video_input.get("video_num_frames")
        if isinstance(patches, (list, tuple)):
            patch_sizes = [patch.shape[0] for patch in patches]
            frame_sizes = [count.numel() for count in frame_counts]
            patches = torch.cat(patches)
            positions = torch.cat(positions)
            frame_counts = torch.cat(frame_counts)
            grids = torch.cat(grids)
        if frame_sizes is not None and len(frame_sizes) > 1:
            assert patch_sizes is not None
            position_parts = []
            frame_offset = 0
            for pos, size in zip(
                positions.split([int(value) for value in patch_sizes]),
                frame_sizes,
                strict=True,
            ):
                pos = pos.clone()
                pos[:, 0] += frame_offset
                position_parts.append(pos)
                frame_offset += int(size)
            positions = torch.cat(position_parts)
        processor = self.video_processor
        patches = processor.rescale_and_normalize(
            patches,
            do_rescale=processor.do_rescale,
            rescale_factor=processor.rescale_factor,
            do_normalize=processor.do_normalize,
            image_mean=processor.image_mean,
            image_std=processor.image_std,
        )
        patches = patches.transpose(1, 2).contiguous()
        output = self.visual.forward_sparse(patches, positions, frame_counts, grids)
        if patch_sizes is None:
            return (output,)
        token_sizes = [
            int(value) // self.config.codec_block_size**2
            for value in patch_sizes
        ]
        return tuple(output.split(token_sizes))

    def _process_audio_input(
        self,
        audio_input,
        **kwargs,
    ) -> tuple[torch.Tensor, ...]:
        if not self.config.enable_audio:
            raise ValueError("Audio inputs require enable_audio=True")
        features = audio_input["input_features"]
        if isinstance(features, (list, tuple)):
            features = torch.cat(features)
        features = features.to(self.audio_tower.conv1.weight.dtype)
        hidden = self.audio_tower(features).last_hidden_state
        projected = self.multi_modal_projector(hidden)
        mask = audio_input.get("audio_attention_mask")
        if mask is not None:
            if isinstance(mask, (list, tuple)):
                mask = torch.cat(mask)
            lengths = (mask.sum(-1) // 2).tolist()
            projected = torch.cat(
                [row[: int(length)] for row, length in zip(projected, lengths)]
            )
        else:
            projected = projected.reshape(-1, projected.shape[-1])
        counts = audio_input.get("audio_chunks_per_item")
        if counts is not None:
            counts = torch.as_tensor(counts).reshape(-1).tolist()
            embeddings = tuple(projected.split([int(count) for count in counts]))
        else:
            embeddings = (projected,)
        return embeddings

    def embed_causal_audio(self, state: CausalAudioState | None, **kwargs):
        mel_per_token = 4
        counts = [
            int(c) for c in kwargs["audio_chunks_per_item"].reshape(-1).tolist()
        ]
        raw_features = kwargs["input_features"]
        if isinstance(raw_features, torch.Tensor) and raw_features.ndim == 2:
            raw_features = [raw_features]
        pieces = [
            (feat.squeeze(0) if feat.ndim == 3 else feat)[..., : count * mel_per_token]
            for feat, count in zip(raw_features, counts, strict=True)
            if count > 0
        ]
        if not pieces:
            return self.multi_modal_projector.weight.new_empty(
                (0, self.config.hidden_size)
            ), state
        mel = (
            torch.cat(pieces, dim=-1)
            .unsqueeze(0)
            .to(self.audio_tower.conv1.weight.dtype)
        )
        hidden, state = encode_causal_audio(
            self.audio_tower, mel, state, self.config.audio_causal_window, mel_per_token
        )
        return self.multi_modal_projector(hidden.squeeze(0)), state


@MULTIMODAL_REGISTRY.register_processor(
    TileStreamMultiModalProcessor,
    info=TileStreamProcessingInfo,
    dummy_inputs=AeroRealtimeDummyInputsBuilder,
)
class TileStreamQwen3_5ForConditionalGeneration(
    TileStreamForConditionalGeneration, IsHybrid
):
    packed_modules_mapping = (
        TileStreamForConditionalGeneration.packed_modules_mapping
        | Qwen3_5ForCausalLM.packed_modules_mapping
    )
    hf_to_vllm_mapper = (
        TileStreamForConditionalGeneration.hf_to_vllm_mapper
        | WeightsMapper(orig_to_new_prefix={"mtp.": None})
    )

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        return Qwen3_5ForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        return Qwen3_5ForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls):
        return Qwen3_5ForCausalLM.get_mamba_state_copy_func()

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model.compute_logits_local(hidden_states)


__all__ = [
    "TileStreamForConditionalGeneration",
    "TileStreamQwen3_5ForConditionalGeneration",
]
