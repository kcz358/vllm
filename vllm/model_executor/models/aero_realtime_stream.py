# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import nn
from transformers import BatchFeature
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.qwen2_audio.modeling_qwen2_audio import Qwen2AudioEncoder
from transformers.models.voxtral_realtime.feature_extraction_voxtral_realtime import (
    VoxtralRealtimeFeatureExtractor,
)

from vllm.config import VllmConfig
from vllm.model_executor.models.aero_realtime import (
    AeroRealtimeDummyInputsBuilder,
)
from vllm.model_executor.models.aero_realtime_codec import (
    AeroRealtimeCodecForConditionalGeneration,
    AeroRealtimeCodecMultiModalProcessor,
    AeroRealtimeCodecProcessingInfo,
    AeroRealtimeSparseVisionTransformer,
    _codec_video_field_config,
)
from vllm.model_executor.models.qwen3_vl import Qwen3LLMForCausalLM
from vllm.model_executor.models.utils import maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.parse import DictEmbeddingItems
from vllm.transformers_utils.configs.aero_realtime import AeroRealtimeStreamConfig
from vllm.transformers_utils.processors.aero_realtime import AeroRealtimeProcessor


class AeroRealtimeStreamProcessor(AeroRealtimeProcessor):
    def _get_num_audio_tokens(self, mel_frames: int) -> int:
        return max(1, math.ceil(mel_frames / 2))

    def _uses_text_stream_ids(self) -> bool:
        return False

    def _process_audio(self, audio, fe_kwargs, sampling_rate):
        audio_list = [audio] if not isinstance(audio, list) else audio
        sr = sampling_rate or self.feature_extractor.sampling_rate
        features = []
        masks = []
        counts = []
        for waveform in audio_list:
            valid = min(len(waveform), sr)
            waveform = torch.as_tensor(waveform).float().numpy()
            if valid < sr:
                waveform = nn.functional.pad(
                    torch.from_numpy(waveform), (0, sr - valid)
                ).numpy()
            out = self.feature_extractor(
                [waveform],
                sampling_rate=sr,
                padding="longest",
                return_attention_mask=True,
                **fe_kwargs,
            )
            feature = torch.as_tensor(out["input_features"])
            mel_length = max(2, math.ceil(valid / sr * 100))
            mel_length -= mel_length % 2
            mask = torch.arange(feature.shape[-1] // 2) < mel_length // 2
            features.append(feature[0])
            masks.append(mask.long())
            counts.append(mel_length // 4)
        return (
            {
                "input_features": torch.stack(features),
                "audio_attention_mask": torch.stack(masks),
            },
            torch.tensor(counts),
            [count * 4 for count in counts],
        )


class AeroRealtimeStreamProcessingInfo(AeroRealtimeCodecProcessingInfo):
    def get_hf_config(self) -> AeroRealtimeStreamConfig:
        return self.ctx.get_hf_config(AeroRealtimeStreamConfig)

    def get_hf_processor(self, **kwargs: object) -> AeroRealtimeStreamProcessor:
        kwargs.pop("aero_text_stream_id", None)
        return self.ctx.get_hf_processor(AeroRealtimeStreamProcessor, **kwargs)

    def get_feature_extractor(
        self, **kwargs: object
    ) -> VoxtralRealtimeFeatureExtractor:
        return self.get_hf_processor(**kwargs).feature_extractor

    def get_data_parser(self):
        parser = super().get_data_parser()
        parse_audio = parser._parse_audio_data

        def parse_audio_data(data):
            if isinstance(data, dict) and "audio_chunks_per_item" in data:
                return DictEmbeddingItems(
                    data,
                    modality="audio",
                    required_fields={
                        "input_features", "audio_attention_mask", "audio_chunks_per_item"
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


class AeroRealtimeStreamMultiModalProcessor(AeroRealtimeCodecMultiModalProcessor):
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
            fields.update(_codec_video_field_config(hf_inputs))
        return fields or super()._get_mm_fields_config(
            hf_inputs, hf_processor_mm_kwargs
        )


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


@MULTIMODAL_REGISTRY.register_processor(
    AeroRealtimeStreamMultiModalProcessor,
    info=AeroRealtimeStreamProcessingInfo,
    dummy_inputs=AeroRealtimeDummyInputsBuilder,
)
class AeroRealtimeStreamForConditionalGeneration(
    AeroRealtimeCodecForConditionalGeneration
):
    supports_incremental_mrope = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        nn.Module.__init__(self)
        config: AeroRealtimeStreamConfig = vllm_config.model_config.hf_config
        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = vllm_config.model_config.multimodal_config
        self.use_data_parallel = self.multimodal_config.mm_encoder_tp_mode == "data"
        self._init_video_pruning(self.multimodal_config)
        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = AeroRealtimeSparseVisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "visual"),
            )
        self.use_deepstack = False
        self.deepstack_num_level = 0
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = 0
        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_tower = ChunkedQwen2AudioEncoder(config.audio_config)
            self.multi_modal_projector = nn.Linear(
                config.audio_hidden_size, config.hidden_size
            )
        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3LLMForCausalLM(
                vllm_config=vllm_config.with_hf_config(config.text_config),
                prefix=maybe_prefix(prefix, "language_model"),
            )
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def _process_audio_input(
        self,
        audio_input,
        **kwargs,
    ) -> tuple[torch.Tensor, ...]:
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


__all__ = ["AeroRealtimeStreamForConditionalGeneration"]
