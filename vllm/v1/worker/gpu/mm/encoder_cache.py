# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace

import torch

from vllm.model_executor.models.causal_audio import CausalAudioState
from vllm.multimodal.inputs import MultiModalFeatureSpec


class EncoderCache:
    def __init__(self):
        # req_id -> MM features
        self.mm_features: dict[str, list[MultiModalFeatureSpec]] = {}
        self.num_processed_features: dict[str, int] = {}
        # MM hash -> encoder outputs
        self.encoder_outputs: dict[str, torch.Tensor] = {}
        self.causal_audio_states: dict[str, CausalAudioState] = {}

    def __len__(self) -> int:
        return len(self.encoder_outputs)

    def add_request(
        self, req_id: str, mm_features: list[MultiModalFeatureSpec]
    ) -> None:
        self.mm_features[req_id] = list(mm_features)
        self.num_processed_features[req_id] = 0

    def append_request(
        self,
        req_id: str,
        mm_features: list[MultiModalFeatureSpec],
        num_computed_tokens: int,
    ) -> None:
        features = self.mm_features[req_id]
        index = self.num_processed_features[req_id]
        while index < len(features):
            feature = features[index]
            if (
                feature.mm_position.offset + feature.mm_position.length
                > num_computed_tokens
            ):
                break
            features[index] = replace(feature, data=None)
            index += 1
        self.num_processed_features[req_id] = index
        features.extend(mm_features)

    def remove_request(self, req_id: str) -> None:
        self.mm_features.pop(req_id, None)
        self.num_processed_features.pop(req_id, None)

    def remove_causal_audio(self, req_id: str) -> None:
        if self.causal_audio_states.pop(req_id, None) is not None:
            for feature in self.mm_features.get(req_id, ()):
                if feature.modality == "audio":
                    self.encoder_outputs.pop(feature.identifier, None)

    def reset_mm_cache(self) -> None:
        """
        Clear the multi-modal cache that was used during profiling,
        but no longer needed during inference.
        """
        # NOTE: v2 encoder cache profiling skips the multi-modal cache
        pass

    def reset_encoder_cache(self) -> None:
        """Clear the GPU-side encoder cache storing vision embeddings.

        This should be called when model weights are updated to ensure
        stale embeddings computed with old weights are not reused.
        """
        self.encoder_outputs.clear()
        self.causal_audio_states.clear()

    def free_encoder_cache(self, mm_hash: str) -> None:
        self.encoder_outputs.pop(mm_hash, None)
