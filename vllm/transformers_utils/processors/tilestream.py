# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import torch
from torch import nn
from transformers import AutoProcessor

from vllm.transformers_utils.configs.tilestream import TileStreamConfig
from vllm.transformers_utils.processors.aero_realtime import AeroRealtimeProcessor


class TileStreamProcessor(AeroRealtimeProcessor):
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
            valid = len(waveform) if self.causal_audio else min(len(waveform), sr)
            waveform = torch.as_tensor(waveform).float().numpy()
            if self.causal_audio:
                step = 4 * self.feature_extractor.hop_length
                if not valid or valid % step:
                    raise ValueError(
                        f"TileStream causal audio requires multiples of {step} samples"
                    )
            elif valid < sr:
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
            if self.causal_audio:
                mel_length = valid // self.feature_extractor.hop_length
            else:
                mel_length = max(2, math.ceil(valid / sr * 100))
                mel_length -= mel_length % 2
            mask = torch.arange(feature.shape[-1] // 2) < mel_length // 2
            features.append(feature[0])
            masks.append(mask.long())
            counts.append(mel_length // 4)
        if self.causal_audio:
            longest = max(feature.shape[-1] for feature in features)
            features = [
                nn.functional.pad(feature, (0, longest - feature.shape[-1]))
                for feature in features
            ]
            masks = [
                nn.functional.pad(mask, (0, longest // 2 - len(mask)))
                for mask in masks
            ]
        return (
            {
                "input_features": torch.stack(features),
                "audio_attention_mask": torch.stack(masks),
            },
            torch.tensor(counts),
            [count * 4 for count in counts],
        )


AutoProcessor.register(TileStreamConfig, TileStreamProcessor, exist_ok=True)

__all__ = ["TileStreamProcessor"]
