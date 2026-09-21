# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import torch

from vllm.transformers_utils.processors.aero_realtime import AeroRealtimeProcessor


class _FeatureExtractor:
    sampling_rate = 16000
    win_length = 400
    hop_length = 160

    def __call__(self, audio, **kwargs):
        lengths = [
            (len(item) - self.win_length) // self.hop_length + 1
            for item in audio
        ]
        size = max(lengths)
        features = torch.zeros(len(audio), 128, size)
        mask = torch.zeros(len(audio), size, dtype=torch.long)
        for index, length in enumerate(lengths):
            mask[index, :length] = 1
        return {"input_features": features, "attention_mask": mask}


class _Tokenizer:
    init_kwargs = {}
    ids = {
        "<|audio_pad|>": 151671,
        "<|audio_start|>": 151669,
        "<|audio_end|>": 151670,
        "<|rt_pad|>": 151673,
    }

    def convert_tokens_to_ids(self, token):
        return self.ids.get(token, 0)

    def __call__(self, text, **kwargs):
        return {
            "input_ids": [
                [self.ids[token] for token in self.ids if token in item]
                for item in text
            ]
        }


def _processor():
    processor = object.__new__(AeroRealtimeProcessor)
    processor.feature_extractor = _FeatureExtractor()
    processor.tokenizer = _Tokenizer()
    processor.audio_length_per_tok = 8
    processor.chunk_audio = True
    processor.audio_token = "<|audio_pad|>"
    processor.audio_start_token = "<|audio_start|>"
    processor.audio_end_token = "<|audio_end|>"
    processor.rt_pad_token = "<|rt_pad|>"
    processor.audio_token_id = 151671
    return processor


def _waveform(mel_frames):
    samples = 400 + (mel_frames - 1) * 160
    return np.zeros(samples, dtype=np.float32)


def test_chunked_audio_matches_feedback_tokens():
    output = AeroRealtimeProcessor.__call__(
        _processor(),
        text=["<|audio_pad|><|audio_pad|>"],
        audio=[_waveform(13), _waveform(5)],
        aero_text_stream_id=42,
    )

    assert output["input_features"].shape == (3, 128, 8)
    assert output["audio_chunks_per_item"].tolist() == [2, 1]
    assert output["text_stream_ids"] == [[42, 42, 42]]
