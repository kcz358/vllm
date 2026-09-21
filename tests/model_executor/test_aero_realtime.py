# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

import vllm.model_executor.models.aero_realtime as aero
from vllm.model_executor.models.aero_realtime import (
    AeroRealtimeForConditionalGeneration as Model,
)


class _Tokenizer:
    ids = {
        "<|vision_start|>": [151652],
        "<|vision_end|>": [151653],
        "<|audio_start|>": [151669],
        "<|audio_end|>": [151670],
        "<|audio_pad|>": [151671],
        "<|video_pad|>": [151656],
    }

    def encode(self, text, add_special_tokens=False):
        return self.ids.get(text, [1])


class _Processor:
    audio_length_per_tok = 4
    feature_extractor = SimpleNamespace(
        sampling_rate=16000,
        win_length=400,
        hop_length=160,
    )


def _model_config():
    return MagicMock(
        hf_config=SimpleNamespace(
            audio_token_index=151671,
            audio_start_token_index=151669,
            audio_end_token_index=151670,
            video_token_index=151656,
            rt_pad_token_index=151673,
            rt_speak_token_index=151674,
            rt_end_token_index=151675,
        )
    )


def test_feedback_id_does_not_rebuild_hf_processor():
    info = aero.AeroRealtimeProcessingInfo(MagicMock())
    info.ctx.get_hf_processor.return_value = MagicMock()

    info.get_hf_processor(aero_text_stream_id=42, fps=1.0)

    info.ctx.get_hf_processor.assert_called_once_with(
        aero.AeroRealtimeProcessor, fps=1.0
    )


def test_realtime_continuation_is_one_audio_token():
    state = aero.AeroRealtimeStreamState(
        chat_started=True,
        audio_segment_open=True,
    )
    delta = Model._build_realtime_delta(
        _Tokenizer(), state, num_audio_tokens=1, video_token_id=151656
    )
    assert delta == [151671]


def test_realtime_buffer_preserves_video_audio_feedback(monkeypatch):
    monkeypatch.setattr(aero, "cached_processor_from_config", lambda _: _Processor())
    monkeypatch.setattr(aero, "cached_tokenizer_from_config", lambda _: _Tokenizer())
    monkeypatch.setattr(Model, "_get_video_token_count", lambda *_: 4)

    async def run():
        async def chunks():
            yield {
                "audio": np.zeros(1280, dtype=np.float32),
                "video": (np.zeros((2, 4, 4, 3), dtype=np.uint8), {}),
                "timestamp": 0.0,
                "mm_processor_kwargs": {"fps": 1.0},
            }
            yield {"audio": np.zeros(1280, dtype=np.float32)}

        feedback: asyncio.Queue[list[int]] = asyncio.Queue()
        prompts = Model.buffer_realtime_omni(chunks(), feedback, _model_config())
        first = await prompts.__anext__()
        feedback.put_nowait([42])
        second = await prompts.__anext__()
        await prompts.aclose()
        return first, second

    first, second = asyncio.run(run())
    assert set(first["multi_modal_data"]) == {"video", "audio"}
    assert first["mm_processor_kwargs"]["aero_text_stream_id"] == 151673
    assert second["prompt_token_ids"] == [151671]
    assert second["mm_processor_kwargs"]["aero_text_stream_id"] == 42
