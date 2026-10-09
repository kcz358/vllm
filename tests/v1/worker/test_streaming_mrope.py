# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.models.aero_realtime_stream import (
    AeroRealtimeStreamForConditionalGeneration,
)
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.rope import RopeState
from vllm.v1.worker.gpu.states import RequestState


@dataclass
class Feature:
    modality: str
    mm_position: object
    data: dict


@dataclass
class Span:
    offset: int
    length: int


def video(offset):
    return Feature(
        "video",
        Span(offset, 2),
        {
            key: SimpleNamespace(data=torch.tensor(value))
            for key, value in {
                "video_patch_positions": [
                    [0, 0, 0],
                    [0, 0, 1],
                    [0, 1, 0],
                    [0, 1, 1],
                    [2, 0, 0],
                    [2, 0, 1],
                    [2, 1, 0],
                    [2, 1, 1],
                ],
                "video_frame_patch_counts": [4, 0, 4],
                "video_source_grid_hw": [[32, 32], [64, 64], [16, 16]],
            }.items()
        },
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA buffers required")
def test_streaming_tail_matches_full_positions_and_reused_slot():
    model = AeroRealtimeStreamForConditionalGeneration.__new__(
        AeroRealtimeStreamForConditionalGeneration
    )
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(codec_block_size=2)
    device = torch.device("cuda")
    state = RequestState(2, 128, 128, 0, 100, device)
    rope = RopeState(3, True, 2, 128, 128, device)
    history = []
    features = []
    chunks = [(4, [video(2)]), (25, []), (10, [video(3)]), (14, [])]
    slot = None
    for count, local_features in chunks:
        start = len(history)
        tokens = list(range(count))
        new_features = [
            replace(
                f,
                mm_position=replace(f.mm_position, offset=start + f.mm_position.offset),
            )
            for f in local_features
        ]
        state.add_request(
            "stream", start + count, tokens, start, 25, prefill_start=start
        )
        index = state.req_id_to_index["stream"]
        if slot is None:
            slot = index
            rope.init_prefill_positions(index, model, tokens, new_features)
        else:
            assert index == slot
            rope.append_prefill_positions(index, model, tokens, new_features, start)
            assert len(state.all_token_ids._staged_write_contents) == count
            assert len(rope.prefill_positions._staged_write_contents) == count * 3
        history.extend(tokens)
        features.extend(new_features)
        state.apply_staged_writes()
        rope.apply_staged_writes()
        torch.cuda.synchronize()
        expected, delta = model.get_mrope_input_positions(history, features)
        assert torch.equal(
            rope.read_prefill_positions(index, len(history)).cpu(), expected
        )
        assert rope.prefill_delta.np[index] == delta
        assert state.all_token_ids.gpu[index, : len(history)].cpu().tolist() == history

    state.remove_request("stream")
    state.add_request("other", 3, [8, 9, 10], 0, 1)
    assert state.req_id_to_index["other"] == slot
    rope.init_prefill_positions(slot, model, [8, 9, 10], [])
    state.apply_staged_writes()
    rope.apply_staged_writes()
    torch.cuda.synchronize()
    assert rope.prefill_lengths[slot] == 3
    assert rope.prefill_delta.np[slot] == 0
    assert rope.read_prefill_positions(slot, 3).cpu().tolist() == [[0, 1, 2]] * 3


def test_streaming_encoder_metadata_keeps_indices_and_releases_payload():
    cache = EncoderCache()
    first, second = video(2), video(10)
    original = [first]
    cache.add_request("stream", original)
    cache.append_request("stream", [second], 4)
    assert len(original) == 1
    assert first.data is not None
    assert cache.mm_features["stream"][0].data is None
    assert cache.mm_features["stream"][1] is second
    cache.remove_request("stream")
    cache.add_request("stream", [first])
    assert cache.num_processed_features["stream"] == 0
