# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.transformers_utils.configs.aero_realtime import (
    AeroRealtimeConfig,
)
from vllm.transformers_utils.configs.tilestream import TileStreamConfig


def test_aero_config_builds_subconfigs():
    config = AeroRealtimeConfig(
        text_config={"model_type": "qwen3_vl_text", "hidden_size": 64},
        vision_config={"model_type": "qwen3_vl_vision"},
        audio_config={"model_type": "aero_realtime_audio_encoder", "hidden_size": 32},
    )
    assert config.text_config.hidden_size == 64
    assert config.audio_config.hidden_size == 32
    assert config.audio_token_id == config.audio_token_index


def test_aero_config_rejects_other_backbones():
    with pytest.raises(ValueError, match="Unsupported backbone_family"):
        AeroRealtimeConfig(backbone_family="llama")


@pytest.mark.parametrize("extended_rates", [False, True])
def test_tilestream_config_preserves_optional_text_rates(extended_rates):
    rates = {"rt_13hz_token_index": 101, "rt_25hz_token_index": 102}
    if extended_rates:
        rates.update(rt_50hz_token_index=103)
    config = TileStreamConfig(**rates)
    restored = TileStreamConfig.from_dict(config.to_dict())
    for hz in (13, 25, 50):
        name = f"rt_{hz}hz_token_index"
        assert getattr(restored, name) == rates.get(name)


@pytest.mark.parametrize("enable_audio", [False, True])
def test_tilestream_qwen35_resolves_hybrid_architecture(enable_audio):
    config = TileStreamConfig(
        backbone_family="qwen3_5",
        architectures=["TileStreamForConditionalGeneration"],
        enable_audio=enable_audio,
    )
    restored = TileStreamConfig.from_dict(config.to_dict())
    assert restored.model_type == "tilestream"
    assert restored.architectures == ["TileStreamQwen3_5ForConditionalGeneration"]
    assert restored.text_config.model_type == "qwen3_5_text"
    assert restored.enable_audio == enable_audio
