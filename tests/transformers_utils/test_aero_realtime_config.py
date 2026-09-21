# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.transformers_utils.configs.aero_realtime import AeroRealtimeConfig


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
    with pytest.raises(ValueError, match="only supports"):
        AeroRealtimeConfig(backbone_family="llama")
