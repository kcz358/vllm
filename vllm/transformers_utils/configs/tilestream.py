# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from transformers import AutoConfig

from vllm.transformers_utils.configs.aero_realtime import AeroRealtimeConfig


class TileStreamConfig(AeroRealtimeConfig):
    model_type = "tilestream"

    def __init__(
        self,
        *args,
        enable_audio: bool = True,
        rt_13hz_token_index: int | None = None,
        rt_25hz_token_index: int | None = None,
        rt_50hz_token_index: int | None = None,
        rt_fill_token_index: int | None = None,
        codec_patch_size: int = 16,
        codec_block_size: int = 2,
        codec_temporal_patch_size: int = 2,
        require_explicit_position_ids: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if self.backbone_family == "qwen3_5":
            self.architectures = [
                "TileStreamQwen3_5ForConditionalGeneration"
                if arch == "TileStreamForConditionalGeneration"
                else arch
                for arch in (self.architectures or [])
            ]
        self.enable_audio = bool(enable_audio)
        self.rt_13hz_token_index = rt_13hz_token_index
        self.rt_25hz_token_index = rt_25hz_token_index
        self.rt_50hz_token_index = rt_50hz_token_index
        self.rt_fill_token_index = rt_fill_token_index
        self.codec_patch_size = int(codec_patch_size)
        self.codec_block_size = int(codec_block_size)
        self.codec_temporal_patch_size = int(codec_temporal_patch_size)
        self.require_explicit_position_ids = bool(require_explicit_position_ids)


AutoConfig.register(TileStreamConfig.model_type, TileStreamConfig, exist_ok=True)

__all__ = ["TileStreamConfig"]
