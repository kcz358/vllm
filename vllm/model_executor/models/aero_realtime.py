# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from collections.abc import AsyncGenerator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import numpy as np
import torch
from torch import nn
from transformers import BatchFeature

from vllm.config import ModelConfig, VllmConfig
from vllm.config.multimodal import BaseDummyOptions
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
)
from vllm.inputs import MultiModalDataDict, PromptType, TokensPrompt
from vllm.model_executor.layers.activation import get_act_fn
from vllm.model_executor.layers.attention.mm_encoder_attention import (
    MMEncoderAttention,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.models.causal_audio import (
    CausalAudioAttention,
    CausalAudioState,
    causal_audio_conv,
    encode_causal_audio,
)
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMRoPE,
    SupportsMultiModal,
    SupportsPP,
    SupportsRealtime,
    _require_is_multimodal,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.qwen2_audio import Qwen2AudioFeatureInputs
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3LLMForCausalLM,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    StageMissingLayer,
    WeightsMapper,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import MultiModalDataItems
from vllm.multimodal.processing import (
    PromptReplacement,
    PromptUpdate,
)
from vllm.sequence import IntermediateTensors
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.transformers_utils.configs.aero_realtime import AeroRealtimeConfig
from vllm.transformers_utils.processor import cached_processor_from_config
from vllm.transformers_utils.processors.aero_realtime import AeroRealtimeProcessor
from vllm.utils.tensor_schema import TensorShape


def _aero_field_config(hf_inputs):
    chunks = hf_inputs["audio_chunks_per_item"]
    hf_inputs["text_stream_ids"] = torch.as_tensor(
        hf_inputs["text_stream_ids"]
    ).reshape(-1)
    fields = {
        "input_features": MultiModalFieldConfig.flat_from_sizes("audio", chunks),
        "audio_chunks_per_item": MultiModalFieldConfig.batched(
            "audio", keep_on_cpu=True
        ),
        "text_stream_ids": MultiModalFieldConfig.flat_from_sizes("audio", chunks),
    }
    if "feature_attention_mask" in hf_inputs:
        mask_key = "feature_attention_mask"
    elif "audio_attention_mask" in hf_inputs:
        mask_key = "audio_attention_mask"
    else:
        mask_key = None
    if mask_key is not None:
        fields[mask_key] = MultiModalFieldConfig.flat_from_sizes("audio", chunks)
    return fields


def _combine_audio_and_text_embeddings(
    audio_embeddings, text_stream_ids, embed_tokens
):
    lengths = [embedding.shape[0] for embedding in audio_embeddings]
    text_stream_ids = text_stream_ids.reshape(-1)
    if sum(lengths) != text_stream_ids.numel():
        raise ValueError(
            f"feedback count {text_stream_ids.numel()} must match audio "
            f"embedding count {sum(lengths)}"
        )
    text = embed_tokens(text_stream_ids.long()).split(lengths)
    return tuple(
        audio + feedback.to(audio.dtype)
        for audio, feedback in zip(audio_embeddings, text)
    )


class AeroRealtimeAudioFeatureInputs(Qwen2AudioFeatureInputs):
    type: Literal["audio_features"] = "audio_features"

    input_features: Annotated[
        torch.Tensor | list[torch.Tensor],
        TensorShape("na", "nmb", "t_mel"),
    ]
    audio_attention_mask: Annotated[
        torch.Tensor,
        TensorShape("na", "t_enc"),
    ]
    # TensorSchema keeps inherited annotations, so the parent's
    # `feature_attention_mask` cannot be renamed away; keep it as an
    # optional legacy alias while `audio_attention_mask` is canonical.
    feature_attention_mask: (
        Annotated[torch.Tensor, TensorShape("na", "t_enc")] | None
    ) = None
    audio_chunks_per_item: Annotated[
        torch.Tensor | None, TensorShape("n")
    ] = None


class AeroRealtimeProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> AeroRealtimeConfig:
        return self.ctx.get_hf_config(AeroRealtimeConfig)

    def get_hf_processor(self, **kwargs: object) -> AeroRealtimeProcessor:
        kwargs.pop("aero_text_stream_id", None)
        return self.ctx.get_hf_processor(AeroRealtimeProcessor, **kwargs)

    def get_feature_extractor(self, **kwargs: object):
        return self.get_hf_processor(**kwargs).feature_extractor

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": None, "image": None, "video": None}

    def get_mm_max_tokens_per_item(
        self, seq_len: int, mm_counts: Mapping[str, int]
    ) -> Mapping[str, int]:
        limits = (
            dict(super().get_mm_max_tokens_per_item(seq_len, mm_counts))
            if any(mm_counts.get(modality) for modality in ("image", "video"))
            else {}
        )
        if mm_counts.get("audio"):
            limits["audio"] = self._audio_profile_tokens()
        return limits

    def _audio_profile_tokens(self) -> int:
        processor = self.get_hf_processor()
        extractor = processor.feature_extractor
        hop = extractor.hop_length
        frames = (extractor.sampling_rate + hop - 1) // hop
        return processor._get_num_audio_tokens(frames)


class AeroRealtimeDummyInputsBuilder(Qwen3VLDummyInputsBuilder):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_images = mm_counts.get("image", 0)
        num_videos = mm_counts.get("video", 0)
        num_audios = mm_counts.get("audio", 0)

        image_token = "<|vision_start|><|image_pad|><|vision_end|>"
        video_token = "<|vision_start|><|video_pad|><|vision_end|>"

        return (
            image_token * num_images
            + video_token * num_videos
            + "<|audio_pad|>" * num_audios
        )

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions],
    ) -> MultiModalDataDict:
        num_audios = mm_counts.get("audio", 0)
        data: MultiModalDataDict = {}
        if num_audios > 0:
            feature_extractor = self.info.get_feature_extractor()
            data["audio"] = self._get_dummy_audios(
                length=feature_extractor.sampling_rate,
                num_audios=num_audios,
                overrides=mm_options.get("audio"),
            )

        vision_counts = {
            "image": mm_counts.get("image", 0),
            "video": mm_counts.get("video", 0),
        }
        if any(vision_counts.values()):
            vision_data = super().get_dummy_mm_data(
                seq_len, vision_counts, mm_options
            )
            data.update(vision_data)
        return data


class AeroRealtimeMultiModalProcessor(Qwen3VLMultiModalProcessor):
    def _get_hf_mm_data(
        self,
        mm_items: MultiModalDataItems,
    ) -> tuple[Mapping[str, object], Mapping[str, object]]:
        mm_data, passthrough_data = super()._get_hf_mm_data(mm_items)
        mm_data = dict(mm_data)
        audios = mm_data.pop("audios", [])
        if audios:
            mm_data["audio"] = audios
        return mm_data, passthrough_data

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        inherited = super()._get_mm_fields_config(
            hf_inputs, hf_processor_mm_kwargs
        )
        if "audio_chunks_per_item" not in hf_inputs:
            return inherited
        return {**inherited, **_aero_field_config(hf_inputs)}

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        parent_updates = list(
            super()._get_prompt_updates(
                mm_items, hf_processor_mm_kwargs, out_mm_kwargs
            )
        )

        chunks_per_item = out_mm_kwargs.get_data().get(
            "audio_chunks_per_item"
        )
        if chunks_per_item is None:
            return parent_updates

        hf_config = self.info.get_hf_config()
        audio_token_id = hf_config.audio_token_index
        chunk_counts = [int(count) for count in chunks_per_item]

        def get_replacement_audio(item_idx: int) -> list[int]:
            return [audio_token_id] * chunk_counts[item_idx]

        audio_update = PromptReplacement(
            modality="audio",
            target=[audio_token_id],
            replacement=get_replacement_audio,
        )
        return [*parent_updates, audio_update]


class AeroRealtimeMultiModalProjector(nn.Module):
    def __init__(self, config: AeroRealtimeConfig) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(
            config.audio_hidden_size * config.downsample_factor,
            config.text_config.hidden_size,
            bias=False,
        )
        self.act = get_act_fn(config.projector_hidden_act)
        self.linear_2 = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.hidden_size,
            bias=False,
        )

    def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(audio_features)))


# =============================================================================
# Aero Realtime audio encoder (chunked, no KV cache).
#
# Processor splits audio into independent ``audio_length_per_tok``-mel chunks
# (default 8 mel frames per chunk, yielding 4 post-conv2 frames). Each chunk
# is encoded independently — there is no cross-chunk attention. The encoder
# therefore runs without KV cache and without padding cache.
# =============================================================================


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class AeroRealtimeAudioRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(
            variance + self.variance_epsilon
        )
        return self.weight * hidden_states.to(input_dtype)


def _build_audio_norm(config) -> nn.Module:
    norm_type = getattr(config, "norm_type", "rms_norm")
    if norm_type == "rms_norm":
        return AeroRealtimeAudioRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
    if norm_type == "layer_norm":
        return nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
    raise ValueError(f"Unknown norm_type: {norm_type!r}")


class AeroRealtimeAudioConv1d(nn.Conv1d):
    """Causal/symmetric padded conv1d. Chunks are independent so we never
    consult the streaming padding cache."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        dilation: int = 1,
        bias: bool = True,
        padding_mode: str = "causal",
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            bias=bias,
        )
        if padding_mode not in ("causal", "symmetric"):
            raise ValueError(
                f"padding_mode must be 'causal' or 'symmetric', "
                f"got {padding_mode}"
            )
        self.padding_mode_ = padding_mode

    @property
    def left_pad(self) -> int:
        effective_kernel_size = (
            self.kernel_size[0] - 1
        ) * self.dilation[0] + 1
        return effective_kernel_size - self.stride[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if self.padding_mode_ == "symmetric":
            pad = self.left_pad // 2
            x = nn.functional.pad(x, (pad, self.left_pad - pad))
        else:
            x = nn.functional.pad(x, (self.left_pad, 0))
        return super().forward(x)


class AeroRealtimeAudioRotaryEmbedding(nn.Module):
    """Standard RoPE for the audio encoder. Chunks are short (chunk_enc=4),
    positions are ``arange(chunk_enc)`` per chunk."""

    def __init__(self, config) -> None:
        super().__init__()
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        base = config.rope_parameters["rope_theta"]
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, head_dim, 2, dtype=torch.int64).float()
                / head_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = (
            self.inv_freq[None, :, None]
            .float()
            .expand(position_ids.shape[0], -1, 1)
            .to(x.device)
        )
        positions = position_ids[:, None, :].float()
        freqs = (inv_freq @ positions).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class AeroRealtimeAudioAttention(nn.Module):
    """Self-attention without KV cache. Each chunk in the batch is treated
    as an independent sequence (no cross-chunk attention)."""

    def __init__(self, config, prefix: str = "") -> None:
        super().__init__()
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or (
            self.embed_dim // self.num_heads
        )
        self.scaling = self.head_dim**-0.5

        tp_size = get_tensor_model_parallel_world_size()
        if self.num_heads % tp_size != 0 or self.num_kv_heads % tp_size != 0:
            raise ValueError(
                "Aero audio attention requires num_heads/num_kv_heads "
                "divisible by TP size"
            )
        self.num_local_heads = self.num_heads // tp_size
        self.num_local_kv_heads = self.num_kv_heads // tp_size

        self.qkv_proj = QKVParallelLinear(
            hidden_size=self.embed_dim,
            head_size=self.head_dim,
            total_num_heads=self.num_heads,
            total_num_kv_heads=self.num_kv_heads,
            bias=True,
            prefix=maybe_prefix(prefix, "qkv_proj"),
        )
        # lmms uses bias=True only for q/v; k has optional bias. vllm
        # QKVParallelLinear ties all three. The ckpt stores k_proj.bias if
        # present; if not, weight loader will skip it (we tolerate by
        # allowing bias=True and zero-init if missing in load_weights mapper).

        self.o_proj = RowParallelLinear(
            input_size=self.num_heads * self.head_dim,
            output_size=self.embed_dim,
            bias=True,
            prefix=maybe_prefix(prefix, "o_proj"),
        )

        self.attn = MMEncoderAttention(
            num_heads=self.num_local_heads,
            head_size=self.head_dim,
            scale=self.scaling,
            num_kv_heads=self.num_local_kv_heads,
            prefix=maybe_prefix(prefix, "attn"),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor | None,
        max_seqlen: torch.Tensor | None,
        causal_attention: CausalAudioAttention | None = None,
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[0]
        qkv, _ = self.qkv_proj(hidden_states)
        q_size = self.num_local_heads * self.head_dim
        kv_size = self.num_local_kv_heads * self.head_dim
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)

        # [B=1, T_flat, n_heads, head_dim] for RoPE in lmms convention
        # (batch, n_heads, seq, head_dim) — here we flatten chunks along seq.
        q = (
            q.view(seq_len, self.num_local_heads, self.head_dim)
            .unsqueeze(0)
            .transpose(1, 2)
        )
        k = (
            k.view(seq_len, self.num_local_kv_heads, self.head_dim)
            .unsqueeze(0)
            .transpose(1, 2)
        )
        cos, sin = position_embeddings
        q, k = _apply_rotary_pos_emb(q, k, cos, sin)
        v = v.view(1, seq_len, self.num_local_kv_heads, self.head_dim)
        if causal_attention is not None:
            output = causal_attention(q, k, v.transpose(1, 2))
            output, _ = self.o_proj(output.transpose(1, 2).reshape(seq_len, -1))
            return output

        q = q.transpose(1, 2).reshape(
            1, seq_len, self.num_local_heads, self.head_dim
        )
        k = k.transpose(1, 2).reshape(
            1, seq_len, self.num_local_kv_heads, self.head_dim
        )
        attn_output = self.attn(
            query=q,
            key=k,
            value=v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        attn_output = attn_output.view(seq_len, -1)
        output, _ = self.o_proj(attn_output)
        return output


class AeroRealtimeAudioMLP(nn.Module):
    """SwiGLU MLP."""

    def __init__(self, config, prefix: str = "") -> None:
        super().__init__()
        self.gate_up_proj = ColumnParallelLinear(
            input_size=config.hidden_size,
            output_size=2 * config.intermediate_size,
            bias=False,
            prefix=maybe_prefix(prefix, "gate_up_proj"),
        )
        self.down_proj = RowParallelLinear(
            input_size=config.intermediate_size,
            output_size=config.hidden_size,
            bias=True,
            prefix=maybe_prefix(prefix, "down_proj"),
        )
        self.act_fn = get_act_fn(config.hidden_act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        gate, up = gate_up.chunk(2, dim=-1)
        x = self.act_fn(gate) * up
        out, _ = self.down_proj(x)
        return out


class AeroRealtimeAudioGeluMLP(nn.Module):
    """fc1 -> act -> fc2 MLP."""

    def __init__(self, config, prefix: str = "") -> None:
        super().__init__()
        self.fc1 = ColumnParallelLinear(
            input_size=config.hidden_size,
            output_size=config.intermediate_size,
            bias=True,
            prefix=maybe_prefix(prefix, "fc1"),
        )
        self.fc2 = RowParallelLinear(
            input_size=config.intermediate_size,
            output_size=config.hidden_size,
            bias=True,
            prefix=maybe_prefix(prefix, "fc2"),
        )
        self.act_fn = get_act_fn(config.activation_function)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.fc1(x)
        x = self.act_fn(x)
        x, _ = self.fc2(x)
        return x


def _build_audio_mlp(config, prefix: str) -> nn.Module:
    mlp_type = getattr(config, "mlp_type", "swiglu")
    if mlp_type == "swiglu":
        return AeroRealtimeAudioMLP(config, prefix=prefix)
    if mlp_type == "gelu":
        return AeroRealtimeAudioGeluMLP(config, prefix=prefix)
    raise ValueError(f"Unknown mlp_type: {mlp_type!r}")


class AeroRealtimeAudioEncoderLayer(nn.Module):
    def __init__(self, config, prefix: str = "") -> None:
        super().__init__()
        self.self_attn = AeroRealtimeAudioAttention(
            config, prefix=maybe_prefix(prefix, "self_attn")
        )
        self.self_attn_layer_norm = _build_audio_norm(config)
        self.final_layer_norm = _build_audio_norm(config)
        self.mlp = _build_audio_mlp(
            config, prefix=maybe_prefix(prefix, "mlp")
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor | None,
        max_seqlen: torch.Tensor | None,
        causal_attention: CausalAudioAttention | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states,
            position_embeddings,
            cu_seqlens,
            max_seqlen,
            causal_attention,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class AeroRealtimeAudioEncoder(nn.Module):
    """Chunked (no KV cache) variant of the Aero realtime audio tower.

    Forward expects ``input_features`` shaped ``[B*N, num_mel_bins, chunk_mel]``
    (one row per LM audio token) and returns ``[B*N, chunk_enc, hidden]``
    (per-chunk post-encoder frames). chunk_enc = chunk_mel // 2 (one conv2
    stride=2).
    """

    def __init__(self, config, prefix: str = "") -> None:
        super().__init__()
        self.config = config

        conv_padding = getattr(config, "conv_padding", "causal")
        self.conv1 = AeroRealtimeAudioConv1d(
            config.num_mel_bins,
            config.hidden_size,
            kernel_size=3,
            padding_mode=conv_padding,
        )
        self.conv2 = AeroRealtimeAudioConv1d(
            config.hidden_size,
            config.hidden_size,
            kernel_size=3,
            stride=2,
            padding_mode=conv_padding,
        )

        self.layers = nn.ModuleList(
            [
                AeroRealtimeAudioEncoderLayer(
                    config,
                    prefix=maybe_prefix(prefix, f"layers.{i}"),
                )
                for i in range(config.encoder_layers)
            ]
        )
        self.layer_norm = _build_audio_norm(config)
        self.rotary_emb = AeroRealtimeAudioRotaryEmbedding(config)

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        # input_features: [B*N, F, chunk_mel]
        x = nn.functional.gelu(self.conv1(input_features))
        x = nn.functional.gelu(self.conv2(x))  # [B*N, hidden, chunk_enc]
        x = x.permute(0, 2, 1)  # [B*N, chunk_enc, hidden]

        bn, chunk_enc, hidden_size = x.shape
        # Flatten chunks along sequence: [B*N * chunk_enc, hidden]
        flat = x.reshape(bn * chunk_enc, hidden_size)

        # RoPE positions per chunk: arange(chunk_enc), shared across chunks.
        position_ids = torch.arange(
            chunk_enc, device=x.device
        ).unsqueeze(0)  # [1, chunk_enc]
        cos_one, sin_one = self.rotary_emb(
            x, position_ids
        )  # [1, chunk_enc, head_dim]
        # Repeat for every chunk to match the flat sequence layout.
        cos = (
            cos_one.expand(bn, -1, -1)
            .reshape(bn * chunk_enc, -1)
            .unsqueeze(0)
        )
        sin = (
            sin_one.expand(bn, -1, -1)
            .reshape(bn * chunk_enc, -1)
            .unsqueeze(0)
        )

        # cu_seqlens: chunk boundaries.
        cu_seqlens = torch.arange(
            0,
            (bn + 1) * chunk_enc,
            chunk_enc,
            device=x.device,
            dtype=torch.int32,
        )
        max_seqlen = torch.tensor(
            chunk_enc, device=x.device, dtype=torch.int32
        )

        for layer in self.layers:
            flat = layer(flat, (cos, sin), cu_seqlens, max_seqlen)

        flat = self.layer_norm(flat)
        return flat.reshape(bn, chunk_enc, hidden_size)

    def forward_causal(self, mel, state: CausalAudioState | None, window: int):
        x, tails = causal_audio_conv(self.conv1, self.conv2, mel, state)
        start = state.position if state is not None else 0
        end = start + x.shape[1]
        positions = torch.arange(start, end, device=x.device).unsqueeze(0)
        rope = self.rotary_emb(x, positions)
        attend = CausalAudioAttention(x, state, window)
        hidden = x.squeeze(0)
        for layer in self.layers:
            hidden = layer(hidden, rope, None, None, attend)
        hidden = self.layer_norm(hidden).unsqueeze(0)
        return hidden, CausalAudioState(end, tails, attend.kv)


@dataclass
class AeroRealtimeStreamState:
    last_generated_token_id: int | None = None
    current_time_seconds: float = 0.0
    chat_started: bool = False
    audio_segment_open: bool = False


@dataclass
class AeroRealtimeChunk:
    audio: np.ndarray | None = None
    video: object | None = None
    text: str = ""
    timestamp: float | None = None
    mm_processor_kwargs: dict[str, object] | None = None


@MULTIMODAL_REGISTRY.register_processor(
    AeroRealtimeMultiModalProcessor,
    info=AeroRealtimeProcessingInfo,
    dummy_inputs=AeroRealtimeDummyInputsBuilder,
)
class AeroRealtimeForConditionalGeneration(
    Qwen3VLForConditionalGeneration,
    SupportsMultiModal,
    SupportsPP,
    SupportsMRoPE,
):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.": "language_model.model.",
            "language_model.": "language_model.model.",
            "model.vision_tower.": "visual.",
            "vision_tower.": "visual.",
            "model.multi_modal_projector.": "multi_modal_projector.",
            # Audio tower: rewrite Aero HF-style names to the chunked
            # `AeroRealtimeAudioEncoder` paths. q/k/v -> qkv_proj is handled
            # by `load_weights`.
            "model.audio_tower.embedder.": "audio_tower.",
            "audio_tower.embedder.": "audio_tower.",
            "model.audio_tower.norm.": "audio_tower.layer_norm.",
            "audio_tower.norm.": "audio_tower.layer_norm.",
            "model.audio_tower.layers.": "audio_tower.layers.",
        },
    )

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    realtime_max_tokens = 1

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return "<|vision_start|><|image_pad|><|vision_end|>"
        if modality.startswith("video"):
            return "<|vision_start|><|video_pad|><|vision_end|>"
        if modality.startswith("audio"):
            return "<|audio_start|><|audio_pad|><|audio_end|>"
        raise ValueError(f"Unsupported modality: {modality}")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        nn.Module.__init__(self)
        config: AeroRealtimeConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config

        self.config = config
        self.model_config = vllm_config.model_config
        self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self._init_video_pruning(multimodal_config)

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "visual"),
            )

        self.use_deepstack = hasattr(
            config.vision_config, "deepstack_visual_indexes"
        ) and not isinstance(self.visual, StageMissingLayer)
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        if self.use_deepstack:
            self.deepstack_input_embeds = [
                torch.zeros(
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.text_config.hidden_size,
                )
                for _ in range(self.deepstack_num_level)
            ]
            self.deepstack_input_embeds_num_tokens = 0

        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_tower = AeroRealtimeAudioEncoder(
                config.audio_config,
                prefix=maybe_prefix(prefix, "audio_tower"),
            )
            self.multi_modal_projector = AeroRealtimeMultiModalProjector(config)

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3LLMForCausalLM(
                vllm_config=vllm_config.with_hf_config(config.text_config),
                prefix=maybe_prefix(prefix, "language_model"),
            )

        if not get_pp_group().is_first_rank and hasattr(
            config.vision_config, "deepstack_visual_indexes"
        ):
            assert self.language_model.model.start_layer >= len(
                config.vision_config.deepstack_visual_indexes
            ), (
                "start_layer should be greater than or equal to "
                "len(deepstack_visual_indexes)"
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        vision_features = [
            feature
            for feature in mm_features
            if feature.modality in {"image", "video"}
        ]
        if not vision_features:
            seq_len = len(input_tokens)
            positions = (
                torch.arange(seq_len, dtype=torch.long)
                .view(1, -1)
                .expand(3, -1)
            )
            return positions.clone(), 0

        llm_pos_ids_list = []
        st = 0
        spatial_merge_size = self.config.vision_config.spatial_merge_size
        for feature in sorted(vision_features, key=lambda f: f.mm_position.offset):
            offset = feature.mm_position.offset
            actual_num_tokens = feature.mm_position.length
            if feature.modality == "image":
                t, h, w = feature.data["image_grid_thw"].data.tolist()
                assert t == 1, f"Image must have 1 frame, got {t}"
            else:
                t, h, w = feature.data["video_grid_thw"].data.tolist()

            llm_grid_h = h // spatial_merge_size
            llm_grid_w = w // spatial_merge_size
            text_len = offset - st
            st_idx = (
                llm_pos_ids_list[-1].max() + 1 if llm_pos_ids_list else 0
            )
            llm_pos_ids_list.append(
                np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx
            )

            expected_tokens_per_frame = llm_grid_h * llm_grid_w
            if actual_num_tokens > expected_tokens_per_frame:
                num_logical_frames = (
                    actual_num_tokens // expected_tokens_per_frame
                )
                remainder = actual_num_tokens % expected_tokens_per_frame
                for _ in range(num_logical_frames):
                    grid_indices = np.indices(
                        (1, llm_grid_h, llm_grid_w)
                    ).reshape(3, -1)
                    llm_pos_ids_list.append(grid_indices + text_len + st_idx)
                    st_idx = llm_pos_ids_list[-1].max() + 1
                    text_len = 0
                if remainder > 0:
                    full_grid = np.indices(
                        (1, llm_grid_h, llm_grid_w)
                    ).reshape(3, -1)
                    llm_pos_ids_list.append(
                        full_grid[:, :remainder] + text_len + st_idx
                    )
            else:
                grid_indices = np.indices(
                    (1, llm_grid_h, llm_grid_w)
                ).reshape(3, -1)
                llm_pos_ids_list.append(
                    grid_indices[:, :actual_num_tokens] + text_len + st_idx
                )

            st = offset + actual_num_tokens

        if st < len(input_tokens):
            st_idx = llm_pos_ids_list[-1].max() + 1 if llm_pos_ids_list else 0
            text_len = len(input_tokens) - st
            llm_pos_ids_list.append(
                np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx
            )

        llm_positions = np.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)
        mrope_position_delta = (
            llm_positions.max() + 1 - len(input_tokens)
        ).item()
        return torch.from_numpy(llm_positions), mrope_position_delta

    def _parse_and_validate_audio_input(
        self, **kwargs: object
    ) -> AeroRealtimeAudioFeatureInputs | None:
        input_features = kwargs.pop("input_features", None)
        audio_attention_mask = kwargs.pop("audio_attention_mask", None)
        if audio_attention_mask is None:
            audio_attention_mask = kwargs.pop("feature_attention_mask", None)
        audio_chunks_per_item = kwargs.pop("audio_chunks_per_item", None)
        if input_features is None:
            return None
        return AeroRealtimeAudioFeatureInputs(
            type="audio_features",
            input_features=input_features,
            audio_attention_mask=audio_attention_mask,
            audio_chunks_per_item=audio_chunks_per_item,
        )

    def _parse_and_validate_multimodal_inputs(
        self, **kwargs: object
    ) -> dict[str, object]:
        mm_input_by_modality: dict[str, object] = {}
        image_input = self._parse_and_validate_image_input(**kwargs)
        if image_input is not None:
            mm_input_by_modality["image"] = image_input
        video_input = self._parse_and_validate_video_input(**kwargs)
        if video_input is not None:
            mm_input_by_modality["video"] = video_input
        audio_input = self._parse_and_validate_audio_input(**kwargs)
        if audio_input is not None:
            mm_input_by_modality["audio"] = audio_input
            text_stream_ids = kwargs.pop("text_stream_ids", None)
            if text_stream_ids is not None:
                mm_input_by_modality["text_stream_ids"] = text_stream_ids
        return mm_input_by_modality

    def _process_audio_input(
        self,
        audio_input: AeroRealtimeAudioFeatureInputs,
        text_stream_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Run chunked mel features through the audio encoder + projector.

        The processor pre-chunks audio into ``[na_total, F, chunk_mel]`` where
        ``na_total`` is the number of LM audio tokens across all audio items
        and each row encodes one 80ms chunk. The encoder runs each chunk
        independently and returns ``[na_total, chunk_enc, hidden]``.
        ``chunk_enc`` equals ``downsample_factor`` (chunk_mel = 2 * df), so we
        concatenate frames along the hidden dim and project to LM hidden size.
        When ``text_stream_ids`` is given, each projected token gets its
        feedback-token embedding added before returning.
        """
        input_features = audio_input["input_features"]
        chunks_per_item = audio_input.get("audio_chunks_per_item")
        conv_dtype = self.audio_tower.conv1.weight.dtype
        per_item_sizes: list[int] | None = None
        if isinstance(input_features, (list, tuple)):
            per_item_sizes = [int(t.shape[0]) for t in input_features]
            x = torch.cat([t.to(conv_dtype) for t in input_features], dim=0)
        else:
            x = input_features.to(conv_dtype)
            if x.ndim == 4:
                per_item_sizes = [int(x.shape[1])] * int(x.shape[0])
                x = x.reshape(-1, x.shape[-2], x.shape[-1])
            elif x.ndim == 3:
                if chunks_per_item is not None:
                    per_item_sizes = (
                        torch.as_tensor(chunks_per_item).reshape(-1).tolist()
                    )
                else:
                    per_item_sizes = [1] * int(x.shape[0])
        if x.shape[0] == 0:
            lm_hidden = self.config.text_config.hidden_size
            return (input_features.new_zeros((0, lm_hidden)),)

        hidden = self.audio_tower(x)  # [na_total, chunk_enc, hidden]
        na_total, chunk_enc, hidden_size = hidden.shape
        df = int(self.config.downsample_factor)
        if chunk_enc != df:
            raise ValueError(
                f"Aero audio encoder: chunk_enc ({chunk_enc}) must equal "
                f"downsample_factor ({df})"
            )
        fat = hidden.reshape(na_total, hidden_size * df)
        proj = self.multi_modal_projector(fat)
        if per_item_sizes is not None and len(per_item_sizes) > 1:
            audio_embeddings = tuple(proj.split(per_item_sizes))
        else:
            audio_embeddings = (proj,)

        if text_stream_ids is not None:
            audio_embeddings = _combine_audio_and_text_embeddings(
                audio_embeddings,
                text_stream_ids,
                self.language_model.embed_input_ids,
            )
        return audio_embeddings

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings | None:
        mm_input_by_modality = self._parse_and_validate_multimodal_inputs(**kwargs)
        if not mm_input_by_modality:
            return None
        embeddings: list[torch.Tensor] = []
        if "image" in mm_input_by_modality:
            image_embeddings = self._process_image_input(
                mm_input_by_modality["image"]
            )
            image_embeddings = self._postprocess_image_embeds_evs(
                image_embeddings, mm_input_by_modality["image"]
            )
            embeddings.extend(image_embeddings)
        if "video" in mm_input_by_modality:
            video_embeddings = self._process_video_input(
                mm_input_by_modality["video"]
            )
            if self.is_multimodal_pruning_enabled:
                video_embeddings = self._postprocess_video_embeds_evs(
                    video_embeddings, mm_input_by_modality["video"]
                )
            embeddings.extend(video_embeddings)
        if "audio" in mm_input_by_modality:
            embeddings.extend(
                self._process_audio_input(
                    mm_input_by_modality["audio"],
                    text_stream_ids=mm_input_by_modality.get("text_stream_ids"),
                )
            )
        return tuple(embeddings)

    def embed_causal_audio(self, state: CausalAudioState | None, **kwargs):
        features = kwargs["input_features"]
        if isinstance(features, (list, tuple)):
            features = torch.cat(features, dim=0)
        features = features.to(self.audio_tower.conv1.weight.dtype)
        mel_per_token = 2 * self.config.downsample_factor
        if features.shape[-1] != mel_per_token:
            raise ValueError(f"Expected {mel_per_token} mel frames per Aero token")
        mel = features.transpose(0, 1).flatten(1).unsqueeze(0)
        hidden, state = encode_causal_audio(
            self.audio_tower, mel, state, self.config.audio_causal_window, mel_per_token
        )
        output = self.multi_modal_projector(hidden.reshape(features.shape[0], -1))
        if (feedback := kwargs.get("text_stream_ids")) is not None:
            if isinstance(feedback, (list, tuple)):
                feedback = torch.cat([t.reshape(-1) for t in feedback], dim=0)
            (output,) = _combine_audio_and_text_embeddings(
                (output,), feedback, self.language_model.embed_input_ids
            )
        return output, state

    @staticmethod
    def _iter_multimodal_token_runs(
        input_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> Iterable[tuple[int, int]]:
        positions = mask.nonzero(as_tuple=False).flatten().tolist()
        if not positions:
            return
        token_ids = input_ids[positions].tolist()
        start = prev = positions[0]
        prev_token_id = token_ids[0]
        for pos, token_id in zip(positions[1:], token_ids[1:]):
            if pos == prev + 1 and token_id == prev_token_id:
                prev = pos
                continue
            yield start, prev + 1
            start = prev = pos
            prev_token_id = token_id
        yield start, prev + 1

    @staticmethod
    def _split_embeddings_by_count(
        embeddings: Sequence[torch.Tensor],
        counts: Sequence[tuple[int, int]],
        embedding_dims: dict[int, int] | None = None,
    ) -> dict[int, torch.Tensor]:
        result: dict[int, torch.Tensor] = {}
        embedding_offsets = [0] * len(embeddings)
        for token_id, count in counts:
            parts: list[torch.Tensor] = []
            remaining = count
            expected_dim = (
                embedding_dims.get(token_id) if embedding_dims else None
            )
            for embedding_idx, embedding in enumerate(embeddings):
                embedding_offset = embedding_offsets[embedding_idx]
                if embedding_offset == embedding.shape[0]:
                    continue
                if expected_dim is not None and embedding.shape[-1] != expected_dim:
                    continue
                available = embedding.shape[0] - embedding_offset
                take = min(remaining, available)
                parts.append(
                    embedding[embedding_offset : embedding_offset + take]
                )
                embedding_offsets[embedding_idx] += take
                remaining -= take
                if remaining == 0:
                    break
            if remaining != 0:
                raise ValueError("Multimodal embedding/token count mismatch")
            result[token_id] = torch.cat(parts, dim=0)
        if any(
            offset != embedding.shape[0]
            for offset, embedding in zip(embedding_offsets, embeddings)
        ):
            raise ValueError("Multimodal embedding/token count mismatch")
        return result

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds

        is_multimodal = _require_is_multimodal(is_multimodal).to(
            input_ids.device
        )
        image_mask = is_multimodal & (input_ids == self.config.image_token_id)
        video_mask = is_multimodal & (input_ids == self.config.video_token_id)
        audio_mask = is_multimodal & (input_ids == self.config.audio_token_id)
        mm_mask = image_mask | video_mask | audio_mask

        counts = torch.stack(
            [image_mask.sum(), video_mask.sum(), audio_mask.sum()]
        ).tolist()
        modality_counts = list(
            zip(
                [
                    self.config.image_token_id,
                    self.config.video_token_id,
                    self.config.audio_token_id,
                ],
                counts,
            )
        )
        input_ids_cpu = input_ids.cpu()
        modality_embeddings = self._split_embeddings_by_count(
            multimodal_embeddings,
            [(token_id, count) for token_id, count in modality_counts if count],
            {
                self.config.image_token_id: self.visual_dim + self.multiscale_dim,
                self.config.video_token_id: self.visual_dim + self.multiscale_dim,
                self.config.audio_token_id: self.config.text_config.hidden_size,
            },
        )
        modality_offsets = dict.fromkeys(modality_embeddings, 0)

        runs: list[tuple[int, int, int, torch.Tensor]] = []
        vision_embeddings: list[torch.Tensor] = []
        for start, end in self._iter_multimodal_token_runs(input_ids_cpu, mm_mask):
            run_len = end - start
            token_id = int(input_ids_cpu[start])
            modality_offset = modality_offsets[token_id]
            run_embeds = modality_embeddings[token_id][
                modality_offset : modality_offset + run_len
            ].to(inputs_embeds.dtype)
            if run_embeds.shape[0] != run_len:
                raise ValueError("Multimodal embedding/token count mismatch")
            modality_offsets[token_id] += run_len
            runs.append((start, end, token_id, run_embeds))
            if token_id in (
                self.config.image_token_id,
                self.config.video_token_id,
            ):
                vision_embeddings.append(run_embeds)

        processed_vision_embeddings: tuple[torch.Tensor, ...] = tuple(
            vision_embeddings
        )
        if self.use_deepstack and vision_embeddings:
            deepstack_input_embeds, processed_vision_embeddings = (
                self._compute_deepstack_embeds(
                    inputs_embeds=inputs_embeds,
                    multimodal_embeddings=tuple(vision_embeddings),
                    is_multimodal=image_mask | video_mask,
                )
            )
            self._set_deepstack_input_embeds(deepstack_input_embeds)

        vision_idx = 0
        for start, end, token_id, run_embeds in runs:
            if token_id == self.config.audio_token_id:
                inputs_embeds[start:end] = (
                    inputs_embeds[start:end] + run_embeds
                )
            else:
                if token_id in (
                    self.config.image_token_id,
                    self.config.video_token_id,
                ):
                    run_embeds = processed_vision_embeddings[
                        vision_idx
                    ].to(inputs_embeds.dtype)
                    vision_idx += 1
                inputs_embeds[start:end] = run_embeds

        return inputs_embeds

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

        if inputs_embeds is not None and get_pp_group().is_first_rank:
            deepstack_input_embeds = self._get_deepstack_input_embeds(
                inputs_embeds.size(0)
            )
        else:
            deepstack_input_embeds = None

        hidden_states = self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            deepstack_input_embeds=deepstack_input_embeds,
        )

        if inputs_embeds is not None and get_pp_group().is_first_rank:
            self._clear_deepstack_input_embeds(inputs_embeds.size(0))

        return hidden_states

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]:
        # AutoWeightsLoader can't stack q/k/v -> qkv_proj on its own without a
        # full model-level stacked_params_mapping (which would also affect the
        # language model). Manually fan q/k/v_proj into qkv_proj for the audio
        # tower and let AutoWeightsLoader handle everything else.
        audio_qkv_shards = {
            ".self_attn.q_proj": "q",
            ".self_attn.k_proj": "k",
            ".self_attn.v_proj": "v",
        }
        audio_params = dict(self.audio_tower.named_parameters())
        audio_loaded: set[str] = set()
        direct_weights: list[tuple[str, torch.Tensor]] = []
        other_weights: list[tuple[str, torch.Tensor]] = []

        for name, w in weights:
            if name.startswith("lm_head."):
                direct_weights.append((f"language_model.{name}", w))
                continue
            mapped = self.hf_to_vllm_mapper._map_name(name)
            if not mapped.startswith("audio_tower."):
                other_weights.append((name, w))
                continue
            inner = mapped[len("audio_tower.") :]
            handled = False
            for shard_name, shard_id in audio_qkv_shards.items():
                if shard_name not in inner:
                    continue
                fused = inner.replace(shard_name, ".self_attn.qkv_proj")
                if fused not in audio_params:
                    continue
                param = audio_params[fused]
                param.weight_loader(param, w, shard_id)
                audio_loaded.add(f"audio_tower.{fused}")
                handled = True
                break
            if not handled:
                other_weights.append((name, w))

        loader = AutoWeightsLoader(self)
        direct_loaded = loader.load_weights(direct_weights)
        other_loaded = loader.load_weights(
            other_weights, mapper=self.hf_to_vllm_mapper
        )
        return direct_loaded | other_loaded | audio_loaded

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector="multi_modal_projector",
            tower_model=["visual.", "audio_tower."],
        )

    @staticmethod
    async def _drain_generated_tokens(
        input_stream: asyncio.Queue[list[int]],
        state: AeroRealtimeStreamState,
        ignored_token_ids: set[int] | None = None,
    ) -> None:
        ignored = ignored_token_ids or set()
        if state.chat_started:
            token_ids = await input_stream.get()
            for token_id in reversed(token_ids):
                if token_id not in ignored:
                    state.last_generated_token_id = token_id
                    break
        newest: int | None = None
        while True:
            try:
                token_ids = input_stream.get_nowait()
            except asyncio.QueueEmpty:
                break
            for token_id in reversed(token_ids):
                if token_id not in ignored:
                    newest = token_id
                    break
        if newest is not None:
            state.last_generated_token_id = newest

    @classmethod
    def _build_realtime_delta(
        cls,
        tokenizer: object,
        state: AeroRealtimeStreamState,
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

        if num_video_tokens > 0:
            if state.audio_segment_open:
                parts.append("<|audio_end|>")
                state.audio_segment_open = False
            if timestamp is not None:
                parts.append(f"<{timestamp:.1f} seconds>")
            parts.extend(
                ["<|vision_start|>", "<|video_pad|>", "<|vision_end|>"]
            )

        if num_audio_tokens > 0:
            if not state.audio_segment_open:
                parts.append("<|audio_start|>")
                state.audio_segment_open = True
            parts.append("<|audio_pad|>")

        return tokenizer.encode("".join(parts)) if parts else []

    @staticmethod
    def _get_audio_token_count(processor: object, audio_chunk: np.ndarray) -> int:
        feature_extractor = processor.feature_extractor
        win_length = int(getattr(feature_extractor, "win_length", 400))
        hop_length = int(getattr(feature_extractor, "hop_length", 160))
        n_samples = int(np.asarray(audio_chunk).shape[-1])
        mel_frames = (
            0
            if n_samples < win_length
            else (n_samples - win_length) // hop_length + 1
        )
        chunk_mel = int(processor.audio_length_per_tok)
        return (mel_frames + chunk_mel - 1) // chunk_mel

    @staticmethod
    def _get_video_token_count(processor: object, video: object) -> int:
        video_processor = processor.video_processor
        video_metadata = None
        if isinstance(video, tuple) and len(video) == 2:
            video, video_metadata = video
        kwargs: dict[str, object] = {"return_metadata": True}
        if video_metadata is not None:
            kwargs["video_metadata"] = [video_metadata]
        inputs = video_processor(videos=video, **kwargs)
        grid = torch.as_tensor(inputs["video_grid_thw"])
        if grid.ndim == 2:
            grid = grid[0]
        return int(grid.prod().item()) // int(video_processor.merge_size**2)

    @staticmethod
    def _chunk_value(chunk: object, name: str, default=None):
        if isinstance(chunk, AeroRealtimeChunk):
            return getattr(chunk, name)
        if isinstance(chunk, Mapping):
            return chunk.get(name, default)
        return default

    @classmethod
    async def buffer_realtime_omni(
        cls,
        chunk_stream: AsyncGenerator[object, None],
        input_stream: asyncio.Queue[list[int]],
        model_config: ModelConfig,
    ) -> AsyncGenerator[PromptType, None]:
        processor = cached_processor_from_config(model_config)
        feature_extractor = processor.feature_extractor
        sampling_rate = float(feature_extractor.sampling_rate)
        tokenizer = cached_tokenizer_from_config(model_config)
        hf_config = model_config.hf_config
        audio_token_id = hf_config.audio_token_index
        audio_start_token_id = hf_config.audio_start_token_index
        audio_end_token_id = hf_config.audio_end_token_index
        video_token_id = hf_config.video_token_index
        rt_pad_id = hf_config.rt_pad_token_index
        rt_speak_id = hf_config.rt_speak_token_index
        rt_end_id = hf_config.rt_end_token_index
        ignored_token_ids = {
            audio_start_token_id,
            audio_end_token_id,
            rt_pad_id,
            rt_speak_id,
            rt_end_id,
        }
        state = AeroRealtimeStreamState()

        async for chunk in chunk_stream:
            audio_chunk = cls._chunk_value(chunk, "audio")
            if audio_chunk is None:
                continue
            audio_chunk = np.asarray(audio_chunk, dtype=np.float32)
            video_chunk = cls._chunk_value(chunk, "video")
            text_prefix = str(cls._chunk_value(chunk, "text", "") or "")
            timestamp = cls._chunk_value(chunk, "timestamp")
            await cls._drain_generated_tokens(
                input_stream, state, ignored_token_ids=ignored_token_ids
            )
            num_audio_tokens = cls._get_audio_token_count(processor, audio_chunk)
            num_video_tokens = (
                cls._get_video_token_count(processor, video_chunk)
                if video_chunk is not None
                else 0
            )
            prompt_ids = cls._build_realtime_delta(
                tokenizer,
                state,
                num_audio_tokens=num_audio_tokens,
                video_token_id=video_token_id,
                num_video_tokens=num_video_tokens,
                text_prefix=text_prefix,
                timestamp=timestamp,
            )
            feedback_id = (
                state.last_generated_token_id
                if state.last_generated_token_id is not None
                else rt_pad_id
            )
            if cls._chunk_value(chunk, "force_rt_pad", False):
                feedback_id = rt_pad_id
            state.last_generated_token_id = None
            state.current_time_seconds += len(audio_chunk) / sampling_rate
            multi_modal_data: dict[str, object] = {"audio": audio_chunk}
            mm_processor_kwargs = dict(
                cls._chunk_value(chunk, "mm_processor_kwargs", {}) or {}
            )
            mm_processor_kwargs["aero_text_stream_id"] = feedback_id
            if video_chunk is not None:
                multi_modal_data["video"] = video_chunk
            yield TokensPrompt(
                prompt_token_ids=prompt_ids,
                multi_modal_data=multi_modal_data,
                mm_processor_kwargs=mm_processor_kwargs,
            )
