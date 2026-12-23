# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class CausalAudioState:
    position: int
    conv_tail: tuple[torch.Tensor, torch.Tensor]
    kv: list[tuple[torch.Tensor, torch.Tensor]]


def _causal_conv(conv, x, tail):
    history = conv.kernel_size[0] - conv.stride[0]
    x = F.pad(x, (history, 0)) if tail is None else torch.cat((tail, x), dim=-1)
    y = F.conv1d(x, conv.weight, conv.bias, stride=conv.stride)
    return F.gelu(y), x[..., -history:].clone()


def causal_audio_conv(conv1, conv2, mel, state):
    tails = state.conv_tail if state is not None else (None, None)
    x, tail1 = _causal_conv(conv1, mel, tails[0])
    x, tail2 = _causal_conv(conv2, x, tails[1])
    return x.transpose(1, 2), (tail1, tail2)


def _use_flash_causal_audio(x: torch.Tensor) -> bool:
    return x.is_cuda and x.dtype in (torch.float16, torch.bfloat16)


def encode_causal_audio(tower, mel, state, window, mel_per_token):
    chunk_tokens = 4096 if _use_flash_causal_audio(mel) else 64
    chunk_mel = chunk_tokens * mel_per_token
    if mel.shape[-1] <= chunk_mel:
        return tower.forward_causal(mel, state, window)
    outputs = []
    for chunk in mel.split(chunk_mel, dim=-1):
        output, state = tower.forward_causal(chunk, state, window)
        outputs.append(output)
    return torch.cat(outputs, dim=1), state


class CausalAudioAttention:
    def __init__(
        self, x: torch.Tensor, state: CausalAudioState | None, window: int
    ) -> None:
        self.state = state
        self.keep = window - 1
        self.kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        past = state.kv[0][0].shape[-2] if state is not None else 0
        length = x.shape[1]
        self.past = past
        self.length = length
        self.use_flash = _use_flash_causal_audio(x)
        self.mask = None
        self._cu_q = None
        self._cu_k = None
        if self.use_flash:
            self._cu_q = torch.tensor([0, length], device=x.device, dtype=torch.int32)
            self._cu_k = torch.tensor(
                [0, past + length], device=x.device, dtype=torch.int32
            )
        elif past or length > window:
            key = torch.arange(past + length, device=x.device)
            delta = key[past:, None] - key[None, :]
            self.mask = (delta >= 0) & (delta < window)

    def __call__(self, q, k, v, *, scale=None):
        if self.state is not None:
            past_k, past_v = self.state.kv[len(self.kv)]
            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)
        start = max(0, k.shape[-2] - self.keep)
        self.kv.append((k[..., start:, :].clone(), v[..., start:, :].clone()))
        if self.use_flash and q.shape[-1] <= 256:
            from vllm.vllm_flash_attn import flash_attn_varlen_func

            q_fa = q.squeeze(0).transpose(0, 1).contiguous()
            k_fa = k.squeeze(0).transpose(0, 1).contiguous()
            v_fa = v.squeeze(0).transpose(0, 1).contiguous()
            out = flash_attn_varlen_func(
                q_fa,
                k_fa,
                v_fa,
                max_seqlen_q=self.length,
                cu_seqlens_q=self._cu_q,
                max_seqlen_k=self.past + self.length,
                cu_seqlens_k=self._cu_k,
                softmax_scale=scale,
                causal=True,
                window_size=(self.keep, 0),
            )
            return out.transpose(0, 1).unsqueeze(0)
        return F.scaled_dot_product_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            attn_mask=self.mask,
            is_causal=self.mask is None,
            scale=scale,
            enable_gqa=q.shape[1] != k.shape[1],
        )
