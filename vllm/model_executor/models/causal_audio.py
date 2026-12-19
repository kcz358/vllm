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


def encode_causal_audio(tower, mel, state, window, mel_per_token):
    outputs = []
    for chunk in mel.split(64 * mel_per_token, dim=-1):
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
        self.mask = None
        if past or length > window:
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
        return F.scaled_dot_product_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            attn_mask=self.mask,
            is_causal=self.mask is None,
            scale=scale,
            enable_gqa=q.shape[1] != k.shape[1],
        )
