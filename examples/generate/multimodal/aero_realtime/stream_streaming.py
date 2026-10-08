# SPDX-License-Identifier: Apache-2.0

"""Streaming Aero Realtime Stream QA.

==============================================================================
Causal structure (authoritative; matches training layout)
==============================================================================

Model: ``AeroRealtimeStreamForConditionalGeneration``
(``model_type=aero_realtime_stream``, subclasses the codec model). This is
"codec + decoupled prompt/audio": codec streaming and aero-realtime share the
same causal co-stream, only vision changes from sampled frames to codec patches;
stream additionally detaches the prompt/audio-token binding and advances one
1-second window at a time.

One window == one second. Per-second token layout (append-only):

    [<|vision_start|> <|video_pad|> x blocks <|vision_end|>]   # codec video for this second (optional)
    <|audio_start|> <|audio_pad|> <|audio_end|>                # ONE placeholder...
    [user text, e.g. the question]                             # optional
    <decision>                                                 # exactly 1 token
    [<content> x rate] [<|rt_fill|> x pad] <eos>               # only if speaking

Key facts:
  - The single ``<|audio_pad|>`` placeholder is EXPANDED by the processor into
    ``ceil(mel_frames / 2)`` audio tokens. At 16 kHz this is **25 audio tokens
    per 1-second window** (NOT 1). Confirmed empirically:
    ``AeroRealtimeStreamProcessor`` on 1.0s -> ``chunks_per_item=[25]``.
  - ``<decision>`` is constrained to ``{rt_pad, rt_13hz, rt_25hz}``:
      * ``rt_pad``   -> silence; the window is exactly ONE token.
      * ``rt_13hz``  -> speaks; followed by 13 content tokens.
      * ``rt_25hz``  -> speaks; followed by 25 content tokens.
    Content shorter than the rate is padded with ``rt_fill`` then ``eos``.
  - Rate token ids (stream ckpt): rt_pad=151673, rt_13hz=151676, rt_25hz=151677,
    rt_fill=151678, eos=151645.

So the full autoregressive sequence is:

    [video_1][audio_1 x25][dec_1 (+ content_1)] [video_2][audio_2 x25][dec_2 ...] ...

Ground truth for the training-side layout:
  aero-realtime/src/aero_realtime/dataset/aero_realtime_stream/processor.py
    -> AeroRealtimeStreamDataProcessor._build_codec_sequence

==============================================================================
Incremental inference and batching
==============================================================================

Each window supplies only its new audio, video, and text to one resumable
request. The decision and optional body are separate streaming input chunks
with their own sampling parameters. The final sampled token of each chunk is
reintroduced in the next prompt because the scheduler has not computed its KV.

Multiple samples (each ``--video-path`` / ``--messages-json`` pair) are driven
as concurrent resumable requests on one engine, so the engine continuous-batches
their windows.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import subprocess
import tempfile
import time
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from functools import partial

import av
import numpy as np
import torch

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.protocol import StreamingInput
from vllm.inputs import TokensPrompt
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM

from codec_utils import SAMPLE_RATE, load_video_audio, preprocess_codec_video

DEFAULT_MODEL = (
    "/sn-post/kckczhang/output/"
    "aero_realtime_stream_qwen3_vl_friz/checkpoint-250"
)
DEFAULT_VIDEO = "/sn-post/kckczhang/aero-realtime/assets/demo.mp4"


def _extend_rope_cache(config, max_position_embeddings: int):
    config.get_text_config().max_position_embeddings = max_position_embeddings
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Streaming Aero Realtime Stream QA")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--video-path",
        action="append",
        default=None,
        help="Local video per sample. Repeat to batch multiple samples.",
    )
    parser.add_argument(
        "--messages-json",
        action="append",
        default=None,
        help="Per-sample messages JSON. Repeat to batch multiple samples.",
    )
    parser.add_argument("--sample-fps", type=float, default=30.0)
    parser.add_argument("--max-duration", type=float, default=None)
    parser.add_argument("--ask-second", type=int, default=4)
    parser.add_argument("--start-second", type=int, default=0)
    parser.add_argument("--question", default="What is happening now?")
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument(
        "--mrope-max-position-embeddings",
        type=int,
        default=524288,
        help="Extend the text RoPE cache so long streams do not exceed it.",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def _window_prompt(tokenizer, video_blocks: int, audio: bool, text: str) -> list[int]:
    ids: list[int] = []
    if video_blocks:
        ids.extend(
            tokenizer.encode(
                "<|vision_start|><|video_pad|><|vision_end|>",
                add_special_tokens=False,
            )
        )
    if audio:
        ids.extend(
            tokenizer.encode(
                "<|audio_start|><|audio_pad|><|audio_end|>",
                add_special_tokens=False,
            )
        )
    if text:
        ids.extend(tokenizer.encode(text, add_special_tokens=False))
    return ids


def _format_window(tokenizer, token_ids: list[int], config) -> str:
    if not token_ids or token_ids[0] == config.rt_pad_token_index:
        return ""
    rates = {
        config.rt_13hz_token_index: 13,
        config.rt_25hz_token_index: 25,
    }
    rate = rates.get(token_ids[0])
    if rate is None:
        return tokenizer.decode(token_ids, skip_special_tokens=True)
    content = token_ids[1 : rate + 1]
    content = [token for token in content if token != config.rt_fill_token_index]
    return tokenizer.decode(content, skip_special_tokens=True)


def _prepare_video(path: str, sample_fps: float, max_duration: float | None):
    if max_duration is None:
        try:
            return preprocess_codec_video(path, sample_fps=sample_fps)
        except RuntimeError as exc:
            if "missing bitcost data" not in str(exc):
                raise
    with tempfile.TemporaryDirectory(prefix="aero-stream-") as directory:
        converted = f"{directory}/video.mp4"
        command = ["ffmpeg", "-y", "-loglevel", "error", "-i", path]
        if max_duration is not None:
            command.extend(["-t", str(max_duration)])
        command.extend([
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "copy",
            converted,
        ])
        subprocess.run(command, check=True)
        return preprocess_codec_video(converted, sample_fps=sample_fps)


def _load_schedule(path: str | None) -> dict[int, list[str]]:
    if not path:
        return {}
    with open(path, encoding="utf-8") as file:
        messages = json.load(file)
    scheduled: dict[int, list[str]] = {}
    for message in messages:
        if message.get("role") != "user" or message.get("time") is None:
            continue
        parts = [
            item["text"]
            for item in message.get("content", [])
            if item.get("type") == "text" and item.get("text")
        ]
        if parts:
            scheduled.setdefault(max(0, int(message["time"])), []).extend(parts)
    return scheduled


@dataclass
class _Sample:
    index: int
    video_path: str
    codec: object
    audio: np.ndarray
    scheduled_text: dict[int, list[str]]
    n_windows: int
    feedback: asyncio.Queue = field(default_factory=asyncio.Queue)
    frame_cursor: int = 0
    context_tokens: int = 0
    carry: list[int] = field(default_factory=list)
    output_text: list[str] = field(default_factory=list)

    def tag(self) -> str:
        return f"[s{self.index}]"


def _load_samples(args: argparse.Namespace) -> list[_Sample]:
    videos = args.video_path or [DEFAULT_VIDEO]
    jsons = args.messages_json or [None]
    count = max(len(videos), len(jsons))
    videos = videos * count if len(videos) == 1 else videos
    jsons = jsons * count if len(jsons) == 1 else jsons
    if len(videos) != count or len(jsons) != count:
        raise ValueError("--video-path and --messages-json must be equal length")
    samples = []
    for index, (video_path, messages_json) in enumerate(zip(videos, jsons)):
        codec = _prepare_video(video_path, args.sample_fps, args.max_duration)
        with av.open(video_path) as container:
            has_audio = bool(container.streams.audio)
            duration = container.duration / av.time_base
        audio = (
            load_video_audio(video_path)
            if has_audio
            else np.zeros(round(duration * SAMPLE_RATE), dtype=np.float32)
        )
        if args.max_duration is not None:
            audio = audio[: round(args.max_duration * SAMPLE_RATE)]
        n_windows = math.ceil(len(audio) / SAMPLE_RATE)
        if not 0 <= args.start_second < n_windows:
            raise ValueError("start-second must be within the video duration")
        samples.append(
            _Sample(
                index=index,
                video_path=video_path,
                codec=codec,
                audio=audio,
                scheduled_text=_load_schedule(messages_json),
                n_windows=n_windows,
            )
        )
    return samples


async def run_stream(args: argparse.Namespace) -> None:
    total_start = time.perf_counter()
    samples = _load_samples(args)
    max_windows = max(sample.n_windows for sample in samples)

    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=args.model,
            enforce_eager=True,
            max_model_len=args.max_model_len,
            max_num_seqs=len(samples),
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size,
            limit_mm_per_prompt={
                "video": max(128, max_windows),
                "audio": max(128, max_windows),
            },
            mm_processor_cache_gb=0,
            enable_mm_embeds=True,
            hf_overrides=partial(
                _extend_rope_cache,
                max_position_embeddings=args.mrope_max_position_embeddings,
            ),
        )
    )
    tokenizer = engine.tokenizer
    config = engine.model_config.hf_config
    decision_params = SamplingParams(
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        max_tokens=1,
        allowed_token_ids=[
            config.rt_pad_token_index,
            config.rt_13hz_token_index,
            config.rt_25hz_token_index,
        ],
        output_kind=RequestOutputKind.DELTA,
        skip_clone=True,
    )
    body_params = SamplingParams(
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        max_tokens=1,
        output_kind=RequestOutputKind.DELTA,
        skip_clone=True,
    )
    rates = {
        config.rt_13hz_token_index: 13,
        config.rt_25hz_token_index: 25,
    }
    inference_start = time.perf_counter()

    async def inputs(sample: _Sample) -> AsyncGenerator[StreamingInput, None]:
        codec = sample.codec
        prefill_ids: list[int] = []
        prefill_audio: list[np.ndarray] = []
        prefill_video: list[dict] = []
        for second in range(sample.n_windows):
            first = sample.frame_cursor
            while (
                sample.frame_cursor < len(codec.frame_pts)
                and codec.frame_pts[sample.frame_cursor] < second + 1
            ):
                sample.frame_cursor += 1
            video = (
                codec.items(first, sample.frame_cursor)
                if sample.frame_cursor > first
                else None
            )
            blocks = (
                int(video["video_num_patches"].sum()) // config.codec_block_size**2
                if video is not None
                else 0
            )
            if not blocks:
                video = None
            segment = sample.audio[second * SAMPLE_RATE : (second + 1) * SAMPLE_RATE]
            text = ""
            if sample.scheduled_text:
                text = " ".join(sample.scheduled_text.get(second, []))
            elif second == args.ask_second:
                text = args.question
            window_ids = _window_prompt(tokenizer, blocks, True, text)
            if second < args.start_second:
                prefill_ids.extend(window_ids)
                prefill_ids.append(config.rt_pad_token_index)
                prefill_audio.append(segment)
                if video is not None:
                    prefill_video.append(video)
                sample.context_tokens += len(window_ids) + 1
                continue
            sample.context_tokens += len(window_ids)
            if second == args.start_second and prefill_ids:
                video_items = prefill_video + ([video] if video is not None else [])
                mm_data: dict[str, object] = {"audio": prefill_audio + [segment]}
                if video_items:
                    video_data = {
                        key: torch.cat([item[key] for item in video_items])
                        for key in video_items[0]
                    }
                    for key in ("video_num_patches", "video_num_frames"):
                        video_data[key] = torch.tensor(
                            [int(item[key].sum()) for item in video_items]
                        )
                    mm_data["video"] = video_data
                print(
                    f"{sample.tag()} [prefill] seconds={args.start_second} "
                    f"context_tokens={len(prefill_ids)}",
                    flush=True,
                )
            else:
                mm_data = {"audio": [segment]}
            if video is not None and not prefill_ids:
                mm_data["video"] = video
            prompt = TokensPrompt(
                prompt_token_ids=prefill_ids + sample.carry + window_ids,
                multi_modal_data=mm_data,
            )
            prefill_ids = []
            prefill_audio = []
            prefill_video = []
            input_parts = []
            if blocks:
                input_parts.append(
                    f"<|vision_start|><|video_pad|> x {blocks}"
                    "<|vision_end|>"
                )
            input_parts.append(
                f"<|audio_start|><|audio_pad|> x "
                f"{sum(token == config.audio_token_index for token in window_ids)}"
                "<|audio_end|>"
            )
            if text:
                input_parts.append(repr(text))
            print(
                f"{sample.tag()} [input {second:04d}s] "
                f"audio_samples={len(segment)} "
                f"video_frames={sample.frame_cursor - first} "
                f"video_blocks={blocks} "
                f"context_tokens={sample.context_tokens} "
                f"window={' '.join(input_parts)}",
                flush=True,
            )
            yield StreamingInput(prompt=prompt, sampling_params=decision_params)
            decision = await sample.feedback.get()
            if len(decision) != 1:
                raise RuntimeError(f"Expected one decision token, got {decision}")
            window_tokens = decision.copy()
            rate = rates.get(decision[0])
            if rate is not None:
                body: list[int] = []
                previous = decision
                for _ in range(rate):
                    yield StreamingInput(
                        prompt=TokensPrompt(prompt_token_ids=previous),
                        sampling_params=body_params,
                    )
                    generated = await sample.feedback.get()
                    if len(generated) != 1:
                        raise RuntimeError(f"Expected one body token, got {generated}")
                    if generated[0] == tokenizer.eos_token_id:
                        break
                    body.extend(generated)
                    previous = generated
                window_tokens += body
                window_tokens += [config.rt_fill_token_index] * (rate - len(body))
                window_tokens.append(tokenizer.eos_token_id)
                if len(body) == rate:
                    sample.carry = body[-1:] + [tokenizer.eos_token_id]
                else:
                    sample.carry = window_tokens[-(rate - len(body) + 1) :]
            else:
                sample.carry = decision
            decoded_text = _format_window(tokenizer, window_tokens, config)
            token_names = tokenizer.convert_ids_to_tokens(window_tokens)
            sample.output_text.append(decoded_text)
            print(
                f"{sample.tag()} [output {second:04d}s] tokens={token_names} "
                f"text={decoded_text!r}",
                flush=True,
            )
            if args.verbose:
                print(
                    f"{sample.tag()} [output_ids {second:04d}s] {window_tokens}",
                    flush=True,
                )
            sample.context_tokens += len(window_tokens)

    async def drive(sample: _Sample) -> None:
        generated: list[int] = []
        async for output in engine.generate(
            inputs(sample),
            decision_params,
            f"aero-stream-{sample.index}-{uuid.uuid4()}",
        ):
            if not output.outputs:
                continue
            completion = output.outputs[0]
            generated.extend(completion.token_ids)
            if completion.finish_reason is not None:
                sample.feedback.put_nowait(generated)
                generated = []

    try:
        await asyncio.gather(*(drive(sample) for sample in samples))
        inference_seconds = time.perf_counter() - inference_start
        for sample in samples:
            print(
                f"{sample.tag()} [sample] {''.join(sample.output_text)!r}",
                flush=True,
            )
        print(
            f"[timing] video={max_windows}s samples={len(samples)} "
            f"inference={inference_seconds:.2f}s "
            f"speed={max_windows / inference_seconds:.2f}x "
            f"total={time.perf_counter() - total_start:.2f}s",
            flush=True,
        )
    finally:
        engine.shutdown()


if __name__ == "__main__":
    asyncio.run(run_stream(parse_args()))
