# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Offline batched multi-turn Aero Realtime Stream QA.

Same causal layout as ``stream_streaming.py`` (one window == one second,
``[video][audio x25][text][decision (+ content)]``) but every step re-sends the
full prompt through the offline ``LLM.generate`` path instead of the resumable
streaming-input path.

The first ``--start-second`` windows are prefill-only: their decision is fixed
to ``rt_pad`` and they are folded into the first generated prompt. From
``--start-second`` onward each window is appended and answered one second at a
time. Independent samples (each with its own ``--messages-json``) are advanced
in lockstep and batched into a single ``LLM.generate`` call per second.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
import time
from dataclasses import dataclass, field

import av
import numpy as np
import torch
from codec_utils import SAMPLE_RATE, load_video_audio, preprocess_codec_video

from vllm import LLM
from vllm.inputs import TokensPrompt
from vllm.sampling_params import SamplingParams
from vllm.transformers_utils.config import get_config

DEFAULT_MODEL = (
    "/sn-post/kckczhang/output/"
    "aero_realtime_stream_qwen3_vl_friz/checkpoint-250"
)
DEFAULT_VIDEO = "/sn-post/kckczhang/aero-realtime/assets/demo.mp4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline batched Aero Realtime Stream QA"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--video-path",
        action="append",
        default=None,
        help="Local video per sample. Repeat for multiple samples.",
    )
    parser.add_argument(
        "--messages-json",
        action="append",
        default=None,
        help="Per-sample messages JSON. Repeat for multiple samples.",
    )
    parser.add_argument("--sample-fps", type=float, default=30.0)
    parser.add_argument("--max-duration", type=float, default=None)
    parser.add_argument(
        "--start-second",
        type=int,
        default=30,
        help="Windows before this second are prefill (forced rt_pad).",
    )
    parser.add_argument("--question", default="What is happening now?")
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-num-seqs", type=int, default=0)
    parser.add_argument("--mm-processor-cache-gb", type=float, default=0)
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


def _batch_video(items: list[dict]) -> dict[str, object]:
    data = {
        key: torch.cat([item[key] for item in items]) for key in items[0]
    }
    for key in ("video_num_patches", "video_num_frames"):
        data[key] = torch.tensor([int(item[key].sum()) for item in items])
    return data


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


def _load_schedule(path: str | None, question: str, start_second: int):
    if not path:
        return {start_second: [question]}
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
    codec: object
    audio: np.ndarray | None
    scheduled_text: dict[int, list[str]]
    n_video_windows: int
    total_windows: int
    history_ids: list[int] = field(default_factory=list)
    audio_items: list[np.ndarray] = field(default_factory=list)
    video_items: list[dict] = field(default_factory=list)
    output_text: list[str] = field(default_factory=list)
    frame_cursor: int = 0

    def mm_data(self) -> dict[str, object]:
        data: dict[str, object] = {}
        if self.audio_items:
            data["audio"] = list(self.audio_items)
        if self.video_items:
            data["video"] = _batch_video(self.video_items)
        return data


def _build_sample(
    video_path: str,
    messages_json: str | None,
    args: argparse.Namespace,
) -> _Sample:
    codec = _prepare_video(video_path, args.sample_fps, args.max_duration)
    config = get_config(args.model, trust_remote_code=False)
    audio = load_video_audio(video_path) if config.enable_audio else None
    if audio is not None and args.max_duration is not None:
        audio = audio[: round(args.max_duration * SAMPLE_RATE)]
    scheduled = _load_schedule(messages_json, args.question, args.start_second)
    if audio is not None:
        duration = len(audio) / SAMPLE_RATE
    else:
        with av.open(video_path) as container:
            stream = container.streams.video[0]
            duration = (
                float(stream.duration * stream.time_base)
                if stream.duration is not None
                else float(container.duration or 0) / av.time_base
            )
        if args.max_duration is not None:
            duration = min(duration, args.max_duration)
    n_video_windows = math.ceil(duration)
    last_ask = max(scheduled, default=args.start_second)
    total_windows = max(n_video_windows, last_ask + 1)
    return _Sample(
        codec=codec,
        audio=audio,
        scheduled_text=scheduled,
        n_video_windows=n_video_windows,
        total_windows=total_windows,
    )


def _advance_window(
    sample: _Sample, second: int, tokenizer, config
) -> tuple[list[int], int, str]:
    first = sample.frame_cursor
    while (
        sample.frame_cursor < len(sample.codec.frame_pts)
        and sample.codec.frame_pts[sample.frame_cursor] < second + 1
    ):
        sample.frame_cursor += 1
    video = (
        sample.codec.items(first, sample.frame_cursor)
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
    if config.enable_audio:
        start = second * SAMPLE_RATE
        segment = sample.audio[start : start + SAMPLE_RATE]
        if len(segment) < SAMPLE_RATE:
            segment = np.pad(segment, (0, SAMPLE_RATE - len(segment)))
        sample.audio_items.append(segment)
    text = " ".join(sample.scheduled_text.get(second, []))
    window_ids = _window_prompt(tokenizer, blocks, config.enable_audio, text)
    if video is not None:
        sample.video_items.append(video)
    return window_ids, blocks, text


def run(args: argparse.Namespace) -> None:
    total_start = time.perf_counter()
    videos = args.video_path or [DEFAULT_VIDEO]
    jsons = args.messages_json or [None]
    count = max(len(videos), len(jsons))
    videos = videos * count if len(videos) == 1 else videos
    jsons = jsons * count if len(jsons) == 1 else jsons
    if len(videos) != count or len(jsons) != count:
        raise ValueError("--video-path and --messages-json must be equal length")
    samples = [
        _build_sample(video, js, args) for video, js in zip(videos, jsons)
    ]
    max_windows = max(sample.total_windows for sample in samples)

    config = get_config(args.model, trust_remote_code=False)
    mm_limits = {"video": max_windows}
    if config.enable_audio:
        mm_limits["audio"] = max_windows
    llm = LLM(
        model=args.model,
        enforce_eager=True,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs or len(samples),
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        limit_mm_per_prompt=mm_limits,
        mm_processor_cache_gb=args.mm_processor_cache_gb,
        enable_mm_embeds=True,
    )
    tokenizer = llm.get_tokenizer()
    config = llm.model_config.hf_config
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
    )
    rates = {
        config.rt_13hz_token_index: 13,
        config.rt_25hz_token_index: 25,
    }

    inference_start = time.perf_counter()
    prefill_seconds = min(args.start_second, max_windows)
    for sample in samples:
        for second in range(min(prefill_seconds, sample.total_windows)):
            window_ids, _, _ = _advance_window(sample, second, tokenizer, config)
            sample.history_ids.extend(window_ids)
            sample.history_ids.append(config.rt_pad_token_index)
        print(
            f"[prefill] windows={min(prefill_seconds, sample.total_windows)} "
            f"context_tokens={len(sample.history_ids)}",
            flush=True,
        )

    for second in range(prefill_seconds, max_windows):
        active = [s for s in samples if second < s.total_windows]
        if not active:
            break

        windows = []
        decision_prompts = []
        for sample in active:
            window_ids, blocks, _ = _advance_window(
                sample, second, tokenizer, config
            )
            base = list(sample.history_ids)
            windows.append(
                {"sample": sample, "base": base, "ids": window_ids, "blocks": blocks}
            )
            decision_prompts.append(
                TokensPrompt(
                    prompt_token_ids=base + window_ids,
                    multi_modal_data=sample.mm_data(),
                )
            )

        decisions = llm.generate(
            decision_prompts, decision_params, use_tqdm=False
        )
        body_prompts = []
        body_params = []
        body_jobs = []
        for window, output in zip(windows, decisions):
            decision = list(output.outputs[0].token_ids)
            if len(decision) != 1:
                raise RuntimeError(f"Expected one decision token, got {decision}")
            rate = rates.get(decision[0])
            window["decision"] = decision
            window["rate"] = rate
            if rate is None:
                continue
            body_prompts.append(
                TokensPrompt(
                    prompt_token_ids=window["base"] + window["ids"] + decision,
                    multi_modal_data=window["sample"].mm_data(),
                )
            )
            body_params.append(
                SamplingParams(
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    max_tokens=rate,
                )
            )
            body_jobs.append(window)

        bodies = (
            llm.generate(body_prompts, body_params, use_tqdm=False)
            if body_prompts
            else []
        )
        for window, output in zip(body_jobs, bodies):
            rate = window["rate"]
            body = list(output.outputs[0].token_ids)
            if tokenizer.eos_token_id in body:
                body = body[: body.index(tokenizer.eos_token_id)]
            body = body[:rate]
            window["body"] = body

        for window in windows:
            sample = window["sample"]
            decision = window["decision"]
            rate = window["rate"]
            if rate is None:
                window_tokens = decision
            else:
                body = window.get("body", [])
                window_tokens = (
                    decision
                    + body
                    + [config.rt_fill_token_index] * (rate - len(body))
                    + [tokenizer.eos_token_id]
                )
            sample.history_ids = (
                window["base"] + window["ids"] + window_tokens
            )
            decoded = _format_window(tokenizer, window_tokens, config)
            sample.output_text.append(decoded)
            print(
                f"[output {second:04d}s] blocks={window['blocks']} "
                f"tokens={tokenizer.convert_ids_to_tokens(window_tokens)} "
                f"text={decoded!r}",
                flush=True,
            )
            if args.verbose:
                print(f"[output_ids {second:04d}s] {window_tokens}", flush=True)

    for index, sample in enumerate(samples):
        print(f"[sample {index}] {''.join(sample.output_text)!r}", flush=True)
    inference_seconds = time.perf_counter() - inference_start
    print(
        f"[timing] video={max_windows}s samples={len(samples)} "
        f"inference={inference_seconds:.2f}s "
        f"speed={max_windows / inference_seconds:.2f}x "
        f"total={time.perf_counter() - total_start:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    run(parse_args())
