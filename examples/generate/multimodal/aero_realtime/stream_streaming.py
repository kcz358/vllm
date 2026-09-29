# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import asyncio
import json
import math
import subprocess
import tempfile
import uuid

import numpy as np
import torch

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.inputs import TokensPrompt
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM

from codec_utils import SAMPLE_RATE, load_video_audio, preprocess_codec_video

DEFAULT_MODEL = (
    "/sn-post/kckczhang/output/"
    "aero_realtime_stream_qwen3_vl_friz/checkpoint-250"
)
DEFAULT_VIDEO = "/sn-post/kckczhang/aero-realtime/assets/demo.mp4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Streaming Aero Realtime Stream QA")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--video-path", default=DEFAULT_VIDEO)
    parser.add_argument("--sample-fps", type=float, default=30.0)
    parser.add_argument("--max-duration", type=float, default=None)
    parser.add_argument("--ask-second", type=int, default=4)
    parser.add_argument("--question", default="What is happening now?")
    parser.add_argument("--messages-json", default=None)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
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


async def run_stream(args: argparse.Namespace, *, offline: bool = False) -> None:
    scheduled_text: dict[int, list[str]] = {}
    if args.messages_json:
        with open(args.messages_json, encoding="utf-8") as file:
            messages = json.load(file)
        for message in messages:
            if message.get("role") != "user" or message.get("time") is None:
                continue
            parts = [
                item["text"]
                for item in message.get("content", [])
                if item.get("type") == "text" and item.get("text")
            ]
            if parts:
                scheduled_text.setdefault(max(0, int(message["time"])), []).extend(
                    parts
                )
    codec = _prepare_video(
        args.video_path, sample_fps=args.sample_fps,
        max_duration=args.max_duration,
    )
    audio = load_video_audio(args.video_path)
    if args.max_duration is not None:
        audio = audio[: round(args.max_duration * SAMPLE_RATE)]
    n_windows = math.ceil(len(audio) / SAMPLE_RATE)
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=args.model,
            enforce_eager=True,
            max_model_len=args.max_model_len,
            max_num_seqs=1,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size,
            limit_mm_per_prompt={"video": 128, "audio": 128},
            mm_processor_cache_gb=0,
            enable_mm_embeds=True,
        )
    )
    tokenizer = engine.tokenizer
    config = engine.model_config.hf_config
    decision_params = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        allowed_token_ids=[
            config.rt_pad_token_index,
            config.rt_13hz_token_index,
            config.rt_25hz_token_index,
        ],
        output_kind=RequestOutputKind.DELTA,
        skip_clone=True,
    )

    try:
        frame_cursor = 0
        history_ids: list[int] = []
        history_video: list[dict] = []
        history_audio: list[np.ndarray] = []
        total = n_windows
        for second in range(total):
            first = frame_cursor
            while (
                frame_cursor < len(codec.frame_pts)
                and codec.frame_pts[frame_cursor] < second + 1
            ):
                frame_cursor += 1
            video = codec.items(first, frame_cursor) if frame_cursor > first else None
            blocks = (
                int(video["video_num_patches"].sum()) // config.codec_block_size**2
                if video is not None
                else 0
            )
            if not blocks:
                video = None
            segment = audio[second * SAMPLE_RATE : (second + 1) * SAMPLE_RATE]
            text = ""
            if args.messages_json:
                text = " ".join(scheduled_text.get(second, []))
            elif offline and second == 0:
                text = args.question
            elif not offline and second == args.ask_second:
                text = args.question
            window_ids = _window_prompt(tokenizer, blocks, True, text)
            history_ids.extend(window_ids)
            history_audio.append(segment)
            if video is not None:
                history_video.append(video)
            mm_data: dict[str, object] = {"audio": history_audio}
            if history_video:
                video_data = {
                    key: torch.cat([item[key] for item in history_video])
                    for key in history_video[0]
                }
                video_data["video_num_patches"] = torch.tensor(
                    [int(item["video_num_patches"].sum()) for item in history_video]
                )
                video_data["video_num_frames"] = torch.tensor(
                    [int(item["video_num_frames"].sum()) for item in history_video]
                )
                mm_data["video"] = video_data
            prompt = TokensPrompt(
                prompt_token_ids=history_ids.copy(), multi_modal_data=mm_data
            )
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
                f"[input {second:04d}s] "
                f"audio_samples={len(segment)} "
                f"video_frames={frame_cursor - first} "
                f"video_blocks={blocks} "
                f"context_tokens={len(history_ids)} "
                f"window={' '.join(input_parts)}",
                flush=True,
            )
            decision: list[int] = []
            async for output in engine.generate(
                prompt, decision_params, f"aero-stream-decision-{uuid.uuid4()}"
            ):
                if output.outputs:
                    decision.extend(output.outputs[0].token_ids)
            window_tokens = decision
            rate = {
                config.rt_13hz_token_index: 13,
                config.rt_25hz_token_index: 25,
            }.get(decision[0])
            if rate is not None:
                body: list[int] = []
                body_prompt = TokensPrompt(
                    prompt_token_ids=history_ids + decision,
                    multi_modal_data=mm_data,
                )
                body_params = SamplingParams(
                    temperature=0.0,
                    max_tokens=rate + 1,
                    output_kind=RequestOutputKind.DELTA,
                    skip_clone=True,
                )
                async for output in engine.generate(
                    body_prompt,
                    body_params,
                    f"aero-stream-text-{uuid.uuid4()}",
                ):
                    if output.outputs:
                        body.extend(output.outputs[0].token_ids)
                if tokenizer.eos_token_id in body:
                    body = body[: body.index(tokenizer.eos_token_id)]
                body = body[:rate]
                window_tokens += body
                window_tokens += [config.rt_fill_token_index] * (rate - len(body))
                window_tokens.append(tokenizer.eos_token_id)
            decoded_text = _format_window(tokenizer, window_tokens, config)
            token_names = tokenizer.convert_ids_to_tokens(window_tokens)
            print(
                f"[output {second:04d}s] tokens={token_names} "
                f"text={decoded_text!r}",
                flush=True,
            )
            if args.verbose:
                print(f"[output_ids {second:04d}s] {window_tokens}", flush=True)
            history_ids.extend(window_tokens)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    asyncio.run(run_stream(parse_args()))
