# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import asyncio
import uuid
from collections.abc import AsyncGenerator

import numpy as np

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.protocol import StreamingInput
from vllm.model_executor.models.aero_realtime_codec import (
    AeroRealtimeCodecForConditionalGeneration,
)
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM

from codec_utils import (
    SAMPLE_RATE,
    load_video_audio,
    preprocess_codec_video,
)

DEFAULT_MODEL = (
    "/sn-post/kckczhang/output/"
    "stage1_2800steps_98kpacking_200926_unfriz/checkpoint-200"
)
DEFAULT_VIDEO = "/sn-post/kckczhang/aero-realtime/assets/demo.mp4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream synchronized codec video and audio through Aero Realtime"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--video-path", default=DEFAULT_VIDEO)
    parser.add_argument("--sample-fps", type=float, default=30.0)
    parser.add_argument("--audio-chunk-ms", type=float, default=80.0)
    parser.add_argument("--ask-second", type=float, default=4.0)
    parser.add_argument("--ask-text", default="What is happening now? ")
    parser.add_argument("--max-duration", type=float, default=None)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


async def iter_chunks(args: argparse.Namespace, codec, audio):
    samples = max(1, round(SAMPLE_RATE * args.audio_chunk_ms / 1000))
    next_frame = 0
    for start in range(0, len(audio), samples):
        t0 = start / SAMPLE_RATE
        if args.max_duration is not None and t0 >= args.max_duration:
            break
        end = min(start + samples, len(audio))
        chunk_audio = audio[start:end]
        if len(chunk_audio) < samples:
            chunk_audio = np.pad(chunk_audio, (0, samples - len(chunk_audio)))
        t1 = end / SAMPLE_RATE
        chunk: dict[str, object] = {"audio": chunk_audio, "timestamp": t0}
        first_frame = next_frame
        while next_frame < len(codec.frame_pts) and codec.frame_pts[next_frame] < t1:
            next_frame += 1
        if next_frame > first_frame:
            video = codec.items(first_frame, next_frame)
            if int(video["video_num_patches"].sum()) > 0:
                chunk["video"] = video
        if args.ask_second is not None and t0 <= args.ask_second < t1:
            chunk["text"] = args.ask_text
        if args.verbose:
            print(
                f"[input] t={t0:.2f}s video={'video' in chunk} "
                f"text={'text' in chunk}"
            )
        yield chunk


async def run(args: argparse.Namespace) -> None:
    codec = preprocess_codec_video(args.video_path, sample_fps=args.sample_fps)
    audio = load_video_audio(args.video_path)
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=args.model,
            enforce_eager=True,
            max_model_len=args.max_model_len,
            max_num_seqs=1,
            gpu_memory_utilization=args.gpu_memory_utilization,
            limit_mm_per_prompt={"video": 1, "audio": 1},
            mm_processor_cache_gb=0,
            enable_mm_embeds=True,
        )
    )
    feedback: asyncio.Queue[list[int]] = asyncio.Queue()

    async def inputs() -> AsyncGenerator[StreamingInput, None]:
        chunks = iter_chunks(args, codec, audio)
        prompts = AeroRealtimeCodecForConditionalGeneration.buffer_realtime_omni(
            chunks, feedback, engine.model_config
        )
        async for prompt in prompts:
            yield StreamingInput(prompt=prompt)

    params = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        output_kind=RequestOutputKind.DELTA,
        skip_clone=True,
    )
    try:
        async for output in engine.generate(
            inputs(), params, f"aero-realtime-codec-{uuid.uuid4()}"
        ):
            if not output.outputs:
                continue
            token_ids = list(output.outputs[0].token_ids)
            if token_ids:
                feedback.put_nowait(token_ids)
            if output.outputs[0].text:
                print(output.outputs[0].text, end="", flush=True)
        print()
    finally:
        engine.shutdown()


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
