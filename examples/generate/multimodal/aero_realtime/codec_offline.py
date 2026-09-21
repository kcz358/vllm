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

from codec_streaming import iter_chunks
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
        description="Training-aligned offline Aero Realtime Codec generation"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--video-path", default=DEFAULT_VIDEO)
    parser.add_argument("--sample-fps", type=float, default=30.0)
    parser.add_argument("--audio-chunk-ms", type=float, default=80.0)
    parser.add_argument(
        "--question",
        default="Describe what happens in the video and what is said. ",
    )
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    return parser.parse_args()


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
    stream_args = argparse.Namespace(
        audio_chunk_ms=args.audio_chunk_ms,
        max_duration=None,
        ask_second=None,
        ask_text="",
        verbose=False,
    )
    samples_per_chunk = round(SAMPLE_RATE * args.audio_chunk_ms / 1000)
    media_chunks = (len(audio) + samples_per_chunk - 1) // samples_per_chunk

    async def chunks():
        async for chunk in iter_chunks(stream_args, codec, audio):
            chunk["force_rt_pad"] = True
            yield chunk
        silence = np.zeros(samples_per_chunk, dtype=np.float32)
        for index in range(args.max_tokens):
            yield {
                "audio": silence,
                "text": args.question if index == 0 else "",
                "force_rt_pad": index == 0,
            }

    async def inputs() -> AsyncGenerator[StreamingInput, None]:
        prompts = AeroRealtimeCodecForConditionalGeneration.buffer_realtime_omni(
            chunks(), feedback, engine.model_config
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
        output_index = 0
        async for output in engine.generate(
            inputs(), params, f"aero-codec-offline-{uuid.uuid4()}"
        ):
            if not output.outputs:
                continue
            token_ids = list(output.outputs[0].token_ids)
            if token_ids:
                feedback.put_nowait(token_ids)
            if output_index >= media_chunks:
                text = output.outputs[0].text
                if text:
                    print(text, end="", flush=True)
                elif token_ids:
                    print(
                        engine.tokenizer.decode(
                            token_ids, skip_special_tokens=False
                        ),
                        end="",
                        flush=True,
                    )
            output_index += 1
        print()
    finally:
        engine.shutdown()


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
