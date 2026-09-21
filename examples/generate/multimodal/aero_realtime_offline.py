# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
This example shows how to run offline inference with the Aero Realtime
video+audio language model.

Aero Realtime pairs video frames with the audio track of the same clip. The
prompt contains a single video placeholder; when audio is supplied through
``multi_modal_data`` the processor expands it into per-chunk
``<timestamp><|vision_start|><|video_pad|>...<|vision_end|><|audio_start|>
<|audio_pad|>...<|audio_end|>`` envelopes, syncing the audio track to the video
timeline.
"""

import argparse
import asyncio
import uuid
from collections.abc import AsyncGenerator
from typing import get_args

import numpy as np

from vllm import LLM
from vllm.assets.video import VideoAsset, VideoAssetName
from vllm.engine.protocol import StreamingInput
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.model_executor.models.aero_realtime import (
    AeroRealtimeForConditionalGeneration,
)
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.utils.argparse_utils import FlexibleArgumentParser

from aero_realtime_streaming import iter_chunks, load_sample

DEFAULT_MODEL = "/sn-post/kckczhang/checkpoints/aero-realtime-4B"
DEFAULT_VIDEO_PATH = "/sn-post/kckczhang/aero-realtime/assets/demo.mp4"

VIDEO_PLACEHOLDER = "<|vision_start|><|video_pad|><|vision_end|>"
AUDIO_PLACEHOLDER = "<|audio_pad|>"


def parse_args():
    parser = FlexibleArgumentParser(
        description="Demo on using vLLM for offline inference with the "
        "Aero Realtime video+audio language model"
    )
    parser.add_argument(
        "--mode",
        choices=("direct", "training-aligned"),
        default="direct",
        help="Use ordinary generation or the silent QA tail used in training.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Model ID or local path.",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        choices=get_args(VideoAssetName),
        help="Name of the built-in video asset to watch and listen to.",
    )
    parser.add_argument(
        "--video-path",
        type=str,
        default=DEFAULT_VIDEO_PATH,
        help="Local video file. Ignored when --video is set.",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=16,
        help="Number of frames to sample from the video.",
    )
    parser.add_argument(
        "--question",
        type=str,
        default="Describe what happens in the video and what is said.",
        help="Instruction to send together with the video and audio.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64,
        help="Maximum number of tokens to generate.",
    )
    return parser.parse_args()


def load_inputs(args):
    if args.video is not None:
        asset = VideoAsset(name=args.video, num_frames=args.num_frames)
        frames = asset.np_ndarrays
        metadata = asset.metadata
        audio = asset.get_audio(sampling_rate=16000)
        fps = metadata["fps"]
    else:
        frames, metadata, fps, audio = load_sample(
            args.video_path, args.num_frames
        )
    return frames, metadata, fps, audio


def run_direct(args, frames, metadata, fps, audio):

    prompt = (
        "<|im_start|>system\n"
        "You are a helpful assistant<|im_end|>\n"
        "<|im_start|>user\n"
        f"{VIDEO_PLACEHOLDER}{AUDIO_PLACEHOLDER}"
        f"{args.question}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    llm = LLM(
        model=args.model,
        max_model_len=8192,
        max_num_seqs=2,
        limit_mm_per_prompt={"video": 1, "audio": 1},
        enforce_eager=True,
    )

    sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    outputs = llm.generate(
        {
            "prompt": prompt,
            "multi_modal_data": {"video": (frames, metadata), "audio": audio},
            "mm_processor_kwargs": {
                "fps": fps,
                "do_sample_frames": False,
            },
        },
        sampling_params=sampling_params,
    )

    for o in outputs:
        print(o.outputs[0].text)


async def run_training_aligned(args, frames, metadata, fps, audio):
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=args.model,
            enforce_eager=True,
            max_model_len=8192,
            max_num_seqs=1,
            limit_mm_per_prompt={"video": 1, "audio": 1},
            mm_processor_cache_gb=0,
        )
    )
    feedback: asyncio.Queue[list[int]] = asyncio.Queue()
    media_chunks = (len(audio) + 1279) // 1280

    stream_args = argparse.Namespace(
        audio_chunk_ms=80.0,
        max_duration=None,
        ask_second=None,
        ask_text="",
        verbose=False,
    )

    async def chunks():
        async for chunk in iter_chunks(
            stream_args, frames, metadata, fps, audio
        ):
            chunk["force_rt_pad"] = True
            yield chunk
        silence = np.zeros(1280, dtype=np.float32)
        for index in range(args.max_tokens):
            yield {
                "audio": silence,
                "text": args.question if index == 0 else "",
                "force_rt_pad": index == 0,
            }

    async def inputs() -> AsyncGenerator[StreamingInput, None]:
        prompts = AeroRealtimeForConditionalGeneration.buffer_realtime_omni(
            chunks(), feedback, engine.model_config
        )
        async for prompt in prompts:
            yield StreamingInput(prompt=prompt)

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        output_kind=RequestOutputKind.DELTA,
        skip_clone=True,
    )
    try:
        output_index = 0
        async for output in engine.generate(
            inputs(), sampling_params, f"aero-offline-{uuid.uuid4()}"
        ):
            if not output.outputs:
                continue
            token_ids = list(output.outputs[0].token_ids)
            if token_ids:
                feedback.put_nowait(token_ids)
            if output_index >= media_chunks and output.outputs[0].text:
                print(output.outputs[0].text, end="", flush=True)
            output_index += 1
        print()
    finally:
        engine.shutdown()


def main(args):
    frames, metadata, fps, audio = load_inputs(args)
    if args.mode == "direct":
        run_direct(args, frames, metadata, fps, audio)
    else:
        asyncio.run(run_training_aligned(args, frames, metadata, fps, audio))


if __name__ == "__main__":
    args = parse_args()
    main(args)
