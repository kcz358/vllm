# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import argparse
import asyncio
import uuid
from collections.abc import AsyncGenerator

import av
import numpy as np

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.protocol import StreamingInput
from vllm.model_executor.models.aero_realtime import (
    AeroRealtimeForConditionalGeneration,
)
from vllm.multimodal.media.audio import load_audio
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM

SAMPLE_RATE = 16000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream synchronized video and audio through Aero Realtime."
    )
    parser.add_argument(
        "--model",
        default="/sn-post/kckczhang/checkpoints/aero-realtime-4B",
    )
    parser.add_argument(
        "--video-path",
        default="/sn-post/kckczhang/aero-realtime/assets/demo.mp4",
    )
    parser.add_argument("--audio-chunk-ms", type=float, default=80.0)
    parser.add_argument("--ask-second", type=float, default=4.0)
    parser.add_argument("--ask-text", default="What is happening now? ")
    parser.add_argument("--video-max-frames", type=int, default=64)
    parser.add_argument("--max-duration", type=float, default=None)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def _metadata_value(metadata, name: str, default=None):
    if isinstance(metadata, dict):
        return metadata.get(name, default)
    return getattr(metadata, name, default)


def _slice_video_metadata(metadata, frame_idx: int) -> dict[str, object]:
    frame_indices = list(_metadata_value(metadata, "frames_indices", []))
    source_idx = (
        frame_indices[frame_idx] if frame_idx < len(frame_indices) else frame_idx
    )
    fps = float(_metadata_value(metadata, "fps", 1.0) or 1.0)
    return {
        "fps": fps,
        "duration": 1.0 / fps,
        "total_num_frames": 2,
        "frames_indices": [source_idx, source_idx],
        "video_backend": _metadata_value(metadata, "video_backend", "decord"),
    }


def _frame_time(metadata, frame_idx: int, sample_fps: float) -> float:
    frame_indices = list(_metadata_value(metadata, "frames_indices", []))
    if frame_idx < len(frame_indices):
        fps = float(_metadata_value(metadata, "fps", sample_fps) or sample_fps)
        return float(frame_indices[frame_idx]) / fps
    return frame_idx / sample_fps


def load_sample(video_path: str, max_frames: int):
    container = av.open(video_path)
    stream = container.streams.video[0]
    source_fps = float(stream.average_rate or 24.0)
    step = max(1, round(source_fps))
    frames = []
    frame_indices = []
    for frame_idx, frame in enumerate(container.decode(stream)):
        if frame_idx % step != 0:
            continue
        frames.append(frame.to_ndarray(format="rgb24"))
        frame_indices.append(frame_idx)
        if len(frames) >= max_frames:
            break
    container.close()
    sample_fps = 1.0
    metadata = {
        "fps": source_fps,
        "duration": len(frames) / sample_fps,
        "total_num_frames": int(stream.frames or len(frames)),
        "frames_indices": frame_indices,
        "video_backend": "pyav",
    }
    audio, _ = load_audio(video_path, sr=SAMPLE_RATE, mono=True)
    return np.asarray(frames), metadata, sample_fps, audio.astype(np.float32)


async def iter_chunks(args, frames, metadata, sample_fps, audio):
    samples_per_chunk = max(1, round(SAMPLE_RATE * args.audio_chunk_ms / 1000))
    frame_times = [
        _frame_time(metadata, frame_idx, sample_fps)
        for frame_idx in range(len(frames))
    ]
    next_frame = 0
    for start in range(0, len(audio), samples_per_chunk):
        if args.max_duration is not None and start / SAMPLE_RATE >= args.max_duration:
            break
        end = min(start + samples_per_chunk, len(audio))
        audio_chunk = audio[start:end]
        if len(audio_chunk) < samples_per_chunk:
            audio_chunk = np.pad(
                audio_chunk, (0, samples_per_chunk - len(audio_chunk))
            )
        t0 = start / SAMPLE_RATE
        t1 = end / SAMPLE_RATE
        chunk: dict[str, object] = {"audio": audio_chunk, "timestamp": t0}
        if next_frame < len(frames) and frame_times[next_frame] < t1:
            frame_pair = np.repeat(
                frames[next_frame : next_frame + 1], 2, axis=0
            )
            chunk["video"] = (
                frame_pair,
                _slice_video_metadata(metadata, next_frame),
            )
            chunk["mm_processor_kwargs"] = {
                "fps": sample_fps,
                "do_sample_frames": False,
            }
            next_frame += 1
        if args.ask_second is not None and t0 <= args.ask_second < t1:
            chunk["text"] = args.ask_text
        if args.verbose:
            print(
                f"[input] t={t0:.2f}s video={'video' in chunk} "
                f"text={'text' in chunk}"
            )
        yield chunk


async def run(args: argparse.Namespace) -> None:
    frames, metadata, sample_fps, audio = load_sample(
        args.video_path, args.video_max_frames
    )
    engine_args = AsyncEngineArgs(
        model=args.model,
        enforce_eager=True,
        max_model_len=args.max_model_len,
        max_num_seqs=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        limit_mm_per_prompt={"video": 1, "audio": 1},
        mm_processor_cache_gb=0,
    )
    engine = AsyncLLM.from_engine_args(engine_args)
    input_stream: asyncio.Queue[list[int]] = asyncio.Queue()

    async def streaming_inputs() -> AsyncGenerator[StreamingInput, None]:
        chunks = iter_chunks(args, frames, metadata, sample_fps, audio)
        prompts = AeroRealtimeForConditionalGeneration.buffer_realtime_omni(
            chunks, input_stream, engine.model_config
        )
        async for prompt in prompts:
            yield StreamingInput(prompt=prompt)

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        output_kind=RequestOutputKind.DELTA,
        skip_clone=True,
    )
    request_id = f"aero-realtime-{uuid.uuid4()}"
    try:
        async for output in engine.generate(
            streaming_inputs(), sampling_params, request_id
        ):
            if not output.outputs:
                continue
            token_ids = list(output.outputs[0].token_ids)
            if token_ids:
                input_stream.put_nowait(token_ids)
            text = output.outputs[0].text
            if text:
                print(text, end="", flush=True)
        print()
    finally:
        engine.shutdown()


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
