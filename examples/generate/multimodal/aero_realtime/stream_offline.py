# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import asyncio

from stream_streaming import DEFAULT_MODEL, DEFAULT_VIDEO, run_stream


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline Aero Realtime Stream QA")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--video-path", default=DEFAULT_VIDEO)
    parser.add_argument("--sample-fps", type=float, default=30.0)
    parser.add_argument("--max-duration", type=float, default=None)
    parser.add_argument(
        "--question", default="Describe what happens in the video and what is said."
    )
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(run_stream(parse_args(), offline=True))
