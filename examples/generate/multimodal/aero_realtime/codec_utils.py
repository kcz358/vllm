# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

import av
import numpy as np
import torch

from vllm.multimodal.media.audio import load_audio

SAMPLE_RATE = 16000


@dataclass
class CodecVideo:
    patches: torch.Tensor
    positions: torch.Tensor
    frame_ids: list[int]
    frame_pts: list[float]
    frame_patch_counts: list[int]
    source_grid_hw: list[tuple[int, int]]

    def item(self, frame_index: int) -> dict[str, torch.Tensor]:
        return self.items(frame_index, frame_index + 1)

    def items(self, start_frame: int, end_frame: int) -> dict[str, torch.Tensor]:
        start = sum(self.frame_patch_counts[:start_frame])
        counts = self.frame_patch_counts[start_frame:end_frame]
        count = sum(counts)
        positions = self.positions[start : start + count].clone()
        frame_map = {
            frame_id: index
            for index, frame_id in enumerate(self.frame_ids[start_frame:end_frame])
        }
        if positions.numel():
            positions[:, 0] = torch.tensor(
                [frame_map[int(value)] for value in positions[:, 0]]
            )
        return {
            "pixel_values_videos": self.patches[start : start + count],
            "video_patch_positions": positions,
            "video_frame_patch_counts": torch.tensor(counts),
            "video_source_grid_hw": torch.tensor(
                self.source_grid_hw[start_frame:end_frame]
            ),
            "video_frame_pts": torch.tensor(
                self.frame_pts[start_frame:end_frame]
            ),
            "video_num_patches": torch.tensor([count]),
            "video_num_frames": torch.tensor([end_frame - start_frame]),
        }

    def as_vllm_data(self) -> dict[str, torch.Tensor]:
        positions = self.positions.clone()
        frame_map = {frame_id: index for index, frame_id in enumerate(self.frame_ids)}
        positions[:, 0] = torch.tensor(
            [frame_map[int(value)] for value in positions[:, 0]]
        )
        return {
            "pixel_values_videos": self.patches,
            "video_patch_positions": positions,
            "video_frame_patch_counts": torch.tensor(self.frame_patch_counts),
            "video_source_grid_hw": torch.tensor(self.source_grid_hw),
            "video_frame_pts": torch.tensor(self.frame_pts),
            "video_num_patches": torch.tensor([len(self.patches)]),
            "video_num_frames": torch.tensor([len(self.frame_ids)]),
        }


def _video_fps(path: str) -> float:
    with av.open(path) as container:
        return float(container.streams.video[0].average_rate or 24.0)


def preprocess_codec_video(
    path: str,
    *,
    sample_fps: float = 30.0,
    group_size: int = 32,
    images_per_group: int = 2,
) -> CodecVideo:
    from codec_video_prep import run_preinfer_memory

    result = run_preinfer_memory(
        path,
        frame_sampling_mode="fps",
        sample_fps=sample_fps,
        grouping_mode="fixed",
        group_size=group_size,
        images_per_group=images_per_group,
        patch=16,
        block_size=2,
        max_pixels=360448,
        avoid_keyframes=False,
        thread_count=1,
        adaptive_gop=False,
        decode_backend="cv_reader_pixels",
    )
    grid_h, grid_w = (int(value) for value in result.summary["hb_wb"])
    canvases = np.asarray(result.canvases_rgb).transpose(0, 3, 1, 2)
    source_positions = np.asarray(result.src_patch_positions)
    frame_ids = list(
        dict.fromkeys(int(value) for value in result.frame_ids)
    )
    slots = grid_h * grid_w
    by_frame: dict[int, dict[tuple[int, int], np.ndarray]] = {}
    for canvas_index, canvas in enumerate(canvases):
        for slot in range(slots):
            frame_id, source_h, source_w = (
                int(value) for value in source_positions[canvas_index * slots + slot]
            )
            if min(frame_id, source_h, source_w) < 0:
                continue
            canvas_h, canvas_w = divmod(slot, grid_w)
            y0, x0 = canvas_h * 16, canvas_w * 16
            by_frame.setdefault(frame_id, {}).setdefault(
                (source_h, source_w), canvas[:, y0 : y0 + 16, x0 : x0 + 16]
            )

    patches: list[np.ndarray] = []
    positions: list[tuple[int, int, int]] = []
    counts: list[int] = []
    for frame_id in frame_ids:
        frame = by_frame.get(frame_id, {})
        before = len(patches)
        for h in range(0, grid_h, 2):
            for w in range(0, grid_w, 2):
                block = [(h, w), (h, w + 1), (h + 1, w), (h + 1, w + 1)]
                if all(coord in frame for coord in block):
                    for coord in block:
                        patches.append(frame[coord])
                        positions.append((frame_id, *coord))
        counts.append(len(patches) - before)

    fps = float(result.summary.get("fps") or _video_fps(path))
    first = frame_ids[0]
    tensor = torch.from_numpy(np.stack(patches)).to(torch.float32)
    tensor = tensor.unsqueeze(1).expand(-1, 2, -1, -1, -1).contiguous()
    return CodecVideo(
        patches=tensor,
        positions=torch.tensor(positions, dtype=torch.long),
        frame_ids=frame_ids,
        frame_pts=[(frame_id - first) / fps for frame_id in frame_ids],
        frame_patch_counts=counts,
        source_grid_hw=[(grid_h, grid_w)] * len(frame_ids),
    )


def load_video_audio(path: str) -> np.ndarray:
    audio, _ = load_audio(path, sr=SAMPLE_RATE, mono=True)
    return audio.astype(np.float32)
