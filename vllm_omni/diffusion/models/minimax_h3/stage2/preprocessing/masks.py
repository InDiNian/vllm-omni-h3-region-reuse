# SPDX-License-Identifier: Apache-2.0
"""Generate H3 edit and visible grids from a pair of prompts and the source MP4."""

import itertools
import os
from io import BytesIO
from pathlib import Path

import numpy as np

from .prompts import PromptDiffer
from .segmentation import MAX_SIDE, GroundedSam


def _decode(video):
    import av

    frames = []
    with av.open(BytesIO(video), format="mp4") as container:
        if not container.streams.video:
            raise ValueError("expected an H3 video stream")
        stream = container.streams.video[0]
        width, height = stream.codec_context.width, stream.codec_context.height
        if min(width, height) <= 0 or width % 32 or height % 32:
            raise ValueError("H3 frame dimensions must be positive multiples of 32")
        ratio = min(1.0, MAX_SIDE / max(width, height))
        size = tuple(max(2, round(n * ratio)) for n in (width, height))
        for frame in container.decode(video=0):
            if (frame.width, frame.height) != (width, height):
                raise ValueError("H3 source frame dimensions changed")
            frames.append(
                frame.reformat(width=size[0], height=size[1], format="rgb24", interpolation="BICUBIC").to_image()
            )
        if stream.frames and len(frames) != stream.frames:
            raise ValueError("incomplete source video")
    return frames, (width, height)


def _temporal_groups(count):
    if count % 17 != 5:
        raise ValueError(f"expected H3 17n+5 decoded frames, got {count}")
    spans = [1, 4, 4, 4, 4] * (count // 17) + [1, 4]
    ends = list(itertools.accumulate(spans, initial=0))
    return [range(start, end) for start, end in itertools.pairwise(ends)]


def _project(model, phrases, frames, groups, size):
    from PIL import Image

    width, height = size
    base = np.zeros((len(groups), height // 32, width // 32), dtype=bool)
    # Try the middle frame first. Only retry missed detections within the same temporal group.
    candidates = [sorted(group, key=lambda i: abs(2 * i - group.start - group.stop + 1)) for group in groups]
    for phrase in phrases:
        missing = set(range(len(groups)))
        for offset in range(max(map(len, groups))):
            pending = [i for i in sorted(missing) if offset < len(candidates[i])]
            for start in range(0, len(pending), 2):
                batch = pending[start : start + 2]
                images = [frames[candidates[i][offset]] for i in batch]
                for i, mask in zip(batch, model.segment(images, phrase), strict=True):
                    if mask is None:
                        continue
                    pixels = np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST))
                    base[i] |= pixels.reshape(height // 32, 32, width // 32, 32).any(axis=(1, 3))
                    missing.remove(i)
        if missing:
            raise ValueError(f"incomplete segmentation for {phrase!r} in H3 groups {sorted(missing)}")
    return base


def _dilate(rows, radius):
    _, h, w = rows.shape
    padded = np.pad(rows, ((0, 0), (radius, radius), (radius, radius)))
    result = rows.copy()
    for y in range(2 * radius + 1):
        for x in range(2 * radius + 1):
            result |= padded[:, y : y + h, x : x + w]
    return result


def generate_masks(
    source_prompt: str, target_prompt: str, video: bytes, *, multi_object: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean [time, height/32, width/32] edit and visible masks for one source MP4."""
    if not source_prompt.strip() or not target_prompt.strip() or source_prompt == target_prompt:
        raise ValueError("expected two different nonempty prompts")
    if not os.environ.get("H3_STAGE2_MODELS"):
        raise ValueError("set H3_STAGE2_MODELS to a local directory containing llm, dino and sam")
    root = Path(os.environ["H3_STAGE2_MODELS"]).expanduser()
    for name in ("llm", "dino", "sam"):
        if not (root / name / "config.json").is_file():
            raise FileNotFoundError(f"missing model config in {root / name}")
    device = os.environ.get("H3_STAGE2_DEVICE", "cpu")
    if device not in ("cpu", "npu"):
        raise ValueError("H3_STAGE2_DEVICE must be cpu or npu")
    import torch

    if device == "npu":
        import torch_npu  # noqa: F401

        if not torch.npu.is_available():
            raise RuntimeError("H3_STAGE2_DEVICE requested an unavailable NPU")

    frames, size = _decode(video)
    groups = _temporal_groups(len(frames))
    with torch.inference_mode():
        phrases = PromptDiffer(root / "llm", device).objects(source_prompt, target_prompt, multi_object)
        base = _project(GroundedSam(root, device), phrases, frames, groups, size)
    edit = _dilate(base, 1)
    return edit, _dilate(edit, 3)
