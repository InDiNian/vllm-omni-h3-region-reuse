# SPDX-License-Identifier: Apache-2.0
"""Validate the regional window and merge background rows after each Euler update."""

from __future__ import annotations

import hashlib
import io
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def _load_masks(request, grid):
    filename = request.get("mask_file")
    if not isinstance(filename, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.npz", filename):
        raise ValueError("mask_file must be a .npz basename")
    root = Path(os.environ["H3_STAGE2_MASK_DIR"]).resolve(strict=True)
    path = (root / filename).resolve(strict=True)
    if path.parent != root:
        raise ValueError("mask_file outside H3_STAGE2_MASK_DIR")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != request.get("mask_sha256"):
        raise ValueError("wrong Stage-2 mask SHA256")
    with np.load(io.BytesIO(data), allow_pickle=False) as masks:
        edit = masks["edit"]
        visible = masks["visible"]
        frame_hash = str(masks["frame_sha256"].item())
        shape = tuple(masks["grid_shape"].tolist())
    if shape != grid:
        raise ValueError(f"mask grid must equal T,H,W {grid}")
    if not re.fullmatch(r"[0-9a-f]{64}", frame_hash):
        raise ValueError("invalid source frame digest")
    return edit, visible


def _validate_masks(edit, visible, grid):
    if edit.shape != grid or visible.shape != grid or edit.dtype != bool or visible.dtype != bool:
        raise ValueError(f"edit and visible must be bool arrays shaped {grid}")
    if not edit.any() or (edit & ~visible).any():
        raise ValueError("mask needs a non-empty edit region contained within visible")
    return torch.from_numpy(edit.reshape(-1)), torch.from_numpy(visible.reshape(-1))


class Stage2Window:
    """Use B on the edit rows, A on their complement, for steps [k1, end)."""

    def __init__(self, call, request, source, device, masks=None):
        if not isinstance(request, dict):
            raise ValueError("h3_stage2 must be an object")
        allowed = {"window", "source_request_id", "mask_file", "mask_sha256"}
        if unexpected := request.keys() - allowed:
            raise ValueError(f"Unknown Stage-2 options {sorted(unexpected)}")
        if call.decision != "semantic" or call.restored is None or source is None:
            raise ValueError("Stage-2 requires a usable Stage-1 semantic hit")
        if not request.get("source_request_id") or request["source_request_id"] != source.request_id:
            raise ValueError(f"mask expected source {request.get('source_request_id')!r}, got {source.request_id!r}")
        self.k1 = call.skipped_steps
        length = request.get("window")
        if type(length) is not int or length < 1 or self.k1 < 1:
            raise ValueError("window and K1 must be positive interval counts")
        self.end = self.k1 + length
        if self.end >= call.total_steps:
            raise ValueError("Stage 2 needs at least one final full step")
        if self.end > len(source.steps):
            raise ValueError(f"source stores {len(source.steps)} intervals; window ends at {self.end}")
        _, _, t, h, w = call.video_shape
        grid = (t, h // 2, w // 2)
        if masks is None:
            masks = _load_masks(request, grid)
        edit, visible = _validate_masks(*masks, grid)
        # Stage 1 already restored steps[k1 - 1]. After the next Euler step
        # we must pair B with steps[k1], not the state we resumed from.
        self.source_rows = [video for video, _ in source.steps[self.k1 : self.end]]
        if any(
            v.device.type != "cpu" or v.dtype != torch.float32 or v.shape != (edit.numel(), 96)
            for v in self.source_rows
        ):
            raise ValueError("invalid cached CPU video trajectory for this mask")
        self.visible = visible.nonzero().flatten().to(device)
        self.background_cpu = (~edit).nonzero().flatten()
        self.background = self.background_cpu.to(device)

    def active(self, step: int) -> bool:
        return self.k1 <= step < self.end

    def merge(self, step: int, video: torch.Tensor) -> torch.Tensor:
        """Replace background on B's freshly updated video. Audio stays with B."""
        if self.background_cpu.numel():
            source = self.source_rows[step - self.k1]
            rows = source.index_select(0, self.background_cpu).to(video.device)
            video.index_copy_(0, self.background, rows)
        return video


def prepare_window(call, request, source, device, world, *, masks=None) -> Stage2Window:
    """Coordinate local setup failures before any rank starts model collectives."""
    window = None
    error = None
    try:
        window = Stage2Window(call, request, source, device, masks)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    if world is not None:
        signature = None
        if window is not None:
            signature = (source.request_id, window.k1, window.end, request.get("mask_sha256"))
        signatures = [None] * dist.get_world_size(world.cpu_group)
        dist.all_gather_object(signatures, (signature, error), group=world.cpu_group)
        if any(item != signatures[0] for item in signatures):
            raise RuntimeError(f"Stage-2 ranks disagree about source, mask, or window: {signatures}")
    if window is None:
        raise ValueError(f"Stage-2 setup failed: {error}")
    return window
