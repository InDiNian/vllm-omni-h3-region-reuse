# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniMax H3 request identity, AV types and rank coordination shared by reuse paths."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from typing import Any

import torch
import torch.distributed as dist

from vllm_omni.diffusion.distributed.parallel_state import get_world_group

H3_REUSE_BACKENDS = ("inter_request+cache_dit", "cache_dit+inter_request")
Latents = tuple[torch.Tensor, torch.Tensor]
_CONTEXT_FIELDS = (
    "task",
    "height",
    "width",
    "num_frames",
    "latent_t",
    "latent_h",
    "latent_w",
    "audio_t",
    "seed",
    "num_steps",
    "video_shift",
    "audio_shift",
    "base_schedule",
    "pad_seq_len",
    "preencode_mp4",
    "preencode_batch_frames",
    "video_codec_options",
)
CONDITION_FIELDS = (
    "visual_condition",
    "audio_condition",
    "ref_blocks",
    "locked_audio_rows",
    "video_edit_clean_rows",
    "audio_edit_clean_rows",
    "continuation",
)


def _digest(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def build_reuse_keys(
    model: tuple[str, str | None],
    sampling: Any,
    context: Mapping[str, Any],
    fields: Mapping[str, Any],
    prompt: str,
    *,
    controls: frozenset[str] = frozenset({"h3_reuse_namespace"}),
) -> tuple[str, str]:
    """Keep the same model, schedule and layout for a resume. Exact hits also require the prompt."""
    extra = sampling.extra_args or {}
    compatibility = _digest(
        {
            "model": model,
            "denoise": {name: context[name] for name in _CONTEXT_FIELDS},
            "fps": getattr(sampling, "fps", None),
            "frame_rate": getattr(sampling, "frame_rate", None),
            "negative_prompt": fields.get("negative_prompt", getattr(sampling, "negative_prompt", None)),
            "extra": {name: value for name, value in extra.items() if name not in controls},
        }
    )
    return compatibility, _digest((compatibility, prompt))


def reuse_world() -> Any | None:
    return get_world_group() if dist.is_initialized() and dist.get_world_size() > 1 else None


def all_ready(local_ready: bool, world: Any | None) -> bool:
    if world is None:
        return local_ready
    flag = torch.tensor(int(local_ready), dtype=torch.int32, device="cpu")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=world.cpu_group)
    return bool(flag.item())


def mindiesd_reuse_enabled(od_config: Any) -> bool:
    """Select exactly one cross-request owner before importing optional MindIE-SD."""
    enabled = getattr(getattr(od_config, "cache_config", None), "h3_mindiesd_reuse", None)
    if enabled is None:
        enabled = os.environ.get("H3_MINDIE_STAGE1") == "1"
    if not isinstance(enabled, bool):
        raise ValueError("h3_mindiesd_reuse must be a boolean")
    if not enabled:
        return False
    if getattr(od_config, "step_execution", False) or getattr(od_config, "streaming_output", False):
        raise ValueError("H3 MindIE-SD reuse requires request mode without step execution or streaming")
    backend = od_config.cache_backend
    if backend in ("inter_request", *H3_REUSE_BACKENDS):
        raise ValueError("H3 MindIE-SD and the existing inter_request cache cannot own the same request")
    if backend not in (None, "", "none"):
        raise ValueError(f"H3 MindIE-SD reuse does not yet support combining with cache backend {backend!r}")
    return True
