# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional MindIE-SD inter-request reuse for request-mode MiniMax H3 T2VA."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from typing import Any
from uuid import uuid4

import torch
import torch.distributed as dist
from mindiesd.cache_agent.inter_request import (
    CacheStore,
    InterRequestCache,
    LatentState,
    ReuseConfig,
    ReuseQuery,
    StepState,
)
from vllm.logger import init_logger

from .reuse_common import CONDITION_FIELDS, Latents, all_ready, build_reuse_keys, reuse_world
from .time_request import minimax_h3_time_shift_sigmas

logger = init_logger(__name__)
_REUSE_CONTROLS = frozenset({"h3_reuse_namespace", "h3_reuse_bypass", "h3_reuse_force_step", "h3_reuse_request_label"})


class H3Coordinator:
    """Share the decision and logical entry ID. Each rank owns its local snapshots."""

    def __init__(self) -> None:
        self.world = reuse_world()
        self.rank = dist.get_rank() if self.world is not None else 0

    def select(self, local: Any) -> Any:
        if self.world is None:
            return local
        return self.world.broadcast_object(local if self.rank == 0 else None)

    def new_entry_id(self) -> str:
        return self.select(uuid4().hex if self.rank == 0 else None)

    def all_ready(self, local_ready: bool) -> bool:
        return all_ready(local_ready, self.world)

    def agree(self, value: Any) -> bool:
        return self.all_ready(self.select(value) == value)


def _valid_layout(state: StepState | LatentState, context: dict[str, Any]) -> bool:
    t, h, w, a = (context[k] for k in ("latent_t", "latent_h", "latent_w", "audio_t"))
    if isinstance(state, StepState):
        # Intermediate H3 rows are patchified. Final latents are unpacked for the VAEs.
        shapes = {"video": (t * (h // 2) * (w // 2), 96), "audio": (a * 2, 32)}
    else:
        shapes = {"video": (1, 24, t, h, w), "audio": (2, 32, a)}
    return state.tensors.keys() == shapes.keys() and all(
        state.tensors[name].shape == shape and state.tensors[name].dtype == torch.float32
        for name, shape in shapes.items()
    )


class H3MindIE:
    """One cache per H3 worker. The pipeline continues to own the denoising loop."""

    def __init__(self, od_config: Any) -> None:
        # New configurations use cache_config alone. Preserve the original H3 launcher contract.
        settings = od_config.cache_config
        overrides = {}
        if getattr(settings, "h3_mindiesd_reuse", None) is None:
            overrides = json.loads(os.environ.get("H3_CACHE_CONFIG") or "{}")
            if not isinstance(overrides, dict):
                raise ValueError("H3_CACHE_CONFIG must be a JSON object")

        def option(name: str) -> Any:
            key = f"inter_request_{name}"
            return overrides[key] if key in overrides else getattr(settings, key)

        self.debug_steps = getattr(settings, "h3_mindiesd_debug_steps", False) is True
        self.model = (od_config.model, getattr(od_config, "revision", None))
        self.coord = H3Coordinator()
        config = ReuseConfig(
            max_entries=option("max_entries"),
            max_bytes=int(option("max_memory_gb") * 1024**3),
            max_stored_steps=option("max_stored_steps"),
            similarity_threshold=option("clip_threshold"),
            text_encoder_path=option("clip_model_path"),
            min_skip=option("clip_min_skip"),
            max_skip_ratio=option("clip_max_skip_ratio"),
            use_t2i_penalty=False,
            store_resumed_final=False,
        )
        self.semantic_enabled = bool(config.text_encoder_path) and config.similarity_threshold is not None
        self.store = CacheStore(config)
        self.cache = InterRequestCache(self.store, coordinator=self.coord)

    def clear(self) -> None:
        self.cache.clear()

    def close(self) -> None:
        self.cache.close()

    def _query(self, request: Any, context: dict[str, Any]) -> ReuseQuery | None:
        sampling = request.sampling_params
        extra = sampling.extra_args or {}
        namespace = extra.get("h3_reuse_namespace")
        raw = request.prompts[0]
        fields = raw if isinstance(raw, Mapping) else {}
        prompt = raw if isinstance(raw, str) else fields.get("prompt")
        additional = fields.get("additional_information") or {}
        # External encoder outputs can differ for identical prompts. Without a
        # stable identity for that conditioning, neither lookup nor write is safe.
        eligible = (
            isinstance(additional, Mapping)
            and additional.get("encoder_output") is None
            and isinstance(namespace, str)
            and bool(namespace)
            and not request.is_dummy_run()
            and not extra.get("h3_reuse_bypass")
            and context["task"] == "t2va"
            and context["num_outputs"] == 1
            and all(context[name] is None for name in CONDITION_FIELDS)
            and not fields.get("multi_modal_data")
            and getattr(sampling, "lora_request", None) is None
            # Explicit quality profiles keep their own execution policy.
            and getattr(sampling, "quality", None) is None
            and context["cache_dit_spec"] is None
            and isinstance(prompt, str)
            and bool(prompt)
        )
        if not self.coord.all_ready(eligible):
            return None

        try:
            compatibility, key = build_reuse_keys(
                self.model, sampling, context, fields, prompt, controls=_REUSE_CONTROLS
            )
        except (ValueError, TypeError):
            key = compatibility = ""

        # The number of updates is the number of intervals, not the configured sample count.
        sigmas = minimax_h3_time_shift_sigmas(
            num_steps=context["num_steps"], shift_scale=context["video_shift"], base_schedule=context["base_schedule"]
        )
        total = len(sigmas) - 1
        # A client cannot force an unrelated source unless the worker opted into step debugging.
        force = extra.get("h3_reuse_force_step") if self.debug_steps else None
        settings = (namespace, key, force, total, self.semantic_enabled, self.debug_steps)
        if not self.coord.agree(settings) or not key or total <= 0:
            return None

        semantic = self.semantic_enabled and total > 1 and force is None
        keep_steps = semantic or self.debug_steps

        return ReuseQuery(
            namespace=namespace,
            compatibility_key=compatibility,
            exact_key=key,
            request_id=request.request_id,
            num_inference_steps=context["num_steps"],
            num_denoise_steps=total,
            supports_step_resume=keep_steps,
            allow_semantic=semantic,
            record_steps=keep_steps,
            prompt=prompt if semantic else None,
            force_step=force,
        )

    def diffuse(
        self,
        request: Any,
        context: dict[str, Any],
        device: torch.device,
        diffuse: Callable[..., Latents],
        kwargs: dict[str, Any],
    ) -> Latents:
        query = self._query(request, context)
        if query is None:
            return diffuse(**kwargs)

        with self.cache.begin(query, device=device, validate=lambda state: _valid_layout(state, context)) as run:
            if run.final is not None:
                return run.final.tensors["video"], run.final.tensors["audio"]

            def on_step(step: int, video: torch.Tensor, audio: torch.Tensor) -> None:
                if run.recording:
                    run.save_step(StepState(step, {"video": video, "audio": audio}))

            video, audio = diffuse(**kwargs, mindie_run=run, mindie_on_step=on_step)
            saved = run.recorded_steps
            published = run.commit(LatentState({"video": video, "audio": audio}))
            # This check detects divergent commits after publication. It is not an atomic commit.
            if not self.coord.agree((published, saved)):
                if published is not None:
                    self.store.remove(published)
                logger.warning("Discarded an inconsistent H3 cache entry across ranks")
            return video, audio
