# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Bounded request-mode T2VA reuse of MiniMax H3's paired latents."""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.parallel_state import get_world_group

from .stage2.preprocessing import AutoMask
from .stage2.window import Stage2Window, prepare_window

logger = init_logger(__name__)

H3_REUSE_BACKENDS = ("inter_request+cache_dit", "cache_dit+inter_request")
Latents = tuple[torch.Tensor, torch.Tensor]
_CONTROL_KEYS = {"h3_reuse_namespace", "h3_stage2", "h3_stage2_auto"}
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
_CONDITION_FIELDS = (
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


def _bytes(pair: Latents) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in pair)


def _cpu_copy(pair: Latents) -> Latents:
    video, audio = pair
    return video.detach().to("cpu", copy=True), audio.detach().to("cpu", copy=True)


def _world() -> Any | None:
    return get_world_group() if dist.is_initialized() and dist.get_world_size() > 1 else None


def _all_ready(local_ready: bool, world: Any | None) -> bool:
    if world is None:
        return local_ready
    flag = torch.tensor(int(local_ready), dtype=torch.int32, device="cpu")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=world.cpu_group)
    return bool(flag.item())


@dataclass
class _Entry:
    compatibility: str
    request_id: str
    embedding: torch.Tensor | None
    final: Latents
    steps: list[Latents]
    nbytes: int
    visual: tuple[str, bytes] | None = None


@dataclass
class H3ReuseCall:
    request_id: str
    total_steps: int
    video_shape: tuple[int, ...]
    audio_t: int
    decision: str = "bypass"
    reason: str | None = None
    compatibility: str | None = None
    key: str | None = None
    embedding: torch.Tensor | None = None
    restored: Latents | None = None
    source_request_id: str | None = None
    auto_prompt: str | None = None
    masked_edit: bool = False
    stage2: Stage2Window | None = None
    skipped_steps: int = 0
    steps: list[Latents] = field(default_factory=list)
    step_bytes: int = 0
    capture_stopped: bool = False

    @property
    def can_store(self) -> bool:
        return not self.masked_edit and self.key is not None and self.decision in ("miss", "semantic", "fallback")


class MiniMaxH3ReuseCache:
    """Rank 0 picks a source; each rank retains and restores its own AV pair."""

    def __init__(self, config: Any, *, model: str, revision: str | None) -> None:
        self._model = (model, revision)
        self._clip_path = config.inter_request_clip_model_path
        self._threshold = float(config.inter_request_clip_threshold)
        self._min_skip = int(config.inter_request_clip_min_skip)
        self._skip_ratio = float(config.inter_request_clip_max_skip_ratio)
        self._max_steps = int(config.inter_request_max_stored_steps)
        self._max_entries = int(config.inter_request_max_entries)
        self._max_bytes = int(config.inter_request_max_memory_gb * 1024**3)
        if not 0 <= self._threshold < 1 or not 0 <= self._skip_ratio < 1 or self._min_skip < 1:
            raise ValueError("Invalid H3 inter-request threshold or skip range")
        if self._max_entries < 1 or self._max_bytes < 1 or self._max_steps < 0:
            raise ValueError("Invalid H3 inter-request storage capacity")
        if config.inter_request_use_t2i_penalty:
            logger.info("H3 cross-request reuse uses CLIP text similarity")
        self._namespace: str | None = None
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._bytes = 0
        self._clip = None
        self._tokenizer = None
        self._clip_load_failed = False

    @property
    def _is_primary(self) -> bool:
        return not dist.is_initialized() or dist.get_rank() == 0

    def _encode(self, prompt: str) -> torch.Tensor | None:
        if not self._clip_path or self._clip_load_failed:
            return None
        try:
            if self._clip is None:
                from transformers import CLIPTextModelWithProjection, CLIPTokenizerFast

                self._tokenizer = CLIPTokenizerFast.from_pretrained(self._clip_path, local_files_only=True)
                self._clip = CLIPTextModelWithProjection.from_pretrained(self._clip_path, local_files_only=True).eval()
                logger.info("MiniMax H3 loaded CPU CLIP text encoder from %s", self._clip_path)
            tokens = self._tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self._clip.config.max_position_embeddings,
            )
            with torch.inference_mode():
                embedding = self._clip(**tokens).text_embeds[0].float()
                return torch.nn.functional.normalize(embedding, dim=0)
        except Exception as exc:
            logger.warning("MiniMax H3 CLIP text encoding failed: %s", exc)
            if self._clip is None:
                self._clip_load_failed = True
            return None

    def _lookup(self, call: H3ReuseCall, prompt: str) -> dict[str, Any]:
        entry = self._entries.get(call.key)
        if entry is not None and not call.masked_edit and (call.auto_prompt is None or entry.visual is not None):
            return {"kind": "exact", "key": call.key, "step": call.total_steps, "source": entry.request_id}

        # A semantic hit always needs at least one step with the target prompt.
        if call.total_steps <= 1:
            return {"kind": "miss", "reason": "no_resumable_step"}
        call.embedding = self._encode(prompt)
        if call.embedding is None:
            return {"kind": "miss", "reason": "no_embedding"}

        best = None
        best_score = -math.inf
        for key, entry in reversed(self._entries.items()):
            if (
                key == call.key
                or entry.compatibility != call.compatibility
                or not entry.steps
                or entry.embedding is None
            ):
                continue
            if call.auto_prompt is not None and entry.visual is None:
                continue
            score = float(torch.dot(call.embedding, entry.embedding))
            if math.isfinite(score) and score > best_score:
                best = (key, entry)
                best_score = score

        if best is None:
            return {"kind": "miss", "reason": "no_compatible_source"}
        if best_score < self._threshold:
            return {"kind": "miss", "reason": "below_threshold"}

        # Interpolate between the configured skip limits and bound the result
        # by the number of stored states and the remaining target schedule.
        key, entry = best
        ratio = min((best_score - self._threshold) / (1 - self._threshold), 1.0)
        maximum = max(self._min_skip, int(call.total_steps * self._skip_ratio))
        suggested = self._min_skip + int(ratio * (maximum - self._min_skip))
        return {
            "kind": "semantic",
            "key": key,
            "step": min(suggested, len(entry.steps), call.total_steps - 1),
            "source": entry.request_id,
        }

    def begin(self, request: Any, context: dict[str, Any], device: torch.device) -> H3ReuseCall | None:
        sampling = request.sampling_params
        extra = sampling.extra_args or {}
        namespace = extra.get("h3_reuse_namespace")
        if not isinstance(namespace, str) or not namespace or request.is_dummy_run():
            return None
        auto = AutoMask.from_request(extra)
        if self._namespace != namespace:
            self._namespace = namespace
            self._entries.clear()
            self._bytes = 0
        call = H3ReuseCall(
            request_id=request.request_id,
            masked_edit="h3_stage2" in extra,
            total_steps=context["num_steps"],
            video_shape=(1, 24, context["latent_t"], context["latent_h"], context["latent_w"]),
            audio_t=context["audio_t"],
        )
        raw = request.prompts[0]
        raw_fields = raw if isinstance(raw, Mapping) else {}
        prompt = raw if isinstance(raw, str) else raw_fields.get("prompt")
        world = _world()
        unsupported = (
            context["task"] != "t2va"
            or context["num_outputs"] != 1
            or any(context[name] is not None for name in _CONDITION_FIELDS)
            or bool(raw_fields.get("multi_modal_data"))
            or getattr(sampling, "lora_request", None) is not None
            or getattr(sampling, "quality", None) is not None
            or extra.get("force_refresh_step_hint") is not None
            or not isinstance(prompt, str)
            or not prompt
        )
        if not _all_ready(not unsupported, world):
            call.reason = "unsupported_request"
            return call

        try:
            call.compatibility = _digest(
                {
                    "model": self._model,
                    "denoise": {name: context[name] for name in _CONTEXT_FIELDS},
                    "fps": getattr(sampling, "fps", None),
                    "frame_rate": getattr(sampling, "frame_rate", None),
                    "negative_prompt": raw_fields.get("negative_prompt", getattr(sampling, "negative_prompt", None)),
                    "extra": {name: value for name, value in extra.items() if name not in _CONTROL_KEYS},
                }
            )
            call.key = _digest((call.compatibility, prompt))
        except (TypeError, ValueError):
            call.key = None
        if not _all_ready(call.key is not None, world):
            call.reason = "unserializable_request"
            return call

        if auto is not None:
            call.auto_prompt = prompt

        candidate = None
        if self._is_primary:
            try:
                candidate = self._lookup(call, prompt)
            except Exception:
                logger.warning("MiniMax H3 cache lookup failed", exc_info=True)
                candidate = {"kind": "fallback", "reason": "lookup_error"}
        if world is not None:
            candidate = world.broadcast_object(candidate)
        assert candidate is not None
        call.decision = candidate["kind"]
        call.reason = candidate.get("reason")
        call.source_request_id = candidate.get("source")
        if call.decision in ("exact", "semantic"):
            self._restore(call, candidate["key"], candidate["step"], device, world)
        if call.masked_edit:
            source = self._entries.get(candidate.get("key"))
            call.stage2 = prepare_window(call, extra["h3_stage2"], source, device, world)
        elif auto is not None and call.decision == "semantic":
            # A regional edit must not replace a normal full-trajectory entry for B.
            call.masked_edit = True
            source = self._entries.get(candidate["key"])
            masks = auto.generate(call, source, prompt, world)
            options = {"source_request_id": call.source_request_id, "window": auto.steps}
            call.stage2 = prepare_window(call, options, source, device, world, masks=masks)
        return call

    def retain_source(self, call: H3ReuseCall, mp4: bytes) -> None:
        """Keep the encoded video with its trajectory. Only the source owner retains the bytes."""
        if call.auto_prompt is None or not call.can_store or call.skipped_steps:
            return
        world = _world()
        entry = self._entries.get(call.key)
        ready = entry is not None and entry.request_id == call.request_id and bool(entry.steps)
        if not _all_ready(ready, world):
            return
        size = len(mp4) if self._is_primary and isinstance(mp4, bytes) else 0
        if world is not None:
            size = world.broadcast_object(size)
        # Charge the same budget on every rank to keep future evictions consistent.
        if not size or not _all_ready(self._bytes + size <= self._max_bytes, world):
            logger.warning("H3 cannot retain the source video for automatic masks")
            return
        if self._is_primary:
            entry.visual = (call.auto_prompt, mp4)
        entry.nbytes += size
        self._bytes += size

    def _restore(self, call: H3ReuseCall, key: str, step: int, device: torch.device, world: Any | None) -> None:
        entry = self._entries.get(key)
        restored = None
        if (
            entry is not None
            and entry.compatibility == call.compatibility
            and entry.request_id == call.source_request_id
        ):
            try:
                _, _, latent_t, latent_h, latent_w = call.video_shape
                if call.decision == "exact":
                    pair = entry.final
                    expected = (call.video_shape, (2, 32, call.audio_t))
                else:
                    pair = entry.steps[step - 1]
                    expected = ((latent_t * (latent_h // 2) * (latent_w // 2), 96), (call.audio_t * 2, 32))
                if all(
                    tensor.shape == shape and tensor.dtype == torch.float32
                    for tensor, shape in zip(pair, expected, strict=True)
                ):
                    restored = pair[0].to(device, copy=True), pair[1].to(device, copy=True)
            except (IndexError, MemoryError, RuntimeError, ValueError):
                logger.warning("MiniMax H3 cache restore failed on one rank", exc_info=True)

        if _all_ready(restored is not None, world):
            call.restored = restored
            call.skipped_steps = step
            self._entries.move_to_end(key)
        else:
            call.decision = "fallback"
            call.reason = "rank_missing_or_invalid_latents"

    def capture_step(self, call: H3ReuseCall, step: int, video: torch.Tensor, audio: torch.Tensor) -> None:
        if (
            not call.can_store
            or call.skipped_steps
            or call.capture_stopped
            or step != len(call.steps)
            or (self._max_steps > 0 and step >= self._max_steps)
        ):
            return
        pair = (video, audio)
        size = _bytes(pair)
        # Leave space for the final pair and any live entries.
        if self._bytes + call.step_bytes + 2 * size > self._max_bytes:
            call.capture_stopped = True
            return
        try:
            call.steps.append(_cpu_copy(pair))
            call.step_bytes += size
        except (MemoryError, RuntimeError):
            call.capture_stopped = True
            logger.warning("MiniMax H3 cache skipped a trajectory copy", exc_info=True)

    def finish(self, call: H3ReuseCall, final: Latents) -> None:
        if not call.can_store:
            return
        try:
            self._store(call, final)
        except (MemoryError, RuntimeError):
            logger.warning("MiniMax H3 cache skipped a final pair copy", exc_info=True)

    def _store(self, call: H3ReuseCall, final: Latents) -> None:
        assert call.key is not None and call.compatibility is not None
        size = _bytes(final) + call.step_bytes
        if size > self._max_bytes:
            return
        final_copy = _cpu_copy(final)
        if call.key in self._entries:
            self._bytes -= self._entries.pop(call.key).nbytes
        while self._entries and (len(self._entries) >= self._max_entries or self._bytes + size > self._max_bytes):
            _, evicted = self._entries.popitem(last=False)
            self._bytes -= evicted.nbytes
        self._entries[call.key] = _Entry(
            call.compatibility, call.request_id, call.embedding, final_copy, call.steps, size
        )
        self._bytes += size
