# SPDX-License-Identifier: Apache-2.0
"""Resolve a source video and build the two masks once, on rank zero."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AutoMask:
    steps: int
    multi_object: bool

    @classmethod
    def from_request(cls, extra):
        if "h3_stage2_auto" not in extra:
            return None
        if "h3_stage2" in extra:
            raise ValueError("choose a manual mask or automatic mask generation")
        if extra.get("preencode_mp4") is not True or extra.get("h3_stage2_disable_cachedit") is not True:
            raise ValueError("automatic masks require preencode_mp4 and h3_stage2_disable_cachedit")
        options = extra["h3_stage2_auto"]
        if not isinstance(options, dict) or options.keys() - {"steps", "multi_object"}:
            raise ValueError("h3_stage2_auto accepts only steps and multi_object")
        steps, multi = options.get("steps", 3), options.get("multi_object", False)
        if type(steps) is not int or steps <= 0 or type(multi) is not bool:
            raise ValueError("automatic masks need positive integer steps and boolean multi_object")
        return cls(steps, multi)

    def generate(self, call, source, prompt, world):
        """Propagate failures before any rank enters window validation or model collectives."""
        payload = None
        if world is None or world.rank_in_group == 0:
            try:
                from .masks import generate_masks

                if source is None or source.visual is None or source.request_id != call.source_request_id:
                    raise ValueError("the restored trajectory has no matching source video")
                end = call.skipped_steps + self.steps
                if end > len(source.steps) or end >= call.total_steps:
                    raise ValueError("the requested window exceeds the stored trajectory or leaves no final full step")
                source_prompt, mp4 = source.visual
                masks = generate_masks(source_prompt, prompt, mp4, multi_object=self.multi_object)
                payload = (masks, None)
            except Exception as exc:
                payload = (None, f"{type(exc).__name__}: {exc}")
        if world is not None:
            payload = world.broadcast_object(payload)
        masks, error = payload
        if error is not None:
            raise ValueError(f"H3 automatic mask generation failed: {error}")
        return masks
