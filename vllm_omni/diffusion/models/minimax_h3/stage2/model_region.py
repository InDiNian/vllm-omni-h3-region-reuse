# SPDX-License-Identifier: Apache-2.0
"""Run the existing H3 DiT on visible video rows and the entire text/audio prefix."""

from __future__ import annotations

import math
import os

import torch


def _region_attention_context():
    from vllm_omni.diffusion.attention.backends.flash_attn import _H3_STAGE2_REGION

    return _H3_STAGE2_REGION


class RegionForward:
    """Pack the H3 backbone, preserving original query positions and the output head."""

    def __init__(self, visible, branch, model):
        self.model = model
        self.full_len = branch.seq_len
        self.used_len = branch.used_len
        self.text_count = branch.text_len
        self.audio_count = len(branch.audio_pos)
        self.video_count = len(branch.img_pos)
        self.block_count = len(model.blocks)
        if not self.block_count or not self.text_count or not self.audio_count:
            raise ValueError("regional H3 expects T2VA text, audio and DiT blocks")
        prefix = self.text_count + self.audio_count
        positions = torch.cat((branch.text_pos_dev.cpu(), branch.audio_pos.cpu(), branch.img_pos.cpu()))
        if (
            self.used_len != prefix + self.video_count
            or not torch.equal(positions, torch.arange(self.used_len))
            or not branch.update_mask.all()
            or not branch.audio_update_mask.all()
            or branch.locked_audio_rows is not None
        ):
            raise ValueError("regional H3 requires one unconditioned [text|audio|target video|pad] layout")
        if visible.ndim != 1 or visible.dtype != torch.long:
            raise ValueError("visible must be a 1-D LongTensor of video row indices")
        indices = visible.cpu()
        if (
            not indices.numel()
            or indices[0] < 0
            or indices[-1] >= self.video_count
            or (indices[1:] <= indices[:-1]).any()
        ):
            raise ValueError("visible video indices must be unique, increasing, nonempty, and in range")
        self.visible = indices.to(branch.device)
        self.active_count = prefix + len(indices)
        active_rows = torch.cat((torch.arange(prefix), prefix + indices))
        self.active_packed = active_rows.to(branch.device)
        self.physical_len = math.ceil(self.active_count / 64) * 64
        self.head_start, self.head_len = model._rope_local_span(self.full_len)
        bounds = torch.tensor([self.head_start, self.head_start + self.head_len])
        first, end = torch.searchsorted(active_rows, bounds).tolist()
        self.head_compact_slice = slice(first, end)
        self.head_target_rows = (active_rows[first:end] - self.head_start).to(branch.device)
        self.attention_calls = 0

        if branch.device.type == "npu":
            if os.environ.get("MINDIE_SD_FA_TYPE") != "ascend_laser_attention":
                raise ValueError("H3 Stage-2 requires MINDIE_SD_FA_TYPE=ascend_laser_attention")
            for block in model.blocks:
                backend = block.attn.attention.attn_backend.get_name()
                if backend != "FLASH_ATTN":
                    raise ValueError(f"H3 Stage-2 needs FLASH_ATTN on every DiT block; got {backend}")

        # Padding rows carry no embeddings or keys. Row 0 is only a finite
        # gather placeholder for x/position IDs/timesteps; the tag is -1.
        pad = self.physical_len - self.active_count
        self.packed_gather = torch.cat((self.active_packed, self.active_packed.new_zeros(pad)))
        coords = branch.img_position_ids_dev.index_select(0, self.packed_gather)[None]
        tags = branch.token_tags_dev.index_select(0, self.packed_gather)
        tags[self.active_count :] = -1
        image_positions = torch.arange(prefix, self.active_count, device=branch.device)
        cu = torch.tensor([0, self.active_count, self.physical_len], device=branch.device, dtype=torch.int32)
        self.static = {
            "img_position_ids": coords,
            "token_tags": tags,
            "img_pos_info": {"position_ids": image_positions},
            "img_pos_for_infer_output_info": {"position_ids": image_positions},
            "update_mask": branch.update_mask_dev.index_select(0, self.visible),
            "packed_seq_params": {"cu_seqlens_q": cu, "max_seqlen_q": self.active_count, "num_requests": 1},
            # An irregular region has no rectangular video-grid geometry.
            "video_token_layout": None,
        }
        if branch.device.type == "npu":
            self.static["rope_table"] = model.prepare_rope_table(coords, seq_len=self.physical_len)

    def __call__(self, fk):
        """Run one model forward and return full-layout predictions for Euler."""
        kwargs = self._model_inputs(fk)
        calls_before = self.attention_calls
        context = _region_attention_context()
        token = context.set(self)
        try:
            video, audio = self.model(**kwargs)
        finally:
            context.reset(token)

        # Fail if attention bypassed the region selector or a block was skipped.
        calls = self.attention_calls - calls_before
        if calls != self.block_count:
            raise RuntimeError(f"H3 Stage-2 observed {calls} of {self.block_count} main attention calls")
        # Euler expects the full video layout. The window supplies the background after the update.
        expanded = video.new_zeros((self.video_count, video.shape[1]))
        return expanded.index_copy_(0, self.visible, video), audio

    def _model_inputs(self, fk):
        """Gather text, audio and visible video while retaining the original position IDs."""
        kwargs = {**fk, **self.static, "h3_stage2_output_layout": (self, fk["inverse_indices"])}
        if "rope_table" not in self.static:
            kwargs.pop("rope_table", None)
        for field in ("x", "audio_x"):
            kwargs[field] = fk[field].index_select(1, self.packed_gather)
        kwargs["inverse_indices"] = fk["inverse_indices"].index_select(0, self.packed_gather)
        return kwargs

    def prepare_attention(self, query, key, value, used):
        """Restore original query positions after the sequence-parallel exchange."""
        if used != self.active_count or any(t.shape[1] != self.physical_len for t in (query, key, value)):
            raise RuntimeError("H3 regional attention received an unexpected packed layout")
        self.attention_calls += 1
        full = query.new_zeros((query.shape[0], self.full_len, *query.shape[2:]))
        full.index_copy_(1, self.active_packed, query[:, :used])
        return full, key[:, :used], value[:, :used]

    def restore_laser_output(self, result):
        """Return the compact row layout before the inverse USP exchange."""
        compact = result.index_select(1, self.packed_gather)
        compact[:, self.active_count :].zero_()
        return compact

    def project_full_head(self, hidden, t_emb, full_inverse):
        """Run the original FP32 output head on the original rows of this SP rank."""
        if self.head_len < self.full_len:
            from vllm_omni.diffusion.distributed.sp_sharding import sp_gather

            # A raw collective preserves the SP split/gather bookkeeping. The
            # ordinary output hook below closes the split exactly once.
            hidden = sp_gather(hidden, dim=0, validate=False)
        if hidden.shape[0] != self.physical_len:
            raise RuntimeError("aligned H3 output head could not gather all compact hidden rows")
        local = hidden.new_zeros((self.head_len, hidden.shape[1]))
        if self.head_target_rows.numel():
            local.index_copy_(0, self.head_target_rows, hidden[self.head_compact_slice])
        del hidden
        inverse = (
            full_inverse.reshape(-1).narrow(0, self.head_start, self.head_len).to(device=local.device, dtype=torch.long)
        )
        video, audio = self.model.final_layer(local, t_emb=t_emb, inverse_indices=inverse)
        logits = self.model.sp_gather(torch.cat((video, audio), dim=-1))
        if logits.shape[0] != self.full_len:
            raise RuntimeError("aligned H3 output head could not gather all original logits")
        compact = logits.index_select(0, self.packed_gather)
        return compact.split((video.shape[-1], audio.shape[-1]), dim=-1)
