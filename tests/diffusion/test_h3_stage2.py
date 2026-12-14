# SPDX-License-Identifier: Apache-2.0
"""Exercise H3 cache → manual or generated mask → Euler denoising on CPU without model weights."""

import hashlib
import logging
import os
import sys
import tempfile
import unittest
from contextvars import ContextVar
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

H3 = Path(__file__).resolve().parents[2] / "vllm_omni/diffusion/models/minimax_h3"
REGION = ContextVar("test_h3_region", default=None)
CPU = torch.device("cpu")
SIGMAS = [1.0, 0.75, 0.5, 0.25, 0.0]


def cpu_modules():
    # Avoid initializing a platform, process group or pipeline. Keep the real H3 modules.
    progress = {f"set_forward_context_denoise_{key}": lambda _: None for key in ("step_idx", "timestep", "total_steps")}
    fixture = ModuleType("h3_fixture")
    fixture.__path__ = [str(H3)]
    return {
        "h3_fixture": fixture,
        "vllm.logger": SimpleNamespace(init_logger=logging.getLogger),
        "vllm_omni.platforms": SimpleNamespace(current_omni_platform=SimpleNamespace(is_npu=lambda: False)),
        "vllm_omni.diffusion.distributed.parallel_state": SimpleNamespace(get_world_group=lambda: None),
        "vllm_omni.diffusion.forward_context": SimpleNamespace(**progress),
        "vllm_omni.diffusion.attention.backends.abstract": SimpleNamespace(
            VideoTokenLayout=SimpleNamespace, VideoTokenSpan=SimpleNamespace
        ),
        "vllm_omni.diffusion.attention.backends.flash_attn": SimpleNamespace(_H3_STAGE2_REGION=REGION),
    }


class FixedVelocity:
    """Use original row IDs as activations and one predictable velocity per modality."""

    blocks = (object(),)

    def __init__(self, velocity):
        self.velocity = velocity
        self.rows = []
        self.keys = []
        self.queries = []
        self.head_rows = []

    @staticmethod
    def _rope_local_span(length):
        return 0, length

    @staticmethod
    def sp_gather(rows):
        return rows

    def final_layer(self, hidden, *, t_emb, inverse_indices):
        self.head_rows.append(hidden[:, 0].tolist())
        return torch.full((len(hidden), 96), self.velocity), torch.full((len(hidden), 32), -self.velocity)

    def __call__(self, **kw):
        used = kw["packed_seq_params"]["max_seqlen_q"]
        # Zero denotes padding. Values 1..67 identify the original document rows.
        ids = kw["img_position_ids"][:, :, None, :1].float() + 1
        ids[:, used:] = 0
        region = REGION.get()
        if region is None:
            q, k, v = ids, ids[:, :used], ids[:, :used]
        else:
            q, k, v = region.prepare_attention(ids, ids, ids, used)
        self.rows.append((kw["x"].shape[1], q.shape[1], k.shape[1], v.shape[1]))
        self.queries.append(q.flatten().tolist())
        self.keys.append(k.flatten().tolist())

        # Identity attention keeps row IDs observable all the way to the output head.
        result = region.restore_laser_output(q) if region is not None else q
        hidden = result[0, :, 0]
        if region is None:
            video, audio = self.final_layer(hidden, t_emb=None, inverse_indices=kw["inverse_indices"])
        else:
            op, inverse = kw["h3_stage2_output_layout"]
            video, audio = op.project_full_head(hidden, None, inverse)
        return video[kw["img_pos_info"]["position_ids"]], audio[kw["audio_pos_info"]["position_ids"]]


class TestH3Stage2(unittest.TestCase):
    def setUp(self):
        modules = patch.dict(sys.modules, cpu_modules())
        modules.start()
        self.addCleanup(modules.stop)
        from h3_fixture import denoise_loop, inter_request_reuse

        self.loop = denoise_loop.minimax_h3_denoise_loop
        # One text row, two audio rows, 64 video rows, then padding to 128.
        self.branch = denoise_loop.MiniMaxH3DenoiseBranch(
            device=CPU,
            text_embeddings=torch.zeros(1, 8),
            token_tags=torch.tensor([1, 2, 2] + [0] * 64 + [-1] * 61),
            packed=dict(
                seq_len=128,
                text_pos=torch.arange(1),
                audio_pos=torch.arange(1, 3),
                img_pos=torch.arange(3, 67),
                update_mask=torch.ones(64, dtype=torch.bool),
                cu_seqlens=torch.tensor([0, 67, 128]),
                img_position_ids=torch.arange(128)[:, None].expand(-1, 3),
                latent_grid=torch.tensor([1, 8, 8]),
                video_row_start=3,
            ),
        )
        config = SimpleNamespace(
            inter_request_clip_model_path=None,
            inter_request_clip_threshold=0.75,
            inter_request_clip_min_skip=1,
            inter_request_clip_max_skip_ratio=0.5,
            inter_request_max_stored_steps=4,
            inter_request_max_entries=2,
            inter_request_max_memory_gb=0.01,
            inter_request_use_t2i_penalty=False,
        )
        self.cache = inter_request_reuse.MiniMaxH3ReuseCache(config, model="fixture", revision=None)
        # Unit embeddings at cosine 0.75 give a semantic hit at exactly the first interval.
        self.cache._encode = lambda prompt: torch.tensor([1.0, 0.0] if prompt == "A" else [0.75, 7**0.5 / 4])
        self.context = dict.fromkeys((*inter_request_reuse._CONTEXT_FIELDS, *inter_request_reuse._CONDITION_FIELDS))
        self.context.update(task="t2va", num_outputs=1, latent_t=1, latent_h=16, latent_w=16, audio_t=1, num_steps=4)

    def begin(self, prompt, **controls):
        extra = dict(h3_reuse_namespace="manual", h3_stage2_disable_cachedit=True, **controls)
        request = SimpleNamespace(
            request_id=prompt,
            prompts=[prompt],
            sampling_params=SimpleNamespace(extra_args=extra),
            is_dummy_run=lambda: False,
        )
        return self.cache.begin(request, self.context, CPU)

    def denoise(self, call, model):
        video, audio = call.restored or (torch.zeros(64, 96), torch.zeros(2, 32))
        states = {}

        def capture(i, v, a):
            self.cache.capture_step(call, i, v, a)
            states[i] = (v.clone(), a.clone())

        v, a = self.loop(
            model=model,
            positive=self.branch,
            initial_video_rows=video,
            initial_audio_rows=audio,
            keyframe_cond_rows=None,
            device=CPU,
            sigmas_video=SIGMAS,
            sigmas_audio=SIGMAS,
            start_step=call.skipped_steps,
            stage2=call.stage2,
            on_step=capture,
        )
        self.cache.finish(call, (v.reshape(1, 24, 1, 16, 16), a.reshape(2, 32, 1)))
        return states

    def test_single_step_allows_only_exact_reuse(self):
        self.context["num_steps"] = 1
        source = self.begin("A")
        self.cache.capture_step(source, 0, torch.ones(64, 96), torch.ones(2, 32))
        self.cache.finish(source, (torch.ones(1, 24, 1, 16, 16), torch.ones(2, 32, 1)))
        self.assertEqual(self.begin("A").decision, "exact")
        self.assertEqual(self.begin("B").decision, "miss")

    def test_source_and_masked_target(self):
        source = self.begin("A")
        self.assertEqual(source.decision, "miss")
        full = FixedVelocity(4.0)
        self.denoise(source, full)
        self.assertEqual(full.rows, [(128, 128, 67, 67)] * 4)
        self.assertEqual(self.begin("A").decision, "exact")

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"H3_STAGE2_MASK_DIR": tmp}):
            path = Path(tmp) / "edit.npz"
            edit = np.zeros((1, 8, 8), dtype=bool)
            edit.flat[9] = True
            visible = edit.copy()
            visible.flat[[1, 27]] = True
            np.savez(path, edit=edit, visible=visible, grid_shape=edit.shape, frame_sha256="a" * 64)
            target = self.begin(
                "B",
                h3_stage2=dict(
                    window=2,
                    source_request_id="A",
                    mask_file=path.name,
                    mask_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                ),
            )

        self.check_target(target)

    def test_automatic_source_and_regional_target(self):
        from h3_fixture.stage2.preprocessing import masks

        controls = {"preencode_mp4": True, "h3_stage2_auto": {"steps": 2, "multi_object": True}}
        self.context["preencode_mp4"] = True
        source = self.begin("A", **controls)
        self.denoise(source, FixedVelocity(4.0))
        self.cache.retain_source(source, b"source video")
        source_size = self.cache._bytes
        self.assertEqual(self.begin("A", **controls).decision, "exact")
        edit = np.zeros((1, 8, 8), dtype=bool)
        edit.flat[9] = True
        visible = edit.copy()
        visible.flat[[1, 27]] = True
        with patch.object(masks, "generate_masks", return_value=(edit, visible)) as generate:
            target = self.begin("B", **controls)
            generate.assert_called_once_with("A", "B", b"source video", multi_object=True)
        self.check_target(target)
        self.cache.retain_source(target, b"edited video")
        self.assertEqual(self.cache._bytes, source_size)
        self.assertEqual(list(self.cache._entries), [source.key])

    def test_invalid_automatic_masks_stop_before_denoising(self):
        from h3_fixture.stage2.preprocessing import masks

        options = dict(preencode_mp4=True, h3_stage2_auto={"steps": 2})
        self.context["preencode_mp4"] = True
        source = self.begin("A", **options)
        self.denoise(source, FixedVelocity(4.0))
        self.cache.retain_source(source, b"source")
        with self.assertRaisesRegex(ValueError, "manual mask or automatic"):
            self.begin("B", h3_stage2={}, **options)
        with self.assertRaisesRegex(ValueError, "final full step"):
            self.begin("B", preencode_mp4=True, h3_stage2_auto={"steps": 3})
        with patch.object(masks, "generate_masks", side_effect=ValueError("missing object")):
            with self.assertRaisesRegex(ValueError, "missing object"):
                self.begin("B", **options)
        grid = np.zeros((1, 8, 8), dtype=bool)
        with patch.object(masks, "generate_masks", return_value=(~grid, grid)):
            with self.assertRaisesRegex(ValueError, "contained within visible"):
                self.begin("B", **options)
        self.assertEqual(self.begin("A", **options).decision, "exact")

    def test_project_objects_and_retry_within_group(self):
        from h3_fixture.stage2.preprocessing import masks
        from h3_fixture.stage2.preprocessing.prompts import PromptDiffer

        prompts = PromptDiffer.__new__(PromptDiffer)
        with patch.object(
            prompts, "ask", side_effect=["bad output", '{"source_phrase":"duck","target_phrase":"goose"}']
        ):
            self.assertEqual(prompts.objects("A duck swims.", "A goose swims.", False), ["duck"])
        self.assertEqual(len(masks._temporal_groups(124)), 37)
        groups = masks._temporal_groups(5)
        frames = list(range(5))

        def segment(images, phrase):
            for frame in images:
                if frame in (2, 3):
                    yield None
                else:
                    mask = np.zeros((64, 64), dtype=bool)
                    mask[0, 0] = True
                    yield mask

        base = masks._project(SimpleNamespace(segment=segment), ["duck"], frames, groups, (64, 64))
        self.assertEqual(np.argwhere(base).tolist(), [[0, 0, 0], [1, 0, 0]])
        self.assertTrue(masks._dilate(base, 1).all())

    def check_target(self, target):
        self.assertEqual((target.decision, target.skipped_steps, target.source_request_id), ("semantic", 1, "A"))
        self.assertFalse(target.can_store)
        compact = FixedVelocity(8.0)
        states = self.denoise(target, compact)
        # Compact trunk, full Q and output head. The last step uses the original model layout.
        self.assertEqual(compact.rows, [(64, 128, 6, 6)] * 2 + [(128, 128, 67, 67)])
        self.assertEqual(sum(row[0] for row in compact.rows), 256)
        original = list(range(1, 68)) + [0] * 61
        selected = [1, 2, 3, 5, 13, 31]
        scattered = [i if i in selected else 0 for i in original]
        self.assertEqual(compact.keys, [selected, selected, original[:67]])
        self.assertEqual(compact.queries, [scattered, scattered, original])
        self.assertEqual(compact.head_rows, compact.queries)
        self.assertIsNone(REGION.get())
        # A advances video by 1 per step. B resumes from 1, then advances by 2.
        for i, background in ((1, 2), (2, 3), (3, 5)):
            video, audio = states[i]
            expected = torch.full_like(video, background)
            expected[9] = 1 + 2 * i
            self.assertTrue(torch.equal(video, expected))
            self.assertTrue(torch.equal(audio, torch.full_like(audio, -1 - 2 * i)))
        self.assertNotIn(target.key, self.cache._entries)


if __name__ == "__main__":
    unittest.main()
