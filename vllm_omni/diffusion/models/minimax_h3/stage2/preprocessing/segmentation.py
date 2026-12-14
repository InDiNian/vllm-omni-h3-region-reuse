# SPDX-License-Identifier: Apache-2.0
"""Locate a source object with Grounding DINO and segment its highest-scoring valid box."""

from types import SimpleNamespace

MAX_SIDE = 672


def _contiguous_input(_module, inputs):
    return (inputs[0].contiguous(),)


def _forward(model, inputs):
    # Keep CPU copies of the text IDs and image sizes for postprocessing.
    weight = next(model.parameters())
    return model(
        **{
            name: tensor.to(device=weight.device, dtype=weight.dtype)
            if tensor.is_floating_point()
            else tensor.to(weight.device)
            for name, tensor in inputs.items()
        }
    )


class GroundedSam:
    def __init__(self, root, device):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel, SamProcessor

        self.detector_processor = AutoProcessor.from_pretrained(root / "dino", local_files_only=True)
        self.segment_processor = SamProcessor.from_pretrained(root / "sam", local_files_only=True)
        options = dict(local_files_only=True, use_safetensors=True, dtype=torch.float32)
        # The fused attention path can produce full-frame boxes on NPU.
        attention = {"attn_implementation": "eager"} if device == "npu" else {}
        self.detector = (
            AutoModelForZeroShotObjectDetection.from_pretrained(
                root / "dino", disable_custom_kernels=True, **options, **attention
            )
            .to(device)
            .eval()
        )
        self.segmenter = SamModel.from_pretrained(root / "sam", **options).to(device).eval()
        if device == "npu":
            # The SAM decoder can pass channels-last strides to NPU GELU.
            self.segmenter.mask_decoder.activation.register_forward_pre_hook(_contiguous_input)

    def segment(self, images, phrase):
        width, height = images[0].size
        inputs = self.detector_processor(
            images=images,
            text=[phrase.lower().rstrip(".") + "."] * len(images),
            return_tensors="pt",
            images_kwargs={"size": {"shortest_edge": min(384, height, width), "longest_edge": MAX_SIDE}},
        )
        detection = _forward(self.detector, inputs)
        detections = self.detector_processor.post_process_grounded_object_detection(
            SimpleNamespace(logits=detection.logits.cpu().float(), pred_boxes=detection.pred_boxes.cpu().float()),
            inputs["input_ids"],
            threshold=0.25,
            text_threshold=0.25,
            target_sizes=[(height, width)] * len(images),
        )
        results = [None] * len(images)
        selected, boxes = [], []
        for i, result in enumerate(detections):
            for index in result["scores"].argsort(descending=True).tolist():
                values = result["boxes"][index].tolist()
                box = [max(0.0, min(limit, value)) for value, limit in zip(values, [width, height] * 2, strict=True)]
                if box[2] > box[0] and box[3] > box[1]:
                    selected.append(i)
                    boxes.append([box])
                    break
        if not selected:
            return results

        inputs = self.segment_processor(images=[images[i] for i in selected], input_boxes=boxes, return_tensors="pt")
        original = inputs.pop("original_sizes")
        reshaped = inputs.pop("reshaped_input_sizes")
        segmentation = _forward(self.segmenter, inputs)
        scores = segmentation.iou_scores.cpu().float()
        masks = self.segment_processor.post_process_masks(segmentation.pred_masks.cpu().float(), original, reshaped)
        for i, index in enumerate(selected):
            for best in scores[i, 0].argsort(descending=True).tolist():
                mask = masks[i][0, best].numpy()
                if mask.any():
                    results[index] = mask
                    break
        return results
