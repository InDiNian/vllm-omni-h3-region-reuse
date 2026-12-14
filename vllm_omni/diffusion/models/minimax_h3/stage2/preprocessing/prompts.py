# SPDX-License-Identifier: Apache-2.0
"""Select changed objects and validate their spans identically on CPU and NPU."""

import json
import re
from difflib import SequenceMatcher

SYSTEM_PROMPT = (
    "You are choosing two exact spans for a video edit. Read the two captions side by side and find the words "
    'that are different. Return only a JSON object like {"source_phrase":"object in A","target_phrase":"new '
    'wording in B"}.\nChoose in A the visible noun associated with the different words: a subject, an object, '
    "or a body part. Source_phrase cannot be an action verb or a location. Choose in B only a short new phrase "
    "that describes what to generate. If an adjective or action was replaced, the new adjective or verb is "
    "sufficient. Both values must copy text verbatim."
)

SINGLE_EXAMPLES = [
    (
        "A striped pillow lies on a brown sofa.",
        "A dotted pillow lies on a brown sofa.",
        {"source_phrase": "striped pillow", "target_phrase": "dotted"},
    ),
    (
        "A clay pot rests by a brick wall.",
        "A clay jar rests by a brick wall.",
        {"source_phrase": "clay pot", "target_phrase": "jar"},
    ),
    (
        "A child taps both feet in a kitchen.",
        "A child stomps both feet in a kitchen.",
        {"source_phrase": "feet", "target_phrase": "stomps"},
    ),
]

RETRY_PROMPT = (
    'Compare A and B, two video captions. Find what changed.\nOutput exactly {"source_phrase":"...", '
    '"target_phrase":"..."}.\nCopy the exact noun or noun phrase from A for the visible object that changes. If '
    "only its shape, color, texture or state changes, keep the object from A.\nCopy the exact new word or short "
    "phrase from B that describes the change. Use a phrase that is not in A. Do not include unchanged objects, "
    "motion, sounds or scenery unless that is what changed.\nCopy the same spelling as the captions. Return "
    "only the JSON object."
)

RETRY_EXAMPLES = [
    (
        "A ginger fox sleeps on a velvet cushion. The camera is fixed.",
        "A gray wolf sleeps on a velvet cushion. The camera is fixed.",
        {"source_phrase": "ginger fox", "target_phrase": "gray wolf"},
    ),
    (
        "A tall wardrobe has a glossy door. The camera is fixed.",
        "A tall wardrobe has a matte door. The camera is fixed.",
        {"source_phrase": "glossy door", "target_phrase": "matte"},
    ),
    (
        "In a garden, a boy shakes a toy rattle twice.",
        "In a garden, a boy throws a toy rattle upwards.",
        {"source_phrase": "toy rattle", "target_phrase": "throws"},
    ),
]


def utterance(source, target):
    return json.dumps({"A": source, "B": target}, ensure_ascii=False)


def parse_response(raw):
    value = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", value, re.DOTALL | re.IGNORECASE)
    if fenced:
        value = fenced.group(1)
    parsed = json.loads(value)
    if not isinstance(parsed, dict) or parsed.keys() != {"source_phrase", "target_phrase"}:
        raise ValueError("response must be a JSON object with source_phrase and target_phrase")
    if any(not isinstance(phrase, str) or not phrase.strip() for phrase in parsed.values()):
        raise ValueError("LLM did not return two nonempty phrases")
    return parsed


def phrase_matches(caption, phrase, *, ignore_case=False):
    pattern = r"(?<!\w)" + re.escape(phrase.strip()) + r"(?!\w)"
    return list(re.finditer(pattern, caption, re.IGNORECASE if ignore_case else 0))


def near_corresponding_edit(source, target, source_span, target_span):
    """Reject clearly remote/unchanged pairings while allowing nearby shared nouns."""
    a, b = [list(re.finditer(r"\w+(?:['’-]\w+)*|[^\w\s]", caption)) for caption in (source, target)]
    matcher = SequenceMatcher(
        None, [x.group().casefold() for x in a], [x.group().casefold() for x in b], autojunk=False
    )
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op == "equal" or not any(x.start() < target_span[1] and x.end() > target_span[0] for x in b[b0:b1]):
            continue
        # This test is only a structural check. The model chooses both phrases.
        for item in a[max(0, a0 - 4) : a1 + 4]:
            if item.start() < source_span[1] and item.end() > source_span[0]:
                return True
    return False


def position(source, target, raw):
    result = parse_response(raw)
    source_matches = phrase_matches(source, result["source_phrase"], ignore_case=True)
    target_matches = phrase_matches(target, result["target_phrase"], ignore_case=True)
    if not source_matches:
        raise ValueError("source_phrase is absent from caption A")
    if len(target_matches) != 1:
        raise ValueError("target_phrase must match exactly one complete span in caption B")
    target_phrase = target_matches[0].group()
    if phrase_matches(source, target_phrase, ignore_case=True):
        raise ValueError("target_phrase also appears in caption A")
    selected_target = target_matches[0].span()
    source_matches = [x for x in source_matches if near_corresponding_edit(source, target, x.span(), selected_target)]
    if not source_matches:
        raise ValueError("source and target phrases are not near the same caption edit")
    return {
        "source_phrase": source_matches[0].group(),
        "target_phrase": target_phrase,
        "source_spans": [list(item.span()) for item in source_matches],
        "target_span": list(selected_target),
    }


INSTRUCTIONS = (
    "Compare the two captions. Return a JSON array, with one entry for EACH separate visible edit, in caption "
    'order. Each entry has "source_phrase" (the visible object copied exactly from A) and "target_phrase" (the '
    "new word or short phrase copied exactly from B). Include BOTH changes when two objects change. If the "
    'target phrase appears more than once in B, include "occurrence", its 1-based occurrence in B. No other '
    "text."
)
MULTI_EXAMPLES = [
    (
        "A bicycle passes a gray barn beside a road.",
        "A tractor passes a red barn beside a road.",
        [
            {"source_phrase": "bicycle", "target_phrase": "tractor"},
            {"source_phrase": "gray barn", "target_phrase": "red"},
        ],
    ),
    (
        "A plum and a peach rest on a plate.",
        "A lime and a lime rest on a plate.",
        [
            {"source_phrase": "plum", "target_phrase": "lime", "occurrence": 1},
            {"source_phrase": "peach", "target_phrase": "lime", "occurrence": 2},
        ],
    ),
]


def edit_blocks(source, target):
    a, b = [list(re.finditer(r"\w+", caption)) for caption in (source, target)]
    matcher = SequenceMatcher(
        None, [x.group().casefold() for x in a], [x.group().casefold() for x in b], autojunk=False
    )
    return [(a, b, i, j, k, target_end) for op, i, j, k, target_end in matcher.get_opcodes() if op != "equal"]


def local_caption(text, words, left, right, previous, following):
    first, last = words[left].start(), words[right - 1].end()
    # Exclude the neighboring edit and prefer a natural clause boundary. All
    # words sent to the per-edit model come from the two input captions.
    start = words[previous - 1].end() if previous else 0
    stop = words[following].start() if following < len(words) else len(text)
    breaks = list(re.finditer(r"[.!?;,]|\b(?:and|while|beside)\b", text, re.IGNORECASE))
    start = max([start] + [hit.end() for hit in breaks if start <= hit.start() and hit.end() <= first])
    stop = min([stop] + [hit.start() for hit in breaks if last <= hit.start() < stop])
    return start, text[start:stop]


def close_to_source(words, left, right, span):
    # A preserved noun next to a changed color or an action can be the thing
    # to segment. Do not accept an unrelated word across intervening phrases.
    return any(w.start() < span[1] and span[0] < w.end() for w in words[max(0, left - 1) : right + 1])


def compare_passages(model, source, target):
    blocks = edit_blocks(source, target)
    pairs = []
    for n, (a, b, i, j, k, target_end) in enumerate(blocks):
        if j == i or k == target_end:
            raise ValueError("per-passage fallback needs a replaced source and target expression")
        ai, source_clause = local_caption(
            source, a, i, j, blocks[n - 1][3] if n else 0, blocks[n + 1][2] if n + 1 < len(blocks) else len(a)
        )
        bi, target_clause = local_caption(
            target, b, k, target_end, blocks[n - 1][5] if n else 0, blocks[n + 1][4] if n + 1 < len(blocks) else len(b)
        )
        candidates = [(ai, source_clause, bi, target_clause)]
        if j - i >= 2 and target_end - k >= 2:
            # Compound replacements contain enough original words to ask again
            # without the surrounding action or object. Never supply an answer.
            candidates.append(
                (
                    a[i].start(),
                    source[a[i].start() : a[j - 1].end()],
                    b[k].start(),
                    target[b[k].start() : b[target_end - 1].end()],
                )
            )
        for ai, source_clause, bi, target_clause in candidates:
            try:
                result = model.compare(source_clause, target_clause)
            except ValueError:
                continue
            start, stop = [x + bi for x in result["target_span"]]
            if any(x.start() < stop and start < x.end() for x in b[k:target_end]) and any(
                close_to_source(a, i, j, (lo + ai, hi + ai)) for lo, hi in result["source_spans"]
            ):
                break
        else:
            raise ValueError("model did not identify the objects in a changed passage")
        phrase = result["target_phrase"]
        hits = [x.span() for x in phrase_matches(target, phrase, ignore_case=True)]
        pairs.append(
            dict(source_phrase=result["source_phrase"], target_phrase=phrase, occurrence=hits.index((start, stop)) + 1)
        )
    return resolve(source, target, json.dumps(pairs))


def resolve(source, target, raw):
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw.strip(), re.DOTALL | re.IGNORECASE)
    pairs = json.loads(fenced.group(1) if fenced else raw.strip())
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("expected a nonempty array of changes")
    resolved = []
    blocks = edit_blocks(source, target)
    for pair in pairs:
        if not isinstance(pair, dict) or not {"source_phrase", "target_phrase"} <= pair.keys():
            raise ValueError("missing source or target object")
        a, b = pair["source_phrase"], pair["target_phrase"]
        if not all(isinstance(x, str) and x.strip() for x in (a, b)):
            raise ValueError("invalid object phrase")
        new = phrase_matches(target, b, ignore_case=True)
        occurrence = pair.get("occurrence", 1 if len(new) == 1 else None)
        if type(occurrence) is not int or not 1 <= occurrence <= len(new):
            raise ValueError("absent or ambiguous occurrence of target phrase")
        span = new[occurrence - 1]
        old = [
            hit
            for hit in phrase_matches(source, a, ignore_case=True)
            if any(
                close_to_source(aa, i, j, hit.span())
                and any(it.start() < span.end() and span.start() < it.end() for it in bb[k:target_end])
                for aa, bb, i, j, k, target_end in blocks
            )
        ]
        if len(old) != 1:
            raise ValueError("absent or ambiguous source object near this change")
        resolved.append((span.span(), old[0].group()))

    # Every changed passage must have a corresponding object, even if the model returned valid JSON.
    resolved.sort()
    if any(left[1] > right[0] for (left, _), (right, _) in zip(resolved, resolved[1:])):
        raise ValueError("overlapping changes in the target prompt")
    for _, words, _, _, left, right in blocks:
        if left < right and not any(
            start < words[right - 1].end() and words[left].start() < stop for (start, stop), _ in resolved
        ):
            raise ValueError("one or more changed passages have no model-selected phrase")
    return list(dict.fromkeys(phrase for _, phrase in resolved))


class PromptDiffer:
    """Choose visible objects in the source caption using a local instruction model."""

    def __init__(self, path, device):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                path, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32
            )
            .to(device)
            .eval()
        )

    def ask(self, source, target, system, examples, limit):
        messages = [{"role": "system", "content": system}]
        for a, b, answer in examples:
            messages.append({"role": "user", "content": utterance(a, b)})
            messages.append({"role": "assistant", "content": json.dumps(answer)})
        messages.append({"role": "user", "content": utterance(source, target)})
        encoded = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)
        output = self.model.generate(**encoded, do_sample=False, max_new_tokens=limit)
        return self.tokenizer.decode(output[0, encoded["input_ids"].shape[-1] :].cpu(), skip_special_tokens=True)

    def compare(self, source, target):
        raw = self.ask(source, target, SYSTEM_PROMPT, SINGLE_EXAMPLES, 96)
        try:
            return position(source, target, raw)
        except ValueError:
            return position(source, target, self.ask(source, target, RETRY_PROMPT, RETRY_EXAMPLES, 96))

    def objects(self, source, target, multi_object):
        if not multi_object:
            return [self.compare(source, target)["source_phrase"]]
        raw = self.ask(source, target, INSTRUCTIONS, MULTI_EXAMPLES, 256)
        try:
            return resolve(source, target, raw)
        except ValueError:
            return compare_passages(self, source, target)
