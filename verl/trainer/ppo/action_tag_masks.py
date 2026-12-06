"""Map the math environment's executed action spans to the original generated tokens."""

from bisect import bisect_left, bisect_right

import torch


def _token_ranges(tokenizer, ids, text, spans):
    """Map half-open character spans to tokens fully contained in each span."""
    if getattr(tokenizer, "is_fast", False):
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if encoded["input_ids"] == ids:
            return [
                [i for i, (a, b) in enumerate(encoded["offset_mapping"]) if start <= a < b <= end]
                for start, end in spans
            ]

    decoded = {0: "", len(ids): text}

    def prefix(n):
        if n not in decoded:
            decoded[n] = tokenizer.decode(ids[:n], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return decoded[n]

    boundaries = range(len(ids) + 1)
    ranges = []
    for start, end in spans:
        left = bisect_left(boundaries, start, key=lambda n: len(prefix(n)))
        right = bisect_right(boundaries, end, key=lambda n: len(prefix(n))) - 1
        while left < right and not text.startswith(prefix(left)):
            left += 1
        while left < right and not text.startswith(prefix(right)):
            right -= 1
        ranges.append(range(left, right))
    return ranges


def build_action_tag_masks(responses, text_actions, infos, tokenizer):
    """Return masks for the executed call, its opening, and a direct answer's opening.

    The environment reports offsets in text_actions; a terminal unexecuted
    tool request has no tool span. Shared boundary tokens are omitted, so a
    decision token never includes the first digit or code following the tag.
    """
    masks = [torch.zeros_like(responses, dtype=torch.bool) for _ in range(3)]
    special_ids = set(tokenizer.all_special_ids)
    for row, (ids, text, info) in enumerate(zip(responses.tolist(), text_actions, infos, strict=True)):
        metadata = info.get("tool_infos", {})
        if not isinstance(metadata, dict):
            continue
        names = ("tool_span", "tool_opening_span", "answer_opening_span")
        selected = [(i, metadata[name]) for i, name in enumerate(names) if name in metadata]
        if not selected:
            continue
        positions = [j for j, token in enumerate(ids) if token not in special_ids]
        ranges = _token_ranges(tokenizer, [ids[j] for j in positions], text, [span for _, span in selected])
        for (index, _), token_range in zip(selected, ranges):
            masks[index][row, [positions[j] for j in token_range]] = True
    return tuple(masks)
