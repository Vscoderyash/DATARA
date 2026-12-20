"""Shared tokenization for extractive DATARA question answering."""


def span_input(tokenizer, question, context, answer_start=None, answer_length=None, max_length=256):
    question_ids = tokenizer.encode(question, add_special_tokens=False).ids[:60]
    separator = tokenizer.encode('\nContext: ', add_special_tokens=False).ids
    bos = tokenizer.token_to_id('[BOS]')
    prefix = ([bos] if bos is not None else []) + question_ids + separator
    encoded = tokenizer.encode(context, add_special_tokens=False)
    offsets = encoded.offsets
    room = max_length - len(prefix)
    if room < 1 or not offsets:
        return None
    start_index = end_index = None
    if answer_start is not None:
        answer_end = answer_start + answer_length
        covered = [i for i, (a, b) in enumerate(offsets) if b > answer_start and a < answer_end]
        if not covered or len(covered) > room:
            return None
        start_index, end_index = covered[0], covered[-1]
        left = max(0, min(start_index - room // 3, len(offsets) - room))
    else:
        left = 0
    right = min(len(offsets), left + room)
    ids = prefix + encoded.ids[left:right]
    context_offsets = offsets[left:right]
    if start_index is not None:
        if end_index >= right:
            return None
        start_index = len(prefix) + start_index - left
        end_index = len(prefix) + end_index - left
    return ids, len(prefix), context_offsets, start_index, end_index
