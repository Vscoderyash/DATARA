"""Pack query-relevant source sentences into a compact, source-addressable prompt."""
import re

from api.brain import expand_concepts, terms


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def token_count(tokenizer, text):
    return len(tokenizer.encode(str(text or "")).ids)


def _tail_text(tokenizer, text, limit):
    ids = tokenizer.encode(str(text or "")).ids
    if len(ids) <= limit:
        return str(text or "")
    return tokenizer.decode(ids[-max(0, limit):]) if limit > 0 else ""


def fit_dialogue(messages, query, tokenizer, token_budget):
    """Keep the current question and the newest history inside a BPE token budget."""
    suffix = "\nAssistant:"
    budget = max(1, int(token_budget))
    query_text = str(query or "").strip()
    fixed = token_count(tokenizer, "User: " + suffix)
    query_ids = tokenizer.encode(query_text).ids
    current_limit = max(0, budget - fixed)
    if len(tokenizer.encode("User: " + query_text + suffix).ids) > budget:
        query_text = tokenizer.decode(query_ids[-current_limit:]) if current_limit else ""
    current = "User: " + query_text
    while token_count(tokenizer, current + suffix) > budget and query_text:
        query_ids = tokenizer.encode(query_text).ids
        query_text = tokenizer.decode(query_ids[1:]) if len(query_ids) > 1 else ""
        current = "User: " + query_text

    prior = []
    for message in reversed(list(messages or [])[-8:]):
        role = message.get("role", "") if isinstance(message, dict) else getattr(message, "role", "")
        content = message.get("content", "") if isinstance(message, dict) else getattr(message, "content", "")
        if role not in {"user", "assistant"} or not str(content).strip():
            continue
        line = f"{role.title()}: {str(content).strip()}"
        proposed = "\n".join([line, *reversed(prior), current]) + suffix
        if token_count(tokenizer, proposed) <= budget:
            prior.append(line)
            continue
        break
    return "\n".join([*reversed(prior), current])


def pack_evidence(items, query, tokenizer, max_prompt_tokens, prefix="", suffix=""):
    """Deduplicate and rank evidence sentences, then fit them by measured BPE size."""
    rows = list(items or [])
    baseline = "\n".join(
        f"[{index}] {item.get('title', '')}: {str(item.get('summary', ''))[:400]}"
        for index, item in enumerate(rows, 1)
    )
    baseline_tokens = token_count(tokenizer, baseline)
    query_terms, _ = expand_concepts(terms(query))
    candidates = []
    seen = set()
    for index, item in enumerate(rows, 1):
        title = str(item.get("title", "")).strip()
        title_terms = terms(title)
        summary = str(item.get("summary", "")).strip()
        for offset, raw_sentence in enumerate(_SENTENCE_SPLIT.split(summary)):
            sentence = " ".join(raw_sentence.split()).strip(" -•\t")
            sentence_terms = terms(sentence)
            if len(sentence) < 24 or not sentence_terms:
                continue
            fingerprint = re.sub(r"[^a-z0-9]+", " ", sentence.casefold()).strip()
            if not fingerprint or fingerprint in seen:
                continue
            seen.add(fingerprint)
            hits = query_terms & (sentence_terms | title_terms)
            sentence_hits = query_terms & sentence_terms
            density = len(sentence_hits) / max(1.0, len(sentence_terms) ** 0.5)
            score = 4.0 * len(sentence_hits) + 1.5 * density + 0.2 * len(hits) + 1.0 / index
            candidates.append({"source": index, "sentence": sentence, "hits": hits,
                               "score": score, "offset": offset})

    chosen = []
    covered = set()
    source_counts = {}
    remaining = list(candidates)
    budget = max(0, int(max_prompt_tokens))
    while remaining and len(chosen) < 8:
        best = max(remaining, key=lambda row: (
            row["score"] + 2.5 * len(row["hits"] - covered),
            -row["offset"], -row["source"],
        ))
        remaining.remove(best)
        if source_counts.get(best["source"], 0) >= 2:
            continue
        line = f"[{best['source']}] {best['sentence']}"
        proposed = "\n".join([*(item["line"] for item in chosen), line])
        if token_count(tokenizer, prefix + proposed + suffix) > budget:
            continue
        best["line"] = line
        chosen.append(best)
        covered.update(best["hits"])
        source_counts[best["source"]] = source_counts.get(best["source"], 0) + 1

    packed = "\n".join(item["line"] for item in chosen)
    packed_tokens = token_count(tokenizer, packed)
    prompt_tokens = token_count(tokenizer, prefix + packed + suffix)
    return {
        "text": packed,
        "stats": {
            "source_records": len(rows),
            "evidence_lines": len(chosen),
            "raw_evidence_tokens": baseline_tokens,
            "packed_evidence_tokens": packed_tokens,
            "tokens_saved": max(0, baseline_tokens - packed_tokens),
            "prompt_tokens": prompt_tokens,
            "prompt_token_limit": budget,
        },
    }
