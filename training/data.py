"""Corpus cleanup and source attribution helpers for DATARA training."""
import hashlib
import html
import re
from urllib.parse import urlsplit


def _clean_text(value):
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(value or "")))
    return re.sub(r"\s+", " ", text).strip()


def normalize_corpus(rows):
    """Keep usable, attributed public records and remove ID/content duplicates."""
    kept = []
    seen_ids = set()
    seen_hashes = set()
    unusable = 0
    duplicates = 0
    for raw in rows:
        item = dict(raw or {})
        title = _clean_text(item.get("title"))
        text = _clean_text(item.get("text") or item.get("summary"))
        source = _clean_text(item.get("source"))
        url = _clean_text(item.get("url"))
        try:
            parsed = urlsplit(url)
            usable_url = parsed.scheme in ("http", "https") and bool(parsed.netloc)
        except ValueError:
            usable_url = False
        if len(title) < 3 or len(text) < 80 or not source or not usable_url:
            unusable += 1
            continue
        identity = _clean_text(item.get("id"))
        content_hash = _clean_text(item.get("content_hash")) or hashlib.sha256(
            (title + text).encode("utf-8")
        ).hexdigest()
        if (identity and identity in seen_ids) or content_hash in seen_hashes:
            duplicates += 1
            continue
        if identity:
            seen_ids.add(identity)
        seen_hashes.add(content_hash)
        tags = item.get("tags", [])
        if not isinstance(tags, list):
            tags = []
        kept.append({
            "id": identity,
            "content_hash": content_hash,
            "title": title,
            "text": text,
            "source": source,
            "url": url,
            "category": _clean_text(item.get("category")),
            "collected_at": _clean_text(item.get("collected_at")),
            "tags": [_clean_text(tag) for tag in tags if _clean_text(tag)],
        })
    return kept, {"received": len(rows), "kept": len(kept), "filtered_unusable": unusable,
                  "duplicates": duplicates}
