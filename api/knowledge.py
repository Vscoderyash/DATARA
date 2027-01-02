"""Incremental, source-attributed knowledge ingestion and retrieval bridge.

Wikipedia is ingested in bounded batches; this is deliberately not a full dump
mirror. Each batch is resumable and deduplicated in the existing Turso records table.
"""
import hashlib
import hmac
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from api.brain import rank_records, select_diverse_records, terms as brain_terms, expand_concepts
from api.evidence_pack import fit_dialogue, pack_evidence
from api.collection import fetch_bytes
from api.qa_retrieval import match_question
from api.basic_math import answer_arithmetic
from api.personal import SOURCES as SOURCE_DIRECTORY

WIKI_CATEGORIES = [
    "Science", "Technology", "History", "Mathematics", "Physics",
    "Chemistry", "Biology", "Geography", "Computer_science",
    "Artificial_intelligence", "Medicine", "Economics", "Astronomy",
    "Engineering", "Environment", "Philosophy", "World_War_II",
    "India", "Literature", "Education"
]

_logger = logging.getLogger(__name__)

def _now():
    return datetime.now(timezone.utc).isoformat()


_MODEL_STOP_WORDS = {
    "about", "after", "again", "also", "because", "been", "being", "between", "both",
    "could", "does", "from", "have", "into", "more", "most", "only", "other", "over",
    "same", "should", "some", "such", "than", "that", "their", "them", "then", "there",
    "these", "they", "this", "those", "through", "under", "until", "very", "what", "when",
    "where", "which", "while", "with", "would", "your", "according", "datara", "brain",
}

_CHAT_QUERY_META_TERMS = {
    "according", "answer", "based", "brain", "concise", "datara", "evidence", "information",
    "its", "know", "knowledge", "related", "relevant", "response", "retrieved", "source",
    "sources", "using",
}


_FOLLOWUP = re.compile(
    r"\b(?:it|its|they|their|them|those|these)\b|"
    r"\b(?:tell me more|go on|continue)\b", re.I
)


def _chat_retrieval_query(query, messages=()):
    """Use recent user topics for explicit follow-ups while keeping new topics independent."""
    def ordered_terms(text):
        allowed = brain_terms(text) - _CHAT_QUERY_META_TERMS
        return list(dict.fromkeys(w for w in re.findall(r"[a-z0-9]+", text.lower()) if w in allowed))

    words = ordered_terms(query)
    if _FOLLOWUP.search(query):
        words = [word for word in words if word not in {
            "it", "its", "they", "their", "them", "those", "these", "more", "go", "continue"
        }]
        for message in reversed(list(messages)[-6:]):
            role = message.get("role") if isinstance(message, dict) else message.role
            content = message.get("content", "") if isinstance(message, dict) else message.content
            if role != "user" or content.strip() == query.strip() or _FOLLOWUP.search(content):
                continue
            previous = ordered_terms(content)
            if previous:
                words = list(dict.fromkeys(previous[:8] + words))
                break
    core_terms = set(words)
    return " ".join(words), sorted(expand_concepts(core_terms)[0])


def _model_draft_is_grounded(draft, evidence):
    """Reject short, repetitive, or evidence-free output from these tiny models."""
    if not _model_draft_is_substantive(draft):
        return False
    words = re.findall(r"[a-z0-9']+", str(draft or "").casefold())
    unique = {word for word in words if len(word) > 3 and word not in _MODEL_STOP_WORDS}
    evidence_words = {
        word for word in re.findall(r"[a-z0-9']+", str(evidence or "").casefold())
        if len(word) > 3 and word not in _MODEL_STOP_WORDS
    }
    overlap = unique & evidence_words
    if len(overlap) < max(2, min(4, round(len(unique) * 0.15))):
        return False
    return True


def _model_draft_is_substantive(draft):
    """Reject URL-only, repetitive, and otherwise empty decoder output."""
    text = str(draft or "").strip()
    if not text:
        return False
    text = re.sub(r"(?i)\b(?:https?://|www\.)\S+", " ", text)
    text = re.sub(r"\[[^\]]*\]\([^)]*\)", " ", text)
    words = re.findall(r"[a-z0-9']+", text.casefold())
    content = [word for word in words if len(word) > 3 and word not in _MODEL_STOP_WORDS]
    code_like = bool(re.search(r"(?m)^\s*(?:def|class|import|from|function|const|let|var|return)\b|```|=>|[{};]", text))
    if code_like:
        return len(words) >= 5 and len(set(words)) >= 3
    if len(content) < 5 or len(set(content)) / max(1, len(content)) < 0.55:
        return False
    trigrams = [tuple(words[index:index + 3]) for index in range(max(0, len(words) - 2))]
    return not trigrams or max(trigrams.count(item) for item in set(trigrams)) <= 2


def _extractive_brain_answer(items, query=""):
    """Return readable sourced excerpts when a compact model draft is not grounded."""
    if items and items[0].get("question_match"):
        return f"[1] {items[0].get('summary', '').strip()}"
    wanted = set(expand_concepts(brain_terms(query))[0]) if query else set()
    lines = []
    for index, item in enumerate(items[:2], 1):
        summary = str(item.get("summary", "")).strip()
        sentences = re.split(r"(?<=[.!?])\s+", summary)
        if wanted and sentences:
            ordered = sorted(enumerate(sentences), key=lambda pair: (
                len(wanted & brain_terms(pair[1])) / max(1, len(brain_terms(pair[1]))) ** 0.5,
                -pair[0]), reverse=True)
            sentences = [sentence for _, sentence in ordered]
        excerpt = " ".join(sentences[:1 if wanted else 2]).strip()[:320]
        if excerpt:
            lines.append(f"[{index}] {item.get('title', 'DATARA Brain record')}: {excerpt}")
    if not lines:
        return "I don't have enough readable information in DATARA's Brain to answer that yet. Try a more specific question or add data about this topic."
    return "Here is the closest answer I found in DATARA's Brain:\n\n" + "\n\n".join(lines)

def _conn(ns, seed_sources=False, ensure_schema=True):
    if not ns["turso_configured"]():
        raise RuntimeError("Durable Turso storage is required for the knowledge collector.")
    c = ns["turso_connect"]()
    if not ensure_schema:
        return c
    ns["ensure_turso_schema"](c)
    c.execute("""CREATE TABLE IF NOT EXISTS datara_ingestion_state(
      state_key TEXT PRIMARY KEY,state_value TEXT NOT NULL,updated_at TEXT NOT NULL)""")
    c.execute("""CREATE TABLE IF NOT EXISTS datara_shared_sources(
      source_name TEXT PRIMARY KEY,url TEXT NOT NULL,category TEXT NOT NULL,source_type TEXT NOT NULL,
      status TEXT NOT NULL DEFAULT 'not_checked',checked_at TEXT,item_count INTEGER NOT NULL DEFAULT 0,error TEXT)""")
    c.execute("""CREATE TABLE IF NOT EXISTS datara_ingestion_events(
      id INTEGER PRIMARY KEY AUTOINCREMENT,source TEXT NOT NULL,status TEXT NOT NULL,
      fetched INTEGER NOT NULL DEFAULT 0,added INTEGER NOT NULL DEFAULT 0,
      message TEXT,created_at TEXT NOT NULL)""")
    if seed_sources:
        existing_count = c.execute("SELECT COUNT(*) FROM datara_shared_sources").fetchone()[0]
        if existing_count < len(SOURCE_DIRECTORY):
            for source in SOURCE_DIRECTORY:
                source_type = "topic_search" if source["name"].startswith("Google News:") else "publisher_rss"
                c.execute("""INSERT OR IGNORE INTO datara_shared_sources(source_name,url,category,source_type)
                  VALUES(?,?,?,?)""", [source["name"], source["url"], source["category"], source_type])
    c.commit()
    return c

def _state(c, key, default=""):
    row = c.execute("SELECT state_value FROM datara_ingestion_state WHERE state_key=?", [key]).fetchone()
    return row[0] if row else default

def _set_state(c, key, value):
    c.execute("""INSERT INTO datara_ingestion_state(state_key,state_value,updated_at)
      VALUES(?,?,?) ON CONFLICT(state_key) DO UPDATE SET
      state_value=excluded.state_value,updated_at=excluded.updated_at""", [key, str(value), _now()])


def claim_rate_limit(ns, state_key, interval_seconds):
    """Atomically enforce a shared cooldown using the existing Turso state table."""
    now = int(time.time())
    c = _conn(ns)
    try:
        claimed = c.execute("""INSERT INTO datara_ingestion_state(state_key,state_value,updated_at)
          VALUES(?,?,?) ON CONFLICT(state_key) DO UPDATE SET
          state_value=excluded.state_value,updated_at=excluded.updated_at
          WHERE CAST(datara_ingestion_state.state_value AS INTEGER)<=?
          RETURNING state_value""", [state_key, str(now), _now(), now - max(1, int(interval_seconds))]).fetchone()
        c.commit()
        return bool(claimed)
    finally:
        c.close()


def claim_collection_lease(ns, lease_seconds=180):
    """Claim the shared ingestion lease or return None when another run owns it."""
    now = int(time.time())
    lease_until = str(now + max(30, int(lease_seconds)))
    c = _conn(ns)
    try:
        claimed = c.execute("""INSERT INTO datara_ingestion_state(state_key,state_value,updated_at)
          VALUES('shared_collection_lease',?,?) ON CONFLICT(state_key) DO UPDATE SET
          state_value=excluded.state_value,updated_at=excluded.updated_at
          WHERE CAST(datara_ingestion_state.state_value AS INTEGER)<=?
          RETURNING state_value""", [lease_until, _now(), now]).fetchone()
        c.commit()
        return claimed[0] if claimed else None
    finally:
        c.close()


def release_collection_lease(ns, lease_value):
    """Release only the lease value claimed by this invocation."""
    if not lease_value:
        return
    c = _conn(ns)
    try:
        c.execute("DELETE FROM datara_ingestion_state WHERE state_key='shared_collection_lease' AND state_value=?",
                  [str(lease_value)])
        c.commit()
    finally:
        c.close()


def _dedupe_records(c, items):
    """Filter exact IDs and content already persisted or repeated in this batch."""
    ids = sorted({item.get("id") for item in items if item.get("id")})
    hashes = sorted({item.get("content_hash") for item in items if item.get("content_hash")})
    conditions = []
    args = []
    if ids:
        conditions.append("id IN (" + ",".join("?" for _ in ids) + ")")
        args.extend(ids)
    if hashes:
        conditions.append("content_hash IN (" + ",".join("?" for _ in hashes) + ")")
        args.extend(hashes)
    existing = {}
    seen_hashes = set()
    if conditions:
        rows = c.execute("SELECT id,content_hash FROM records WHERE " + " OR ".join(conditions), args).fetchall()
        existing = {row[0]: row[1] for row in rows}
        seen_hashes = {row[1] for row in rows if row[1]}
    seen_ids = set()
    unique_items = []
    for item in items:
        record_id = item.get("id")
        content_hash = item.get("content_hash")
        if not record_id or record_id in seen_ids:
            continue
        seen_ids.add(record_id)
        if existing.get(record_id) == content_hash and content_hash:
            continue
        if content_hash and content_hash in seen_hashes:
            continue
        unique_items.append(item)
        if content_hash:
            seen_hashes.add(content_hash)
    added = sum(1 for item in unique_items if item.get("id") not in existing)
    return unique_items, added

def collect_wikipedia_batch(ns, limit=35):
    """Fetch outside a DB session; use short-lived connections only for SQL work."""
    c = None
    run_id = None
    category = "unknown"
    try:
        c = _conn(ns)
        index = int(_state(c, "wiki_category_index", "0")) % len(WIKI_CATEGORIES)
        category = WIKI_CATEGORIES[index]
        cont = _state(c, "wiki_continue", "")
        params = {
            "action":"query", "format":"json", "formatversion":"2",
            "generator":"categorymembers", "gcmtitle":"Category:" + category.replace("_"," "),
            "gcmtype":"page", "gcmlimit":str(max(1,min(limit,50))),
            "prop":"extracts|info", "exintro":"1", "explaintext":"1", "inprop":"url"
        }
        if cont:
            try: params.update(json.loads(cont))
            except Exception: params["gcmcontinue"] = cont
        run_id = c.execute(
            "INSERT INTO datara_ingestion_events(source,status,fetched,added,message,created_at) VALUES(?,?,?,?,?,?)",
            ["Wikipedia · " + category, "running", 0, 0, "Fetching category batch", _now()]
        ).lastrowid
        c.commit()
        c.close()
        c = None

        req = Request("https://en.wikipedia.org/w/api.php?" + urlencode(params),
          headers={"User-Agent":"DATARA/2.2 (https://datara-xi.vercel.app/; public knowledge index)"})
        payload = json.loads(fetch_bytes(req, timeout=8, max_bytes=2_500_000).decode("utf-8"))
        pages = payload.get("query",{}).get("pages",[]) or []
        items = []
        for page in pages:
            title = ns["clean"](page.get("title",""))
            summary = ns["clean"](page.get("extract",""))[:5000]
            url = page.get("fullurl") or ("https://en.wikipedia.org/wiki/" + title.replace(" ","_"))
            if not title or not summary:
                continue
            page_id = str(page.get("pageid") or title)
            rid = hashlib.sha256(("wikipedia:" + page_id).encode()).hexdigest()[:32]
            items.append({
              "id":rid,"title":title,"summary":summary,"url":url,
              "source":"Wikipedia","category":category.replace("_"," "),
              "published":"","collected_at":_now(),"quality_score":85,
              "content_hash":hashlib.sha256((title+summary).encode()).hexdigest(),
              "tags":[category.lower().replace("_"," "),"wikipedia"]
            })

        c = _conn(ns)
        unique_items, added = _dedupe_records(c, items)
        saved = ns["persist_records"](unique_items, conn=c)
        next_tokens = payload.get("continue",{})
        if saved and next_tokens:
            _set_state(c, "wiki_continue", json.dumps(next_tokens))
        elif saved:
            _set_state(c, "wiki_continue", "")
            _set_state(c, "wiki_category_index", (index + 1) % len(WIKI_CATEGORIES))
        _set_state(c, "wiki_last_category", category)
        _set_state(c, "wiki_last_fetched", len(items))
        _set_state(c, "wiki_last_added", added if saved else 0)
        _set_state(c, "wiki_last_at", _now())
        c.execute("UPDATE datara_ingestion_events SET status=?,fetched=?,added=?,message=? WHERE id=?",
          ["healthy" if saved else "storage_error", len(items), added if saved else 0,
           "Resumable category batch" if saved else "Turso persistence failed", run_id])
        c.commit()
        return {"source":"Wikipedia","category":category,"fetched":len(items),
                "added":added if saved else 0,"persisted":bool(saved),
                "has_more_in_category":bool(next_tokens),"collected_at":_now()}
    except Exception as exc:
        message = (ns["clean"](exc) or type(exc).__name__)[:180]
        if c is not None:
            try: c.close()
            except Exception: pass
            c = None
        try:
            c = _conn(ns)
            if run_id is not None:
                c.execute("UPDATE datara_ingestion_events SET status=?,message=? WHERE id=?",
                          ["error", message, run_id])
            else:
                c.execute("INSERT INTO datara_ingestion_events(source,status,fetched,added,message,created_at) VALUES(?,?,?,?,?,?)",
                          ["Wikipedia","error",0,0,message,_now()])
            c.commit()
        except Exception:
            pass
        return {"source":"Wikipedia","category":category,"fetched":0,"added":0,
                "persisted":False,"error":message}
    finally:
        if c is not None:
            try: c.close()
            except Exception: pass


def collect_source_batch(ns, limit=5):
    """Fetch feeds without an open DB session, then persist in one short batch."""
    c = None
    run_id = None
    fetched = 0
    added = 0
    errors = []
    try:
        c = _conn(ns, seed_sources=True)
        cursor = int(_state(c, "shared_source_cursor", "0")) % len(SOURCE_DIRECTORY)
        batch = [SOURCE_DIRECTORY[(cursor + i) % len(SOURCE_DIRECTORY)]
                 for i in range(min(max(1, int(limit)), len(SOURCE_DIRECTORY)))]
        run_id = c.execute(
            "INSERT INTO datara_ingestion_events(source,status,fetched,added,message,created_at) VALUES(?,?,?,?,?,?)",
            ["Source registry", "running", 0, 0, "Checking " + str(len(batch)) + " configured streams", _now()]
        ).lastrowid
        c.commit()
        c.close()
        c = None

        fetched_by_source = []
        for source in batch:
            try:
                items = ns["parse_feed"](source, timeout=6)
                fetched_by_source.append((source, items))
                fetched += len(items)
            except Exception as exc:
                message = (ns["clean"](exc) or type(exc).__name__)[:180]
                errors.append({"source": source["name"], "error": message})

        all_items = [item for _, items in fetched_by_source for item in items]
        c = _conn(ns)
        unique_items, new_count = _dedupe_records(c, all_items)
        saved = ns["persist_records"](unique_items, conn=c) if unique_items else True
        if saved:
            added = new_count
        else:
            for source, _ in fetched_by_source:
                errors.append({"source": source["name"], "error": "Turso persistence failed"})

        error_names = {item["source"] for item in errors}
        healthy_count = 0
        for source, items in fetched_by_source:
            if source["name"] in error_names or not saved:
                message = next((x["error"] for x in errors if x["source"] == source["name"]),
                               "Turso persistence failed")
                c.execute("UPDATE datara_shared_sources SET status='error',checked_at=?,error=? WHERE source_name=?",
                          [_now(), message, source["name"]])
            else:
                healthy_count += 1
                c.execute("UPDATE datara_shared_sources SET status='healthy',checked_at=?,item_count=?,error=NULL WHERE source_name=?",
                          [_now(), len(items), source["name"]])
        for item in errors:
            if item["source"] not in {source["name"] for source, _ in fetched_by_source}:
                c.execute("UPDATE datara_shared_sources SET status='error',checked_at=?,error=? WHERE source_name=?",
                          [_now(), item["error"], item["source"]])

        failed_offsets = []
        for offset, source in enumerate(batch):
            retry_key = "source_retry_" + hashlib.sha256(source["name"].encode("utf-8")).hexdigest()[:20]
            if source["name"] in error_names:
                failures = int(_state(c, retry_key, "0")) + 1
                if failures <= 2:
                    _set_state(c, retry_key, failures)
                    failed_offsets.append(offset)
                else:
                    # After two scheduled retries, let the cursor move and revisit next cycle.
                    _set_state(c, retry_key, 0)
            else:
                _set_state(c, retry_key, 0)
        next_cursor = ((cursor + min(failed_offsets)) % len(SOURCE_DIRECTORY)
                       if failed_offsets else (cursor + len(batch)) % len(SOURCE_DIRECTORY))
        _set_state(c, "shared_source_cursor", next_cursor)
        status = "healthy" if not errors else ("partial_error" if healthy_count else "error")
        message = str(healthy_count) + "/" + str(len(batch)) + " streams healthy"
        if errors:
            message += "; " + str(len(errors)) + " failed"
        c.execute("UPDATE datara_ingestion_events SET status=?,fetched=?,added=?,message=? WHERE id=?",
                  [status, fetched, added, message, run_id])
        c.commit()
        return {"attempted":len(batch),"fetched":fetched,"added":added,
                "next_cursor":next_cursor,"status":status,"errors":errors}
    except Exception as exc:
        message = (ns["clean"](exc) or type(exc).__name__)[:180]
        if c is not None:
            try: c.close()
            except Exception: pass
            c = None
        try:
            c = _conn(ns)
            if run_id is not None:
                c.execute("UPDATE datara_ingestion_events SET status='error',message=? WHERE id=?",
                          [message, run_id])
                c.commit()
        except Exception:
            pass
        return {"attempted":0,"fetched":fetched,"added":0,"status":"error","errors":errors+[{"source":"Source registry","error":message}]}
    finally:
        if c is not None:
            try: c.close()
            except Exception: pass


def source_registry(ns):
    c = _conn(ns, seed_sources=True)
    try:
        rows = c.execute("SELECT source_name,url,category,source_type,status,checked_at,item_count,error FROM datara_shared_sources ORDER BY source_type,category,source_name").fetchall()
        return {"count":len(SOURCE_DIRECTORY),
                "publisher_rss":sum(1 for x in SOURCE_DIRECTORY if not x["name"].startswith("Google News:")),
                "topic_search":sum(1 for x in SOURCE_DIRECTORY if x["name"].startswith("Google News:")),
                "sources":[dict(zip(["name","url","category","type","status","checked_at","items","error"],row)) for row in rows]}
    finally:
        c.close()


def ingestion_status(ns):
    result = {"pipeline":"incremental","wikipedia_categories":len(WIKI_CATEGORIES),
      "wikipedia_batch_size":35,"configured_source_streams":len(SOURCE_DIRECTORY),
      "publisher_rss_sources":sum(1 for x in SOURCE_DIRECTORY if not x["name"].startswith("Google News:")),
      "topic_search_streams":sum(1 for x in SOURCE_DIRECTORY if x["name"].startswith("Google News:")),
      "coverage_status":"105_feed_streams_configured",
      "schedule":{"provider":"Vercel Cron and optional GitHub Actions","expression":"0 3 * * *; */5 * * * *",
        "interval":"daily on Vercel; every 5 minutes through GitHub Actions when its secret is configured",
        "timezone":"UTC","note":"GitHub Actions requires DATARA_COLLECTION_ENABLED=true and DATARA_CRON_SECRET; scheduled runs are best-effort and can be delayed or dropped."},
      "cron_secret_configured":bool(os.getenv("CRON_SECRET")),
      "note":"The registry contains publisher RSS feeds and Google News topic searches, not 105 independent publishers or unrestricted Google Search. Wikipedia extracts are incremental, not a complete dump."}
    if not ns["turso_configured"]():
        result["storage"]="runtime-memory"
        return result
    # This endpoint is polled frequently: skip schema DDL and source seeding.
    c = _conn(ns, seed_sources=False, ensure_schema=False)
    try:
        total = c.execute("SELECT COUNT(*) FROM records").fetchone()[0]
        wiki = c.execute("SELECT COUNT(*) FROM records WHERE source='Wikipedia'").fetchone()[0]
        event_fields = "source,status,fetched,added,created_at,message"
        last = c.execute("SELECT " + event_fields + " FROM datara_ingestion_events ORDER BY id DESC LIMIT 1").fetchone()
        last_wikipedia = c.execute("SELECT " + event_fields + " FROM datara_ingestion_events WHERE source LIKE 'Wikipedia%' ORDER BY id DESC LIMIT 1").fetchone()
        last_sources = c.execute("SELECT " + event_fields + " FROM datara_ingestion_events WHERE source='Source registry' ORDER BY id DESC LIMIT 1").fetchone()
        try:
            last_run_row = c.execute("SELECT state_value FROM datara_ingestion_state WHERE state_key='shared_last_run'").fetchone()
            last_run = json.loads(last_run_row[0]) if last_run_row else None
        except Exception:
            last_run = None
        recent_errors = c.execute("""SELECT source_name,error,checked_at FROM datara_shared_sources
          WHERE status='error' AND error IS NOT NULL ORDER BY checked_at DESC LIMIT 5""").fetchall()
        source_counts = c.execute("""SELECT source_type,COUNT(*),
          SUM(CASE WHEN status!='not_checked' THEN 1 ELSE 0 END),
          SUM(CASE WHEN status='healthy' THEN 1 ELSE 0 END),
          SUM(CASE WHEN status='error' THEN 1 ELSE 0 END)
          FROM datara_shared_sources GROUP BY source_type""").fetchall()
        checked = sum(int(x[2] or 0) for x in source_counts)
        healthy = sum(int(x[3] or 0) for x in source_counts)
        failed = sum(int(x[4] or 0) for x in source_counts)
        result.update({"storage":"turso","total_records":total,"wikipedia_records":wiki,
          "source_registry":{"total":len(SOURCE_DIRECTORY),"publisher_rss":sum(1 for x in SOURCE_DIRECTORY if not x["name"].startswith("Google News:")),"topic_search":sum(1 for x in SOURCE_DIRECTORY if x["name"].startswith("Google News:")),"checked":checked,"healthy":healthy,"errors":failed,"not_checked":len(SOURCE_DIRECTORY)-checked},
          "last_event":dict(zip(["source","status","fetched","added","at","message"],last)) if last else None,
          "last_wikipedia_event":dict(zip(["source","status","fetched","added","at","message"],last_wikipedia)) if last_wikipedia else None,
          "last_source_event":dict(zip(["source","status","fetched","added","at","message"],last_sources)) if last_sources else None,
          "last_run":last_run,
          "recent_errors":[dict(zip(["source","error","at"],row)) for row in recent_errors]})
        return result
    finally:
        c.close()

def attach_knowledge_routes(app, ns):
    from fastapi import Header, HTTPException, Query
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel, Field
    from pathlib import Path

    project_root = Path(__file__).resolve().parent.parent
    model_root = project_root / "models"

    @app.get("/api/ingestion/status")
    def get_ingestion_status():
        try:
            return ingestion_status(ns)
        except Exception as exc:
            raise HTTPException(503, ns["clean"](exc)[:180])

    @app.get("/api/sources/registry")
    def get_source_registry():
        try:
            return source_registry(ns)
        except Exception as exc:
            raise HTTPException(503, ns["clean"](exc)[:180])

    @app.post("/api/ingestion/sources")
    def ingest_source_batch(authorization: str = Header(default="")):
        secret = os.getenv("CRON_SECRET", "")
        if not secret or not hmac.compare_digest(authorization, "Bearer " + secret):
            raise HTTPException(401, "Unauthorized")
        try:
            lease = claim_collection_lease(ns)
        except Exception as exc:
            raise HTTPException(503, "Shared collection is unavailable because durable storage could not enforce its concurrency limit.") from exc
        if not lease:
            raise HTTPException(429, "A shared collection run is already in progress. Try again shortly.")
        try:
            return collect_source_batch(ns, limit=5)
        except Exception as exc:
            raise HTTPException(503, ns["clean"](exc)[:180])
        finally:
            release_collection_lease(ns, lease)

    @app.post("/api/ingestion/wikipedia")
    def ingest_wikipedia(authorization: str = Header(default="")):
        # Vercel Cron is authorized with CRON_SECRET. The public dashboard has no
        # access to that secret, so allow manual batches through a durable,
        # global cooldown instead of asking the browser to expose an admin token.
        secret = os.getenv("CRON_SECRET", "")
        cron_authorized = bool(secret and hmac.compare_digest(authorization, "Bearer " + secret))
        try:
            lease = claim_collection_lease(ns)
        except Exception as exc:
            raise HTTPException(503, "Wikipedia collection is unavailable because durable storage could not enforce its concurrency limit.") from exc
        if not lease:
            raise HTTPException(429, "A shared collection run is already in progress. Try again shortly.")
        if not cron_authorized:
            cooldown_seconds = 900
            state_key = "public_wikipedia_last_started"
            try:
                if not claim_rate_limit(ns, state_key, cooldown_seconds):
                    raise HTTPException(429, "A Wikipedia batch was recently started. Try again in about 15 minutes.", headers={"Retry-After":str(cooldown_seconds)})
            except HTTPException as exc:
                release_collection_lease(ns, lease)
                raise exc
            except Exception as exc:
                release_collection_lease(ns, lease)
                raise HTTPException(503, "Wikipedia collection is unavailable because shared Turso storage could not enforce its safety limit.") from exc
        # Match the scheduled batch size and keep manual runs bounded.
        try:
            result = collect_wikipedia_batch(ns, limit=12)
            if result.get("error"):
                raise HTTPException(503, result["error"])
            return result
        finally:
            release_collection_lease(ns, lease)

    @app.get("/api/brain/corpus")
    def export_brain_corpus(
        authorization: str = Header(default=""),
        limit: int = Query(200, ge=1, le=200),
        cursor: str = Query("0", max_length=24),
        cursor_end: str = Query("", max_length=24),
        snapshot_at: str = Query("", max_length=80),
        source: str = Query("", max_length=80),
    ):
        """Export bounded, authenticated pages of the already-public Brain records."""
        from api.personal import user_from_header
        user_id = user_from_header(authorization)
        export_key = "corpus_api_" + hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:32]
        try:
            if not claim_rate_limit(ns, export_key, 1):
                raise HTTPException(429, "Wait one second before requesting the next corpus page.",
                                    headers={"Retry-After": "1"})
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, "DATARA could not enforce the corpus export rate limit.") from exc
        try:
            after = int(cursor or "0")
            if after < 0:
                raise ValueError("negative cursor")
            conn = ns["turso_connect"]()
        except ValueError as exc:
            raise HTTPException(400, "The corpus cursor must be a non-negative integer.") from exc
        except Exception as exc:
            raise HTTPException(503, "The shared DATARA Brain is unavailable.") from exc
        try:
            if cursor_end:
                try:
                    end = int(cursor_end)
                    if end < 0:
                        raise ValueError
                except ValueError as exc:
                    raise HTTPException(400, "The corpus snapshot cursor is invalid.") from exc
            else:
                end = int(conn.execute("SELECT COALESCE(MAX(rowid),0) FROM records").fetchone()[0])
            if source.strip():
                total = int(conn.execute(
                    "SELECT COUNT(*) FROM records WHERE rowid<=? AND lower(source)=?",
                    [end, source.strip().lower()],
                ).fetchone()[0])
                rows = conn.execute(
                    "SELECT rowid,id,title,summary,url,source,category,published,collected_at,quality_score,content_hash,tags_json "
                    "FROM records WHERE rowid>? AND rowid<=? AND lower(source)=? ORDER BY rowid LIMIT ?",
                    [after, end, source.strip().lower(), limit],
                ).fetchall()
            else:
                total = int(conn.execute("SELECT COUNT(*) FROM records WHERE rowid<=?", [end]).fetchone()[0])
                rows = conn.execute(
                    "SELECT rowid,id,title,summary,url,source,category,published,collected_at,quality_score,content_hash,tags_json "
                    "FROM records WHERE rowid>? AND rowid<=? ORDER BY rowid LIMIT ?",
                    [after, end, limit],
                ).fetchall()
            items = []
            for row in rows:
                item = ns["record_from_row"](row[1:])
                items.append({
                    "id": item.get("id", ""), "content_hash": item.get("content_hash", ""),
                    "title": item.get("title", ""), "text": item.get("summary", ""),
                    "source": item.get("source", ""), "url": item.get("url", ""),
                    "category": item.get("category", ""), "collected_at": item.get("collected_at", ""),
                    "quality_score": item.get("quality_score", 0), "tags": item.get("tags", []),
                })
            next_cursor = str(rows[-1][0]) if len(rows) == limit else None
            return {
                "items": items, "total": total, "limit": limit,
                "next_cursor": next_cursor, "cursor_end": str(end),
                "snapshot_at": snapshot_at or _now(), "source": source.strip() or None,
            }
        finally:
            conn.close()

    @app.get("/mcp/v1/models")
    @app.get("/v1/models")
    def datara_models():
        data = [{"id": "datara-brain", "object": "model", "owned_by": "datara",
                 "description": "Retrieval-only access to the shared DATARA Brain."}]
        for name in ("datara-100k", "datara-500k", "datara-1m", "datara-coder-1m", "datara-coder-5m", "datara-coder-10m", "datara-phase2"):
            manifest_file = model_root / name / "manifest.json"
            checkpoint_file = model_root / name / "weights.npz"
            checkpoint_parts = list((model_root / name).glob("weights.npz.part-*"))
            tokenizer_file = model_root / name / "tokenizer.json"
            if not (manifest_file.is_file() and (checkpoint_file.is_file() or checkpoint_parts)
                    and tokenizer_file.is_file()):
                continue
            try:
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                if manifest.get("id") != name or manifest.get("status") != "trained":
                    continue
                data.append({
                    "id": name, "object": "model", "owned_by": "datara",
                    "parameter_count": manifest.get("parameter_count"),
                    "architecture": manifest.get("architecture"),
                    "created_at": manifest.get("created_at"),
                    "training": manifest.get("training", {}),
                })
            except (OSError, ValueError):
                continue
        return {"object": "list", "data": data}

    class RetrievalMessage(BaseModel):
        role: str = Field(max_length=24)
        content: str = Field(max_length=8000)

    class RetrievalRequest(BaseModel):
        model: str = "datara-1m"
        messages: list[RetrievalMessage] = Field(min_length=1, max_length=50)
        max_tokens: int = Field(default=96, ge=1, description="Requested output tokens; DATARA uses at most 128.")
        temperature: float = Field(default=0.2, ge=0, le=1.5)
        stream: bool = False

    @app.post("/mcp/v1/chat/completions")
    @app.post("/v1/chat/completions")
    def retrieval_chat(body: RetrievalRequest, authorization: str = Header(default="")):
        # Keys created in DATARA's Connect page authorize shared Brain inference.
        from api.personal import jarvis_session_from_header, user_from_header
        try:
            if authorization.startswith("Bearer dta_"):
                jarvis_session = jarvis_session_from_header(authorization)
                user_id = jarvis_session["user_id"]
                if body.model != jarvis_session["model"]:
                    raise HTTPException(403, "This JARVIS connection is limited to the DATARA model selected when it was connected.")
                output_tokens = min(int(jarvis_session["max_tokens"]), 128)
                generation_temperature = float(jarvis_session["temperature"])
            else:
                user_id = user_from_header(authorization)
                output_tokens = min(body.max_tokens, 128)
                generation_temperature = body.temperature
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, "DATARA key validation is temporarily unavailable.") from exc
        key_state = "chat_api_" + hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:32]
        try:
            if not claim_rate_limit(ns, key_state, 1):
                raise HTTPException(429, "This DATARA key is sending requests too quickly. Retry in one second.",
                                    headers={"Retry-After": "1"})
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, "DATARA could not enforce the API key rate limit.") from exc

        query = next((m.content for m in reversed(body.messages) if m.role == "user"), "").strip()
        if not query:
            raise HTTPException(400, "A user message is required.")
        allowed_models = {"datara-brain", "datara-100k", "datara-500k", "datara-1m", "datara-coder-1m", "datara-coder-5m", "datara-coder-10m", "datara-phase2"}
        if body.model not in allowed_models:
            raise HTTPException(404, "Unknown DATARA model. Request GET /v1/models for the available model IDs.")
        retrieval_query, query_terms = _chat_retrieval_query(query, body.messages)
        from api.conversation import conversational_answer
        conversation = conversational_answer(query, body.messages)
        calculation = answer_arithmetic(query) if conversation is None else None
        direct_answer = conversation is not None or calculation is not None
        candidates = [] if direct_answer else ns["search_database"](query_terms, limit=500)
        if candidates is None:
            candidates = list(ns["records"].values())
        ranked = rank_records(retrieval_query, candidates or [], limit=12)
        if not ranked and not direct_answer:
            ranked = rank_records(retrieval_query, ns["load_records"](limit=200), limit=12)
        selected = select_diverse_records(ranked, limit=3)
        matched_question = None if direct_answer else match_question(retrieval_query, query)
        if matched_question:
            selected = [matched_question] + [row for row in selected
                if row.get("url") != matched_question.get("url")][:2]
        elif not direct_answer:
            from api.wiki_search import search_wikipedia
            live = search_wikipedia(retrieval_query or query)
            if live:
                selected = (live + [row for row in selected
                                    if row.get("url") not in {p["url"] for p in live}])[:3]
        sources = [{"index": i, "title": item.get("title", ""), "source": item.get("source", ""),
                    "url": item.get("url", ""), "category": item.get("category", "")}
                   for i, item in enumerate(selected, 1)]
        model_parameters = None
        model_requested = False
        model_architecture = None
        model_tokenizer = None
        context_pack = None
        if conversation is not None:
            answer = conversation
        elif calculation is not None:
            answer = calculation
        elif not selected and body.model not in {"datara-coder-1m", "datara-coder-5m", "datara-coder-10m"}:
            answer = "DATARA's Brain has no matching source records for this question yet. Try a topic from the current indexed dataset or collect more data."
        elif body.model == "datara-brain":
            context = [f"[{i}] {item.get('title','')} — {item.get('summary','')}"
                       for i, item in enumerate(selected, 1)]
            answer = "DATARA Brain retrieved these source records:\n\n" + "\n\n".join(context)
        else:
            evidence = "\n".join(
                f"[{i}] {item.get('title','')}: {str(item.get('summary',''))[:400]}"
                for i, item in enumerate(selected, 1)
            )
            history = "\n".join(
                ("User: " if message.role == "user" else "Assistant: ") + message.content[:300]
                for message in body.messages[-4:]
                if message.role in ("user", "assistant")
            )
            if body.model in {"datara-coder-1m", "datara-coder-5m", "datara-coder-10m"}:
                dialogue = []
                for message in body.messages[-8:]:
                    speaker = "User" if message.role == "user" else "Assistant"
                    dialogue.append(f"{speaker}: {message.content}")
                prompt = "\n".join(dialogue)
                if evidence:
                    prompt += f"\nDATARA Brain evidence:\n{evidence}\n"
                prompt += "\nAssistant:"
            else:
                prompt = (
                    "Answer as DATARA, using only the supplied Brain evidence. Be concise. "
                    "If evidence does not support an answer, say what is missing.\n"
                    f"Brain evidence:\n{evidence}\nConversation:\n{history}\nAssistant:"
                )
            try:
                from training.inference import MODEL_CONFIGS, extract_sentence, generate_text, load_model
                _, model_tokenizer, manifest = load_model(body.model)
                model_parameters = manifest.get("parameter_count")
                model_architecture = manifest.get("architecture")
            except FileNotFoundError as exc:
                raise HTTPException(503, f"The {body.model} model is not deployed yet.") from exc
            except Exception as exc:
                _logger.exception("DATARA model load failed for %s", body.model)
                error_type = type(exc).__name__
                if isinstance(exc, ModuleNotFoundError) and exc.name:
                    error_type += f": {exc.name}"
                raise HTTPException(503, f"DATARA could not load the selected trained model ({error_type}).") from exc
            if body.model in {"datara-coder-1m", "datara-coder-5m", "datara-coder-10m"}:
                context_limit = MODEL_CONFIGS[body.model]["max_seq_len"]
                input_limit = max(1, context_limit - min(output_tokens, context_limit - 1) - 1)
                latest_user = max((i for i, message in enumerate(body.messages) if message.role == "user"), default=len(body.messages) - 1)
                dialogue = fit_dialogue(body.messages[:latest_user], query, model_tokenizer,
                                        max(1, input_limit * 2 // 3))
                prefix = dialogue + ("\nDATARA Brain evidence:\n" if selected else "")
                suffix = "\nAssistant:"
                packed = pack_evidence(selected, retrieval_query, model_tokenizer,
                                       input_limit, prefix=prefix, suffix=suffix)
                evidence = packed["text"]
                prompt = prefix + evidence + suffix
                context_pack = packed["stats"]
            model_requested = True

        def resolve_answer():
            if not model_requested:
                return answer, False, None
            if model_architecture == "extractive_qa":
                sentence = extract_sentence(body.model, query, evidence or str(selected[0].get("summary", "")), output_tokens)
                query_words = brain_terms(retrieval_query)
                if sentence and (selected[0].get("question_match") or
                                 not query_words or query_words & brain_terms(sentence + " " + selected[0].get("title", ""))):
                    return f"[1] {sentence}", False, None
                return _extractive_brain_answer(selected, retrieval_query), False, "retrieval_excerpt"
            candidate = generate_text(body.model, prompt, output_tokens, generation_temperature).strip()
            if model_architecture == "decoder_lm":
                code_like = bool(re.search(r"(?m)^\s*(?:def|class|import|from|function|const|let|var|return)\b|```|=>|[{};]", candidate))
                usable = _model_draft_is_substantive(candidate)
                grounded = not evidence or code_like or _model_draft_is_grounded(candidate, evidence)
                if usable and grounded:
                    return candidate, True, None
                return _extractive_brain_answer(selected, retrieval_query), False, "retrieval_excerpt"
            if _model_draft_is_grounded(candidate, evidence):
                return candidate, True, None
            return _extractive_brain_answer(selected, retrieval_query), False, "retrieval_excerpt"

        def append_sources(text):
            if not sources:
                return text
            footer = "\n\nSources:\n" + "\n".join(
                f"[{item['index']}] {item['title']} — {item['url']}" for item in sources
            )
            return (text.strip() + footer) if text and text.strip() else footer.strip()

        now = int(time.time())
        completion_id = "chatcmpl-datara-" + str(now)
        if body.stream:
            def stream_chunks():
                yield "data: " + json.dumps({"id": completion_id, "object": "chat.completion.chunk",
                    "created": now, "model": body.model,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    "datara": {"context_pack": context_pack}},
                    separators=(",", ":")) + "\n\n"
                resolved, _, _ = resolve_answer()
                final_text = append_sources(resolved)
                for start in range(0, len(final_text), 96):
                    piece = final_text[start:start + 96]
                    chunk = {"id": completion_id, "object": "chat.completion.chunk", "created": now,
                             "model": body.model, "choices": [{"index": 0,
                             "delta": {"content": piece}, "finish_reason": None}]}
                    yield "data: " + json.dumps(chunk, ensure_ascii=False, separators=(",", ":")) + "\n\n"
                final = {"id":completion_id,"object":"chat.completion.chunk","created":now,
                  "model":body.model,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}
                yield "data: " + json.dumps(final, separators=(",",":")) + "\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(stream_chunks(), media_type="text/event-stream",
              headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})
        answer, model_generated, generation_fallback = resolve_answer()
        answer = append_sources(answer)
        return {"id":completion_id,"object":"chat.completion","created":now,
          "model":body.model,"choices":[{"index":0,"message":{"role":"assistant","content":answer},
          "finish_reason":"stop"}],"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0},
          "datara":{"retrieval_only":body.model == "datara-brain" or generation_fallback == "retrieval_excerpt",
                    "model_generated":model_generated,"generation_fallback":generation_fallback,
                    "answer_mode":"conversation" if conversation is not None else
                                  "arithmetic" if calculation is not None else
                                  "extractive_qa" if model_architecture == "extractive_qa" and not generation_fallback else
                                  ("generated" if model_generated else "retrieval"),
                    "matches":len(selected),"sources":sources,"parameter_count":model_parameters,
                    "context_pack":context_pack}}
