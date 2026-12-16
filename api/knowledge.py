"""Incremental, source-attributed knowledge ingestion and retrieval bridge.

Wikipedia is ingested in bounded batches; this is deliberately not a full dump
mirror. Each batch is resumable and deduplicated in the existing Turso records table.
"""
import hashlib
import hmac
import json
import os
import time
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from api.brain import rank_records, terms as brain_terms, expand_concepts
from api.collection import fetch_bytes
from api.personal import SOURCES as SOURCE_DIRECTORY

WIKI_CATEGORIES = [
    "Science", "Technology", "History", "Mathematics", "Physics",
    "Chemistry", "Biology", "Geography", "Computer_science",
    "Artificial_intelligence", "Medicine", "Economics", "Astronomy",
    "Engineering", "Environment", "Philosophy", "World_War_II",
    "India", "Literature", "Education"
]

def _now():
    return datetime.now(timezone.utc).isoformat()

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
    from fastapi import Header, HTTPException
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel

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

    @app.get("/mcp/v1/models")
    @app.get("/v1/models")
    def datara_models():
        return {"object":"list","data":[{"id":"datara-brain","object":"model","owned_by":"datara"}]}

    class RetrievalMessage(BaseModel):
        role: str
        content: str

    class RetrievalRequest(BaseModel):
        model: str = "datara-brain"
        messages: list[RetrievalMessage]
        max_tokens: int = 4000
        temperature: float = 0
        stream: bool = False

    @app.post("/mcp/v1/chat/completions")
    @app.post("/v1/chat/completions")
    def retrieval_chat(body: RetrievalRequest):
        # OpenAI-compatible retrieval bridge: returns sourced context, not model-generated prose.
        query = next((m.content for m in reversed(body.messages) if m.role == "user"), "").strip()
        if not query:
            raise HTTPException(400, "A user message is required.")
        query_terms = sorted(expand_concepts(brain_terms(query))[0])
        candidates = ns["search_database"](query_terms, limit=150)
        if candidates is None:
            candidates = list(ns["records"].values())
        ranked = rank_records(query, candidates or [], limit=12)
        if not ranked:
            ranked = rank_records(query, ns["load_records"](limit=200), limit=12)
        context = []
        for i, item in enumerate(ranked[:12], 1):
            context.append(f"[{i}] {item.get('title','')}\n{item.get('summary','')}\nSource: {item.get('url','')}")
        answer = ("DATARA retrieved knowledge (use as evidence; verify the linked sources):\n\n" +
                  "\n\n".join(context)) if context else "DATARA found no matching records in its current indexed knowledge. The model should answer from its own knowledge or request live search."
        now = int(time.time())
        completion_id = "chatcmpl-datara-" + str(now)
        if body.stream:
            def stream_chunks():
                first = {"id":completion_id,"object":"chat.completion.chunk","created":now,
                  "model":"datara-brain","choices":[{"index":0,
                  "delta":{"role":"assistant","content":answer},"finish_reason":None}]}
                final = {"id":completion_id,"object":"chat.completion.chunk","created":now,
                  "model":"datara-brain","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}
                yield "data: " + json.dumps(first, separators=(",",":")) + "\n\n"
                yield "data: " + json.dumps(final, separators=(",",":")) + "\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(stream_chunks(), media_type="text/event-stream",
              headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})
        return {"id":completion_id,"object":"chat.completion","created":now,
          "model":"datara-brain","choices":[{"index":0,"message":{"role":"assistant","content":answer},
          "finish_reason":"stop"}],"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0},
          "datara":{"retrieval_only":True,"matches":len(ranked),"sources":[x.get("url") for x in ranked[:12]]}}
