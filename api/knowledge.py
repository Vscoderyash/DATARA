"""Incremental, source-attributed knowledge ingestion and retrieval bridge.

Wikipedia is ingested in bounded batches; this is deliberately not a full dump
mirror. Each batch is resumable and deduplicated in the existing Turso records table.
"""
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from api.brain import rank_records

WIKI_CATEGORIES = [
    "Science", "Technology", "History", "Mathematics", "Physics",
    "Chemistry", "Biology", "Geography", "Computer_science",
    "Artificial_intelligence", "Medicine", "Economics", "Astronomy",
    "Engineering", "Environment", "Philosophy", "World_War_II",
    "India", "Literature", "Education"
]

def _now():
    return datetime.now(timezone.utc).isoformat()

def _conn(ns):
    if not ns["turso_configured"]():
        raise RuntimeError("Durable Turso storage is required for the knowledge collector.")
    c = ns["turso_connect"]()
    ns["ensure_turso_schema"](c)
    c.execute("""CREATE TABLE IF NOT EXISTS datara_ingestion_state(
      state_key TEXT PRIMARY KEY,state_value TEXT NOT NULL,updated_at TEXT NOT NULL)""")
    c.execute("""CREATE TABLE IF NOT EXISTS datara_ingestion_events(
      id INTEGER PRIMARY KEY AUTOINCREMENT,source TEXT NOT NULL,status TEXT NOT NULL,
      fetched INTEGER NOT NULL DEFAULT 0,added INTEGER NOT NULL DEFAULT 0,
      message TEXT,created_at TEXT NOT NULL)""")
    c.commit()
    return c

def _state(c, key, default=""):
    row = c.execute("SELECT state_value FROM datara_ingestion_state WHERE state_key=?", [key]).fetchone()
    return row[0] if row else default

def _set_state(c, key, value):
    c.execute("""INSERT INTO datara_ingestion_state(state_key,state_value,updated_at)
      VALUES(?,?,?) ON CONFLICT(state_key) DO UPDATE SET
      state_value=excluded.state_value,updated_at=excluded.updated_at""", [key, str(value), _now()])

def collect_wikipedia_batch(ns, limit=35):
    """Fetch one resumable category-members batch, store plain-text intros only."""
    c = _conn(ns)
    try:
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
        run_id = c.execute("INSERT INTO datara_ingestion_events(source,status,fetched,added,message,created_at) VALUES(?,?,?,?,?,?)", ["Wikipedia · " + category, "running", 0, 0, "Fetching category batch", _now()]).lastrowid
        c.commit()
        req = Request("https://en.wikipedia.org/w/api.php?" + urlencode(params),
          headers={"User-Agent":"DATARA/2.2 (https://datara-xi.vercel.app/; public knowledge index)"})
        with urlopen(req, timeout=18) as response:
            payload = json.loads(response.read(2_500_000).decode("utf-8"))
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
        # Count genuinely new page IDs before the idempotent upsert.
        existing_ids = set()
        if items:
            placeholders = ",".join("?" for _ in items)
            rows = c.execute(
                "SELECT id FROM records WHERE id IN (" + placeholders + ")",
                [x["id"] for x in items]
            ).fetchall()
            existing_ids = {row[0] for row in rows}
        added = sum(1 for item in items if item["id"] not in existing_ids)
        saved = ns["persist_records"](items)
        next_tokens = payload.get("continue",{})
        if next_tokens:
            _set_state(c, "wiki_continue", json.dumps(next_tokens))
        else:
            _set_state(c, "wiki_continue", "")
            _set_state(c, "wiki_category_index", (index + 1) % len(WIKI_CATEGORIES))
        _set_state(c, "wiki_last_category", category)
        _set_state(c, "wiki_last_fetched", len(items))
        _set_state(c, "wiki_last_added", added)
        _set_state(c, "wiki_last_at", _now())
        c.execute("UPDATE datara_ingestion_events SET status=?,fetched=?,added=?,message=? WHERE id=?",
          ["healthy" if saved else "storage_error", len(items), added, "Resumable category batch", run_id])
        c.commit()
        return {"source":"Wikipedia","category":category,"fetched":len(items),"added":added,
                "persisted":bool(saved),"has_more_in_category":bool(next_tokens),"collected_at":_now()}
    except Exception as exc:
        message = (ns["clean"](exc) or type(exc).__name__)[:180]
        try:
            if "run_id" in locals():
                c.execute("UPDATE datara_ingestion_events SET status=?,message=? WHERE id=?", ["error", message, run_id])
            else:
                c.execute("INSERT INTO datara_ingestion_events(source,status,fetched,added,message,created_at) VALUES(?,?,?,?,?,?)", ["Wikipedia","error",0,0,message,_now()])
            c.commit()
        except Exception:
            pass
        return {"source":"Wikipedia","fetched":0,"added":0,"persisted":False,"error":message}
    finally:
        c.close()

def ingestion_status(ns):
    result = {"pipeline":"incremental","wikipedia_categories":len(WIKI_CATEGORIES),
      "wikipedia_batch_size":35,"target_websites":1000,
      "website_directory_status":"not_seeded","note":"Wikipedia category summaries are being indexed incrementally; this is not a complete Wikipedia dump."}
    if not ns["turso_configured"]():
        result["storage"]="runtime-memory"
        return result
    c = _conn(ns)
    try:
        total = c.execute("SELECT COUNT(*) FROM records").fetchone()[0]
        wiki = c.execute("SELECT COUNT(*) FROM records WHERE source='Wikipedia'").fetchone()[0]
        last = c.execute("SELECT source,status,fetched,added,created_at,message FROM datara_ingestion_events ORDER BY id DESC LIMIT 1").fetchone()
        result.update({"storage":"turso","total_records":total,"wikipedia_records":wiki,
          "last_event":dict(zip(["source","status","fetched","added","at","message"],last)) if last else None})
        return result
    finally:
        c.close()

def attach_knowledge_routes(app, ns):
    from fastapi import Header, HTTPException
    from pydantic import BaseModel

    @app.get("/api/ingestion/status")
    def get_ingestion_status():
        try:
            return ingestion_status(ns)
        except Exception as exc:
            raise HTTPException(503, ns["clean"](exc)[:180])

    @app.post("/api/ingestion/wikipedia")
    def ingest_wikipedia():
        # Manual bounded batch; same collector is also called by the scheduled job.
        result = collect_wikipedia_batch(ns)
        if result.get("error"):
            raise HTTPException(503, result["error"])
        return result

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

    @app.post("/v1/chat/completions")
    def retrieval_chat(body: RetrievalRequest):
        # OpenAI-compatible retrieval bridge: returns sourced context, not model-generated prose.
        query = next((m.content for m in reversed(body.messages) if m.role == "user"), "").strip()
        if not query:
            raise HTTPException(400, "A user message is required.")
        terms = [t for t in __import__("re").findall(r"[a-z0-9]+", query.lower()) if len(t) > 1]
        candidates = ns["search_database"](terms, limit=150)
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
        return {"id":"chatcmpl-datara-"+str(now),"object":"chat.completion","created":now,
          "model":"datara-brain","choices":[{"index":0,"message":{"role":"assistant","content":answer},
          "finish_reason":"stop"}],"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0},
          "datara":{"retrieval_only":True,"matches":len(ranked),"sources":[x.get("url") for x in ranked[:12]]}}
