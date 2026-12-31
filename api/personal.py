import hashlib, hmac, json, os, secrets
from datetime import datetime, timedelta, timezone
from urllib.request import Request
from urllib.parse import urlsplit, urlunsplit
import re
from urllib.parse import quote_plus
import feedparser
from api.collection import fetch_bytes
from fastapi import FastAPI, Header, HTTPException, Query, Request as FastAPIRequest, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

app = FastAPI(title="DATARA Personal Knowledge API", version="1.0.0", docs_url="/api/personal/docs", redoc_url="/api/personal/redoc", openapi_url="/api/personal/openapi.json")
SOURCES = [
 {"name":"Hacker News","url":"https://hnrss.org/frontpage","category":"Technology"},
 {"name":"NASA News","url":"https://www.nasa.gov/feed/","category":"Science"},
 {"name":"BBC Technology","url":"https://feeds.bbci.co.uk/news/technology/rss.xml","category":"Technology"},
 {"name":"BBC Science","url":"https://feeds.bbci.co.uk/news/science_and_environment/rss.xml","category":"Science"},
 {"name":"arXiv AI","url":"https://export.arxiv.org/rss/cs.AI","category":"Research"},
 {"name":"arXiv Machine Learning","url":"https://export.arxiv.org/rss/cs.LG","category":"Research"},
 {"name":"arXiv Computer Vision","url":"https://export.arxiv.org/rss/cs.CV","category":"Research"},
 {"name":"arXiv NLP","url":"https://export.arxiv.org/rss/cs.CL","category":"Research"},
 {"name":"arXiv Robotics","url":"https://export.arxiv.org/rss/cs.RO","category":"Research"},
 {"name":"MIT News","url":"https://news.mit.edu/rss/feed","category":"Science"},
 {"name":"Stanford News","url":"https://news.stanford.edu/feed/","category":"Research"},
 {"name":"Google Research","url":"https://research.google/blog/rss/","category":"Research"},
 {"name":"Microsoft Research","url":"https://www.microsoft.com/en-us/research/feed/","category":"Research"},
 {"name":"OpenAI News","url":"https://openai.com/news/rss.xml","category":"AI"},
 {"name":"The Verge","url":"https://www.theverge.com/rss/index.xml","category":"Technology"},
 {"name":"TechCrunch","url":"https://techcrunch.com/feed/","category":"Technology"},
 {"name":"Wired","url":"https://www.wired.com/feed/rss","category":"Technology"},
 {"name":"Nature News","url":"https://www.nature.com/subjects/scientific-community.rss","category":"Science"},
 {"name":"ScienceDaily","url":"https://www.sciencedaily.com/rss/all.xml","category":"Science"},
 {"name":"The Guardian Technology","url":"https://www.theguardian.com/technology/rss","category":"Technology"},
 {"name":"The Guardian Science","url":"https://www.theguardian.com/science/rss","category":"Science"},
 {"name":"ESA Space Science","url":"https://www.esa.int/rssfeed/Our_Activities/Space_Science","category":"Science"},
 {"name":"WHO News","url":"https://www.who.int/rss-feeds/news-english.xml","category":"Health"},
 {"name":"World Bank News","url":"https://www.worldbank.org/en/news/all?format=rss","category":"World"},
 {"name":"UN News","url":"https://news.un.org/feed/subscribe/en/news/all/rss.xml","category":"World"}
]

# Google News RSS topic searches expand discovery without requiring a Google API key.
# These are 80 query feeds, not 80 separate publishers or unrestricted Google Search access.
GOOGLE_NEWS_TOPICS = [["artificial intelligence","AI"],["generative AI","AI"],["large language models","AI"],["AI agents","AI"],["machine learning","AI"],["deep learning","AI"],["computer vision","AI"],["natural language processing","AI"],["robotics","AI"],["AI research papers","Research"],["semiconductors","Technology"],["chip manufacturing","Technology"],["quantum computing","Technology"],["cybersecurity","Technology"],["data privacy","Technology"],["open source software","Technology"],["cloud computing","Technology"],["software engineering","Technology"],["space technology","Science"],["electric vehicles","Technology"],["renewable energy","Science"],["climate science","Science"],["NASA space exploration","Science"],["astronomy discoveries","Science"],["biology research","Science"],["chemistry research","Science"],["physics research","Science"],["medical research","Health"],["public health","Health"],["vaccines research","Health"],["global economy","Business"],["central banks","Business"],["stock markets","Business"],["startups venture capital","Business"],["business technology","Business"],["personal finance education","Business"],["cryptocurrency regulation","Business"],["trade and tariffs","Business"],["economic policy","Business"],["jobs and employment","Business"],["world news","World"],["United Nations","World"],["geopolitics","World"],["international relations","World"],["elections democracy","World"],["human rights","World"],["education policy","Education"],["higher education research","Education"],["school education technology","Education"],["scientific discoveries","Science"],["India news","India"],["India technology","India"],["India science research","India"],["India startups","India"],["India economy","India"],["India education","India"],["India space programme","India"],["India climate environment","India"],["India health policy","India"],["India government policy","India"],["Bihar news","India"],["Patna news","India"],["Indian Supreme Court","India"],["Indian Parliament","India"],["Indian agriculture","India"],["Indian infrastructure","India"],["Indian renewable energy","India"],["Indian cybersecurity","India"],["Indian AI research","India"],["Indian manufacturing","India"],["research breakthroughs","Research"],["arXiv computer science","Research"],["open science","Research"],["scientific policy","Research"],["ocean science","Science"],["earthquake research","Science"],["wildlife conservation","Science"],["food security","World"],["water resources","World"],["global development","World"]]
SOURCES.extend([
    {"name": "Google News: " + topic, "url": "https://news.google.com/rss/search?q=" + quote_plus(topic) + "&hl=en-IN&gl=IN&ceid=IN:en", "category": category}
    for topic, category in GOOGLE_NEWS_TOPICS
])

def now():
    return datetime.now(timezone.utc).isoformat()

def clean(value):
    return re.sub(r"\s+"," ",re.sub(r"<[^>]+>"," ",str(value or ""))).strip()

def db():
    if not (os.getenv("TURSO_DATABASE_URL") and os.getenv("TURSO_AUTH_TOKEN")):
        raise HTTPException(503,"Personal storage is unavailable. Configure TURSO_DATABASE_URL and TURSO_AUTH_TOKEN.")
    import libsql
    c=libsql.connect(os.getenv("TURSO_DATABASE_URL"),auth_token=os.getenv("TURSO_AUTH_TOKEN"))
    c.execute("""CREATE TABLE IF NOT EXISTS datara_accounts(
      user_id TEXT PRIMARY KEY,api_key_hash TEXT UNIQUE NOT NULL,key_prefix TEXT NOT NULL,
      created_at TEXT NOT NULL,active INTEGER NOT NULL DEFAULT 1)""")
    c.execute("""CREATE TABLE IF NOT EXISTS datara_jarvis_codes(
      code_hash TEXT PRIMARY KEY,user_id TEXT NOT NULL,created_at TEXT NOT NULL,expires_at TEXT NOT NULL,
      model_id TEXT NOT NULL,max_tokens INTEGER NOT NULL,temperature REAL NOT NULL,used_at TEXT)""")
    c.execute("""CREATE TABLE IF NOT EXISTS datara_jarvis_sessions(
      token_hash TEXT PRIMARY KEY,user_id TEXT NOT NULL,created_at TEXT NOT NULL,
      expires_at TEXT NOT NULL,revoked_at TEXT,model_id TEXT NOT NULL,
      max_tokens INTEGER NOT NULL,temperature REAL NOT NULL)""")
    c.execute("CREATE INDEX IF NOT EXISTS datara_jarvis_sessions_user ON datara_jarvis_sessions(user_id,expires_at)")
    c.execute("""CREATE TABLE IF NOT EXISTS datara_personal_records(
      user_id TEXT NOT NULL,id TEXT NOT NULL,title TEXT NOT NULL,summary TEXT,url TEXT,
      source TEXT,category TEXT,published TEXT,collected_at TEXT,quality_score INTEGER,
      content_hash TEXT,tags_json TEXT,PRIMARY KEY(user_id,id))""")
    c.execute("CREATE INDEX IF NOT EXISTS datara_personal_user_date ON datara_personal_records(user_id,collected_at)")
    c.execute("""CREATE TABLE IF NOT EXISTS datara_personal_sources(
      user_id TEXT NOT NULL,source_name TEXT NOT NULL,status TEXT NOT NULL,checked_at TEXT NOT NULL,
      item_count INTEGER NOT NULL DEFAULT 0,error TEXT,PRIMARY KEY(user_id,source_name))""")
    c.execute("""CREATE TABLE IF NOT EXISTS datara_personal_state(
      user_id TEXT PRIMARY KEY,next_source INTEGER NOT NULL DEFAULT 0,last_collected TEXT)""")
    c.execute("""CREATE TABLE IF NOT EXISTS datara_personal_source_retries(
      user_id TEXT NOT NULL,source_name TEXT NOT NULL,failures INTEGER NOT NULL DEFAULT 0,
      PRIMARY KEY(user_id,source_name))""")
    c.execute("CREATE TABLE IF NOT EXISTS datara_personal_cursor(id INTEGER PRIMARY KEY CHECK(id=1),last_user_id TEXT NOT NULL DEFAULT '')")
    c.execute("""CREATE TABLE IF NOT EXISTS datara_personal_feedback(
      user_id TEXT NOT NULL,record_id TEXT NOT NULL,rating INTEGER NOT NULL CHECK(rating IN (-1,1)),
      updated_at TEXT NOT NULL,PRIMARY KEY(user_id,record_id))""")
    c.execute("INSERT OR IGNORE INTO datara_personal_cursor(id,last_user_id) VALUES(1,'')")
    c.commit()
    return c

def jarvis_session_from_header(authorization):
    if not authorization.startswith("Bearer "):
        raise HTTPException(401,"Use a DATARA JARVIS connection token")
    token=authorization[7:].strip()
    if not token.startswith("dta_") or len(token)>200:
        raise HTTPException(401,"Invalid DATARA JARVIS connection token")
    c=db()
    row=c.execute("""SELECT s.user_id,s.model_id,s.max_tokens,s.temperature,s.expires_at
      FROM datara_jarvis_sessions s JOIN datara_accounts a ON a.user_id=s.user_id
      WHERE s.token_hash=? AND s.revoked_at IS NULL AND s.expires_at>? AND a.active=1""",
      [hashlib.sha256(token.encode()).hexdigest(),now()]).fetchone()
    c.close()
    if not row:
        raise HTTPException(401,"Invalid, expired, or revoked DATARA JARVIS connection")
    return {"user_id":row[0],"model":row[1],"max_tokens":row[2],"temperature":row[3],"expires_at":row[4]}

def user_from_header(authorization, allow_jarvis=False):
    if not authorization.startswith("Bearer "):
        raise HTTPException(401,"Use Authorization: Bearer YOUR_DATARA_API_KEY")
    token=authorization[7:].strip()
    if token.startswith("dta_"):
        if not allow_jarvis:
            raise HTTPException(401,"Invalid DATARA API key")
        return jarvis_session_from_header(authorization)["user_id"]
    if not token.startswith("dtr_") or len(token)>200:
        raise HTTPException(401,"Invalid DATARA API key")
    c=db()
    token_hash=hashlib.sha256(token.encode()).hexdigest()
    row=c.execute("SELECT user_id FROM datara_accounts WHERE api_key_hash=? AND active=1",[token_hash]).fetchone()
    c.close()
    if not row:
        raise HTTPException(401,"Invalid or revoked DATARA API key")
    return row[0]

def parse_feed(source):
    req=Request(source["url"],headers={"User-Agent":"DATARA/1.0 public-feed-indexer"})
    parsed=feedparser.parse(fetch_bytes(req,timeout=4,max_bytes=1200000))
    items=[]
    for entry in parsed.entries[:30]:
        title=clean(entry.get("title"))
        link=str(entry.get("link","")).strip()
        try:
            p=urlsplit(link)
            if p.scheme not in ("http","https") or not p.netloc: continue
            link=urlunsplit((p.scheme.lower(),p.netloc.lower(),p.path.rstrip("/"),p.query,""))
        except Exception:
            continue
        if not title: continue
        summary=clean(entry.get("summary",entry.get("description","")))[:1600]
        published=clean(entry.get("published",entry.get("updated","")))[:120]
        items.append({"id":hashlib.sha256(link.encode()).hexdigest()[:32],"title":title,
          "summary":summary,"url":link,"source":source["name"],"category":source["category"],
          "published":published,"collected_at":now(),
          "quality_score":(30 if len(title)>12 else 10)+(30 if len(summary)>80 else 5)+20+(20 if published else 0),
          "content_hash":hashlib.sha256((title+summary).encode()).hexdigest(),
          "tags_json":json.dumps([source["category"].lower()])})
    return items

def count_new_records(existing_ids, items):
    """Count distinct incoming record IDs that are not already stored."""
    existing = {str(record_id) for record_id in existing_ids if record_id}
    incoming = {str(item.get("id")) for item in items if item.get("id")}
    return len(incoming - existing)


def collect_for_user(uid,count=5):
    c=db()
    c.execute("INSERT OR IGNORE INTO datara_personal_state(user_id,next_source,last_collected) VALUES(?,0,NULL)",[uid])
    current=datetime.now(timezone.utc)
    cutoff=(current-timedelta(seconds=300)).isoformat()
    state=c.execute("""UPDATE datara_personal_state SET last_collected=?
      WHERE user_id=? AND (last_collected IS NULL OR last_collected<=?)
      RETURNING next_source""",[current.isoformat(),uid,cutoff]).fetchone()
    if not state:
        c.close()
        raise HTTPException(429,"A feed batch was collected for this key recently. Try again in about 5 minutes.",headers={"Retry-After":"300"})
    start=int(state[0])
    c.commit()
    fetched=0; added=0; errors=[]
    batch_size=min(count,len(SOURCES))
    batch=[SOURCES[(start+offset)%len(SOURCES)] for offset in range(batch_size)]
    for source in batch:
        try:
            items=parse_feed(source)
            incoming_ids=sorted({r["id"] for r in items if r.get("id")})
            incoming_hashes=sorted({r["content_hash"] for r in items if r.get("content_hash")})
            conditions=[]; args=[uid]
            if incoming_ids:
                conditions.append("id IN ("+",".join("?" for _ in incoming_ids)+")")
                args.extend(incoming_ids)
            if incoming_hashes:
                conditions.append("content_hash IN ("+",".join("?" for _ in incoming_hashes)+")")
                args.extend(incoming_hashes)
            existing_hash_by_id={}; seen_hashes=set()
            if conditions:
                existing_rows=c.execute(
                    "SELECT id,content_hash FROM datara_personal_records WHERE user_id=? AND ("+" OR ".join(conditions)+")",
                    args
                ).fetchall()
                existing_hash_by_id={row[0]:row[1] for row in existing_rows}
                seen_hashes={row[1] for row in existing_rows if row[1]}
            seen_ids=set(); unique_items=[]
            for r in items:
                rid=r.get("id"); content_hash=r.get("content_hash")
                if not rid or rid in seen_ids:
                    continue
                seen_ids.add(rid)
                if content_hash and existing_hash_by_id.get(rid)==content_hash:
                    continue
                if content_hash and content_hash in seen_hashes:
                    continue
                unique_items.append(r)
                if rid not in existing_hash_by_id:
                    added+=1
                if content_hash:
                    seen_hashes.add(content_hash)
            for r in unique_items:
                c.execute("""INSERT INTO datara_personal_records
                 (user_id,id,title,summary,url,source,category,published,collected_at,quality_score,content_hash,tags_json)
                 VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                 ON CONFLICT(user_id,id) DO UPDATE SET
                 title=CASE WHEN trim(excluded.title)!='' THEN excluded.title ELSE datara_personal_records.title END,
                 summary=CASE WHEN trim(COALESCE(excluded.summary,''))!=''
                   AND length(trim(excluded.summary))>=length(trim(COALESCE(datara_personal_records.summary,'')))
                   AND COALESCE(excluded.quality_score,0)>=COALESCE(datara_personal_records.quality_score,0)
                   THEN excluded.summary ELSE datara_personal_records.summary END,
                 url=COALESCE(NULLIF(excluded.url,''),datara_personal_records.url),
                 source=COALESCE(NULLIF(excluded.source,''),datara_personal_records.source),
                 category=COALESCE(NULLIF(excluded.category,''),datara_personal_records.category),
                 published=COALESCE(NULLIF(excluded.published,''),datara_personal_records.published),
                 collected_at=CASE WHEN trim(COALESCE(excluded.summary,''))!=''
                   AND length(trim(excluded.summary))>=length(trim(COALESCE(datara_personal_records.summary,'')))
                   AND COALESCE(excluded.quality_score,0)>=COALESCE(datara_personal_records.quality_score,0)
                   THEN excluded.collected_at ELSE datara_personal_records.collected_at END,
                 quality_score=MAX(COALESCE(datara_personal_records.quality_score,0),COALESCE(excluded.quality_score,0)),
                 content_hash=CASE WHEN trim(COALESCE(excluded.summary,''))!=''
                   AND length(trim(excluded.summary))>=length(trim(COALESCE(datara_personal_records.summary,'')))
                   AND COALESCE(excluded.quality_score,0)>=COALESCE(datara_personal_records.quality_score,0)
                   THEN excluded.content_hash ELSE datara_personal_records.content_hash END,
                 tags_json=CASE WHEN excluded.tags_json IS NOT NULL AND excluded.tags_json!='[]'
                   THEN excluded.tags_json ELSE datara_personal_records.tags_json END
                 WHERE trim(COALESCE(excluded.summary,''))!=''
                   AND length(trim(excluded.summary))>=length(trim(COALESCE(datara_personal_records.summary,'')))
                   AND COALESCE(excluded.quality_score,0)>=COALESCE(datara_personal_records.quality_score,0)""",
                 [uid,r["id"],r["title"],r["summary"],r["url"],r["source"],r["category"],r["published"],
                  r["collected_at"],r["quality_score"],r["content_hash"],r["tags_json"]])
            fetched+=len(items)
            c.execute("""INSERT INTO datara_personal_sources(user_id,source_name,status,checked_at,item_count,error)
              VALUES(?,?, 'healthy', ?, ?, NULL) ON CONFLICT(user_id,source_name) DO UPDATE SET
              status='healthy',checked_at=excluded.checked_at,item_count=excluded.item_count,error=NULL""",
              [uid,source["name"],now(),len(items)])
        except Exception as exc:
            msg=(clean(exc) or type(exc).__name__)[:180]; errors.append({"source":source["name"],"error":msg})
            c.execute("""INSERT INTO datara_personal_sources(user_id,source_name,status,checked_at,item_count,error)
              VALUES(?,?, 'error', ?, 0, ?) ON CONFLICT(user_id,source_name) DO UPDATE SET
              status='error',checked_at=excluded.checked_at,error=excluded.error""",
              [uid,source["name"],now(),msg])
    error_names={item["source"] for item in errors}
    failed_offsets=[]
    for offset,source in enumerate(batch):
        if source["name"] in error_names:
            retry=c.execute("""INSERT INTO datara_personal_source_retries(user_id,source_name,failures)
              VALUES(?,?,1) ON CONFLICT(user_id,source_name) DO UPDATE SET
              failures=datara_personal_source_retries.failures+1 RETURNING failures""",[uid,source["name"]]).fetchone()
            if int(retry[0])<=2:
                failed_offsets.append(offset)
            else:
                c.execute("UPDATE datara_personal_source_retries SET failures=0 WHERE user_id=? AND source_name=?",
                          [uid,source["name"]])
        else:
            c.execute("DELETE FROM datara_personal_source_retries WHERE user_id=? AND source_name=?",
                      [uid,source["name"]])
    nxt=((start+min(failed_offsets))%len(SOURCES)
         if failed_offsets else (start+batch_size)%len(SOURCES))
    c.execute("""INSERT INTO datara_personal_state(user_id,next_source,last_collected) VALUES(?,?,?)
      ON CONFLICT(user_id) DO UPDATE SET next_source=excluded.next_source,last_collected=excluded.last_collected""",
      [uid,nxt,now()])
    c.commit()
    total=c.execute("SELECT COUNT(*) FROM datara_personal_records WHERE user_id=?",[uid]).fetchone()[0]
    c.close()
    return {"sources_attempted":batch_size,"fetched":fetched,"new_estimate":added,
            "total_personal_records":total,"errors":errors,"collected_at":now()}

def search_user(uid,query,limit=8):
    terms=[x.lower() for x in re.findall(r"[a-z0-9]+",query) if len(x)>2]
    if not terms: return []
    c=db(); clauses=[]; args=[uid]
    for term in terms:
        clauses.append("(lower(title) LIKE ? OR lower(COALESCE(summary,'')) LIKE ? OR lower(COALESCE(tags_json,'')) LIKE ?)")
        args.extend(["%"+term+"%"]*3)
    args.append(limit)
    rows=c.execute("""SELECT id,title,summary,url,source,category,published,collected_at,quality_score
      FROM datara_personal_records WHERE user_id=? AND ("""+ " OR ".join(clauses) + """)
      ORDER BY collected_at DESC,quality_score DESC LIMIT ?""",args).fetchall()
    c.close()
    keys=["id","title","summary","url","source","category","published","collected_at","quality_score"]
    return [dict(zip(keys,r)) for r in rows]

@app.get("/api/personal/health")
def personal_health():
    configured = bool(os.getenv("TURSO_DATABASE_URL") and os.getenv("TURSO_AUTH_TOKEN"))
    result = {"status": "ok", "name": "DATARA Personal API", "durable_storage": False,
              "storage_configured": configured, "configured_feed_streams": len(SOURCES),
              "publisher_rss_feeds": 25, "google_news_topic_feeds": len(GOOGLE_NEWS_TOPICS),
              "background_schedule": "daily (Vercel Hobby-compatible)", "active_tab_collection": "once per 5 minutes per API key"}
    if not configured:
        result["storage"] = "not_configured"
        return JSONResponse(status_code=503, content=result)
    try:
        c = db()
        result["accounts"] = c.execute("SELECT COUNT(*) FROM datara_accounts").fetchone()[0]
        result["personal_records"] = c.execute("SELECT COUNT(*) FROM datara_personal_records").fetchone()[0]
        c.close()
        result["durable_storage"] = True
        result["storage"] = "turso"
        return result
    except Exception as exc:
        result["storage"] = "error"
        result["storage_error"] = clean(exc)[:180]
        return JSONResponse(status_code=503, content=result)

@app.get("/")
def root():
    return {"name":"DATARA Personal API","status":"ok","setup":"/claude","mcp":"/mcp"}

@app.post("/api/personal/register")
def register(request: FastAPIRequest):
    # Store only a keyed hash of the client address, never the raw IP.
    client_ip = request.client.host if request.client else "unknown"
    salt = os.getenv("TURSO_AUTH_TOKEN", "")
    ip_hash = hmac.new(salt.encode(), client_ip.encode(), hashlib.sha256).hexdigest()
    current = datetime.now(timezone.utc)
    c=db()
    c.execute("""CREATE TABLE IF NOT EXISTS datara_registration_limits(
      ip_hash TEXT PRIMARY KEY,window_started TEXT NOT NULL,attempts INTEGER NOT NULL DEFAULT 0)""")
    limit = c.execute("SELECT window_started,attempts FROM datara_registration_limits WHERE ip_hash=?",
                      [ip_hash]).fetchone()
    if limit:
        try:
            window = datetime.fromisoformat(limit[0])
            if window.tzinfo is None:
                window = window.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            window = current
        if (current - window).total_seconds() < 86400 and int(limit[1]) >= 5:
            c.close()
            raise HTTPException(429, "Registration limit reached. Try again tomorrow.")
        if (current - window).total_seconds() < 86400:
            c.execute("UPDATE datara_registration_limits SET attempts=attempts+1 WHERE ip_hash=?", [ip_hash])
        else:
            c.execute("UPDATE datara_registration_limits SET window_started=?,attempts=1 WHERE ip_hash=?",
                      [current.isoformat(), ip_hash])
    else:
        c.execute("INSERT INTO datara_registration_limits(ip_hash,window_started,attempts) VALUES(?,?,1)",
                  [ip_hash,current.isoformat()])
    token="dtr_"+secrets.token_urlsafe(36); uid="usr_"+secrets.token_hex(12)
    c.execute("INSERT INTO datara_accounts(user_id,api_key_hash,key_prefix,created_at,active) VALUES(?,?,?,?,1)",
      [uid,hashlib.sha256(token.encode()).hexdigest(),token[:12],now()])
    c.execute("INSERT INTO datara_personal_state(user_id,next_source,last_collected) VALUES(?,0,NULL)",[uid])
    c.commit(); c.close()
    return {"user_id":uid,"api_key":token,"key_prefix":token[:12],
      "message":"Copy this key now. Only its hash is stored; the original cannot be displayed again."}

@app.get("/api/personal/me")
def me(authorization:str=Header(default="")):
    uid=user_from_header(authorization); c=db()
    row=c.execute("SELECT created_at,key_prefix FROM datara_accounts WHERE user_id=?",[uid]).fetchone()
    c.close()
    return {"user_id":uid,"created_at":row[0],"key_prefix":row[1],"scope":"personal"}

@app.post("/api/personal/rotate-key")
def rotate_key(authorization:str=Header(default="")):
    uid=user_from_header(authorization); token="dtr_"+secrets.token_urlsafe(36); c=db()
    c.execute("UPDATE datara_accounts SET api_key_hash=?,key_prefix=? WHERE user_id=?",
      [hashlib.sha256(token.encode()).hexdigest(),token[:12],uid])
    c.execute("UPDATE datara_jarvis_sessions SET revoked_at=? WHERE user_id=? AND revoked_at IS NULL",[now(),uid])
    c.execute("DELETE FROM datara_jarvis_codes WHERE user_id=?",[uid])
    c.commit(); c.close()
    return {"api_key":token,"message":"Old key revoked. Save this new key securely."}

@app.post("/api/personal/revoke-key")
def revoke_key(authorization:str=Header(default="")):
    uid=user_from_header(authorization); c=db()
    c.execute("UPDATE datara_accounts SET active=0 WHERE user_id=?",[uid])
    c.execute("UPDATE datara_jarvis_sessions SET revoked_at=? WHERE user_id=? AND revoked_at IS NULL",[now(),uid])
    c.execute("DELETE FROM datara_jarvis_codes WHERE user_id=?",[uid])
    c.commit(); c.close()
    return {"revoked":True,"message":"This DATARA API key has been revoked."}

class JarvisAuthorizeRequest(BaseModel):
    model:str=Field(pattern=r"^datara-(?:brain|100k|500k|1m|coder-(?:1m|5m|10m)|phase2)$")
    max_tokens:int=Field(ge=1,le=128)
    temperature:float=Field(ge=0,le=1.5)

@app.post("/api/personal/jarvis/authorize")
def authorize_jarvis(body:JarvisAuthorizeRequest,response:Response,authorization:str=Header(default="")):
    response.headers["Cache-Control"]="no-store"
    uid=user_from_header(authorization)
    code="jrc_"+secrets.token_urlsafe(32)
    created=now(); expires=(datetime.now(timezone.utc)+timedelta(seconds=120)).isoformat()
    c=db()
    c.execute("DELETE FROM datara_jarvis_codes WHERE expires_at<=?",[created])
    c.execute("""INSERT INTO datara_jarvis_codes
      (code_hash,user_id,created_at,expires_at,model_id,max_tokens,temperature,used_at) VALUES(?,?,?,?,?,?,?,NULL)""",
      [hashlib.sha256(code.encode()).hexdigest(),uid,created,expires,body.model,body.max_tokens,body.temperature])
    c.commit(); c.close()
    return {"authorization_code":code,"expires_in":120}

class JarvisExchangeRequest(BaseModel):
    authorization_code:str=Field(min_length=32,max_length=120)

@app.post("/api/personal/jarvis/exchange")
def exchange_jarvis(body:JarvisExchangeRequest,response:Response):
    response.headers["Cache-Control"]="no-store"
    now_value=now(); code_hash=hashlib.sha256(body.authorization_code.encode()).hexdigest()
    claim_id=secrets.token_hex(16)
    c=db()
    try:
        c.execute("""UPDATE datara_jarvis_codes SET used_at=?
          WHERE code_hash=? AND expires_at>? AND used_at IS NULL""",[claim_id,code_hash,now_value])
        row=c.execute("""SELECT user_id,model_id,max_tokens,temperature FROM datara_jarvis_codes
          WHERE code_hash=? AND used_at=?""",[code_hash,claim_id]).fetchone()
        if not row:
            c.rollback(); raise HTTPException(401,"This DATARA connection code is invalid, expired, or already used.")
        token="dta_"+secrets.token_urlsafe(36)
        created=now(); expires=(datetime.now(timezone.utc)+timedelta(hours=8)).isoformat()
        c.execute("""INSERT INTO datara_jarvis_sessions
          (token_hash,user_id,created_at,expires_at,revoked_at,model_id,max_tokens,temperature)
          VALUES(?,?,?,?,NULL,?,?,?)""",
          [hashlib.sha256(token.encode()).hexdigest(),row[0],created,expires,row[1],row[2],row[3]])
        c.execute("DELETE FROM datara_jarvis_codes WHERE code_hash=?",[code_hash])
        c.execute("DELETE FROM datara_jarvis_sessions WHERE expires_at<=? OR revoked_at IS NOT NULL",[created])
        c.commit()
        return {"access_token":token,"expires_at":expires,"expires_in":28800,"scope":"jarvis-chat",
                "model":row[1],"max_tokens":row[2],"temperature":row[3]}
    finally:
        c.close()

@app.post("/api/personal/jarvis/verify")
def verify_jarvis(authorization:str=Header(default="")):
    token=authorization[7:].strip() if authorization.startswith("Bearer ") else ""
    if not token.startswith("dta_"):
        raise HTTPException(401,"Use a DATARA JARVIS connection token.")
    session=jarvis_session_from_header(authorization)
    return {**session,"scope":"jarvis-chat"}

@app.post("/api/personal/jarvis/revoke-all")
def revoke_jarvis(authorization:str=Header(default="")):
    token=authorization[7:].strip() if authorization.startswith("Bearer ") else ""
    if not token.startswith("dtr_"):
        raise HTTPException(401,"Use your DATARA API key to revoke JARVIS access.")
    uid=user_from_header(authorization); c=db()
    result=c.execute("UPDATE datara_jarvis_sessions SET revoked_at=? WHERE user_id=? AND revoked_at IS NULL",[now(),uid])
    revoked=max(0,int(getattr(result,"rowcount",0) or 0))
    c.execute("DELETE FROM datara_jarvis_codes WHERE user_id=?",[uid])
    c.commit(); c.close()
    return {"revoked":True,"sessions":revoked}

@app.post("/api/personal/collect")
def collect(authorization:str=Header(default="")):
    return collect_for_user(user_from_header(authorization),5)

@app.get("/api/personal/records")
def records(q:str="",limit:int=Query(50,ge=1,le=200),authorization:str=Header(default="")):
    uid=user_from_header(authorization); c=db()
    if q.strip():
        like="%"+q.strip().lower()+"%"
        rows=c.execute("""SELECT id,title,summary,url,source,category,published,collected_at,quality_score
          FROM datara_personal_records WHERE user_id=? AND (lower(title) LIKE ? OR lower(COALESCE(summary,'')) LIKE ?)
          ORDER BY collected_at DESC LIMIT ?""",[uid,like,like,limit]).fetchall()
    else:
        rows=c.execute("""SELECT id,title,summary,url,source,category,published,collected_at,quality_score
          FROM datara_personal_records WHERE user_id=? ORDER BY collected_at DESC LIMIT ?""",[uid,limit]).fetchall()
    total=c.execute("SELECT COUNT(*) FROM datara_personal_records WHERE user_id=?",[uid]).fetchone()[0]
    c.close(); keys=["id","title","summary","url","source","category","published","collected_at","quality_score"]
    return {"items":[dict(zip(keys,r)) for r in rows],"total":total}

class SearchRequest(BaseModel):
    query:str=Field(min_length=2,max_length=500)
    limit:int=Field(default=8,ge=1,le=20)

@app.post("/api/personal/search")
def search(body:SearchRequest,authorization:str=Header(default="")):
    uid=user_from_header(authorization); results=search_user(uid,body.query,body.limit)
    return {"query":body.query,"results":results,"count":len(results),"scope":"personal"}

@app.get("/api/personal/sources")
def source_status(authorization:str=Header(default="")):
    uid=user_from_header(authorization); c=db()
    rows=c.execute("SELECT source_name,status,checked_at,item_count,error FROM datara_personal_sources WHERE user_id=?",[uid]).fetchall()
    c.close(); status={r[0]:{"status":r[1],"checked_at":r[2],"items":r[3],"error":r[4]} for r in rows}
    return {"configured_sources":len(SOURCES),"sources":[{**s,"status":status.get(s["name"],{"status":"not_checked"})} for s in SOURCES]}

@app.get("/api/personal/stats")
def stats(authorization:str=Header(default="")):
    uid=user_from_header(authorization); c=db()
    total=c.execute("SELECT COUNT(*) FROM datara_personal_records WHERE user_id=?",[uid]).fetchone()[0]
    sources=c.execute("SELECT source,COUNT(*) FROM datara_personal_records WHERE user_id=? GROUP BY source",[uid]).fetchall()
    cats=c.execute("SELECT category,COUNT(*) FROM datara_personal_records WHERE user_id=? GROUP BY category",[uid]).fetchall()
    last=c.execute("SELECT MAX(collected_at) FROM datara_personal_records WHERE user_id=?",[uid]).fetchone()[0]
    c.close()
    return {"user_id":uid,"total":total,"sources":{r[0]:r[1] for r in sources},
      "categories":{r[0]:r[1] for r in cats},"last_collected":last,
      "configured_sources":len(SOURCES),"storage":"turso","scope":"personal"}

@app.get("/api/personal/cron")
def cron(authorization:str=Header(default="")):
    secret=os.getenv("CRON_SECRET","")
    if not secret or not hmac.compare_digest(authorization, "Bearer "+secret):
        raise HTTPException(401,"Unauthorized")
    c=db(); cursor=c.execute("SELECT last_user_id FROM datara_personal_cursor WHERE id=1").fetchone()[0]
    rows=c.execute("SELECT user_id FROM datara_accounts WHERE active=1 AND user_id>? ORDER BY user_id LIMIT 5",[cursor]).fetchall()
    if not rows:
        c.execute("UPDATE datara_personal_cursor SET last_user_id='' WHERE id=1"); c.commit()
        rows=c.execute("SELECT user_id FROM datara_accounts WHERE active=1 ORDER BY user_id LIMIT 5").fetchall()
    uids=[r[0] for r in rows]; c.close(); result=[]
    for uid in uids:
        try: result.append({"user_id":uid,**collect_for_user(uid,5)})
        except Exception as exc: result.append({"user_id":uid,"error":clean(exc)[:160]})
    if uids:
        c=db(); c.execute("UPDATE datara_personal_cursor SET last_user_id=? WHERE id=1",[uids[-1]]); c.commit(); c.close()
    return {"processed_users":len(result),"results":result,"mode":"scheduled_background_collection"}

MCP_TOOLS=[
 {"name":"search_knowledge","description":"Search only this API key owner's private DATARA knowledge base and return matching records with source URLs.","inputSchema":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer","minimum":1,"maximum":20,"default":8}},"required":["query"]}},
 {"name":"get_latest_data","description":"Retrieve the newest records in this API key owner's private DATARA knowledge base.","inputSchema":{"type":"object","properties":{"limit":{"type":"integer","minimum":1,"maximum":20,"default":8}}}},
 {"name":"get_knowledge_stats","description":"Get record counts and freshness for this private knowledge base.","inputSchema":{"type":"object","properties":{}}}
]

@app.post("/mcp")
async def mcp(payload:dict,authorization:str=Header(default="")):
    uid=user_from_header(authorization); method=payload.get("method"); rid=payload.get("id")
    if method=="notifications/initialized": return JSONResponse(status_code=202,content={})
    if method=="initialize":
        return {"jsonrpc":"2.0","id":rid,"result":{"protocolVersion":"2025-03-26","capabilities":{"tools":{"listChanged":False}},"serverInfo":{"name":"DATARA Personal Knowledge","version":"1.0.0"}}}
    if method=="ping": return {"jsonrpc":"2.0","id":rid,"result":{}}
    if method=="tools/list": return {"jsonrpc":"2.0","id":rid,"result":{"tools":MCP_TOOLS}}
    if method=="tools/call":
        params=payload.get("params") or {}; name=params.get("name"); args=params.get("arguments") or {}
        try:
            if name=="search_knowledge":
                q=str(args.get("query","")).strip()
                if len(q)<2: raise ValueError("query must contain at least two characters")
                result=search_user(uid,q,min(max(int(args.get("limit",8)),1),20))
            elif name=="get_latest_data":
                limit=min(max(int(args.get("limit",8)),1),20); c=db()
                rows=c.execute("""SELECT id,title,summary,url,source,category,published,collected_at,quality_score
                  FROM datara_personal_records WHERE user_id=? ORDER BY collected_at DESC LIMIT ?""",[uid,limit]).fetchall()
                c.close(); keys=["id","title","summary","url","source","category","published","collected_at","quality_score"]
                result=[dict(zip(keys,r)) for r in rows]
            elif name=="get_knowledge_stats":
                c=db(); total=c.execute("SELECT COUNT(*) FROM datara_personal_records WHERE user_id=?",[uid]).fetchone()[0]
                last=c.execute("SELECT MAX(collected_at) FROM datara_personal_records WHERE user_id=?",[uid]).fetchone()[0]
                sc=c.execute("SELECT COUNT(DISTINCT source) FROM datara_personal_records WHERE user_id=?",[uid]).fetchone()[0]
                c.close(); result={"records":total,"sources_with_data":sc,"last_collected":last,"scope":"personal"}
            else: raise ValueError("Unknown DATARA tool")
            return {"jsonrpc":"2.0","id":rid,"result":{"content":[{"type":"text","text":json.dumps(result,ensure_ascii=False,indent=2)}]}}
        except Exception as exc:
            return {"jsonrpc":"2.0","id":rid,"result":{"isError":True,"content":[{"type":"text","text":clean(exc)[:300]}]}}
    return {"jsonrpc":"2.0","id":rid,"error":{"code":-32601,"message":"Method not found"}}


# Brain 2.0 routes are additive; existing API paths and response shapes remain unchanged.
from api.brain import attach_personal_brain
attach_personal_brain(app, globals())
