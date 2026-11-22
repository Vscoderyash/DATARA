from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import feedparser, hashlib, re, json, os
from datetime import datetime, timezone
from urllib.parse import urlparse, urlunparse, urlencode
from urllib.request import Request, urlopen

app = FastAPI(title="DATARA API", description="From raw data to refined intelligence.", version="0.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
FEEDS = [
    {"name":"Hacker News", "url":"https://hnrss.org/frontpage", "category":"Technology"},
    {"name":"NASA News", "url":"https://www.nasa.gov/news-release/feed/", "category":"Science"},
    {"name":"BBC Technology", "url":"https://feeds.bbci.co.uk/news/technology/rss.xml", "category":"Technology"},
    {"name":"arXiv AI", "url":"https://export.arxiv.org/rss/cs.AI", "category":"Research"},
    {"name":"arXiv Computer Science", "url":"https://export.arxiv.org/rss/cs", "category":"Research"},
]
# Runtime memory only. Configure a database before treating this as durable storage.
records = {}
source_status = {}
search_cache = {}

# Turso persistent shared storage (libSQL HTTP API).
def turso_configured():
    return bool(os.getenv("TURSO_DATABASE_URL") and os.getenv("TURSO_AUTH_TOKEN"))

def turso_endpoint():
    raw=os.getenv("TURSO_DATABASE_URL","").strip()
    if raw.startswith("libsql://"): raw="https://"+raw[len("libsql://"):]
    return raw.rstrip("/")+"/v2/pipeline"

def turso_value(value):
    if value is None: return {"type":"null"}
    if isinstance(value,bool): return {"type":"integer","value":"1" if value else "0"}
    if isinstance(value,int): return {"type":"integer","value":str(value)}
    if isinstance(value,float): return {"type":"float","value":str(value)}
    return {"type":"text","value":str(value)}

def turso_request(statements):
    if not turso_configured(): return None
    requests=[{"type":"execute","stmt":{"sql":sql,"args":[turso_value(v) for v in args]}} for sql,args in statements]
    requests.append({"type":"close"})
    req=Request(turso_endpoint(),data=json.dumps({"requests":requests}).encode(),headers={"Authorization":"Bearer "+os.getenv("TURSO_AUTH_TOKEN",""),"Content-Type":"application/json"},method="POST")
    with urlopen(req,timeout=15) as response: data=json.loads(response.read().decode())
    for result in data.get("results",[]):
        if result.get("type")=="error": raise RuntimeError(result.get("error",{}).get("message","Turso statement failed"))
    return data.get("results",[])

def ensure_turso_schema():
    turso_request([("CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, title TEXT NOT NULL, summary TEXT, url TEXT, source TEXT, category TEXT, published TEXT, collected_at TEXT, quality_score INTEGER, content_hash TEXT, tags_json TEXT)",[])])
    return True

# Oracle Autonomous Database support (thin driver; wallet optional).
def oracle_configured():
    return bool(os.getenv("ORACLE_USER") and os.getenv("ORACLE_PASSWORD") and os.getenv("ORACLE_DSN"))

def oracle_connect():
    import oracledb
    wallet_b64=os.getenv("ORACLE_WALLET_BASE64")
    if wallet_b64:
        import base64, tempfile, zipfile
        wallet_dir=os.path.join(tempfile.gettempdir(),"datara-oracle-wallet")
        os.makedirs(wallet_dir,exist_ok=True)
        wallet_zip=os.path.join(tempfile.gettempdir(),"datara-oracle-wallet.zip")
        with open(wallet_zip,"wb") as f: f.write(base64.b64decode(wallet_b64))
        with zipfile.ZipFile(wallet_zip) as z: z.extractall(wallet_dir)
        return oracledb.connect(user=os.getenv("ORACLE_USER"),password=os.getenv("ORACLE_PASSWORD"),dsn=os.getenv("ORACLE_DSN"),wallet_location=wallet_dir,wallet_password=os.getenv("ORACLE_WALLET_PASSWORD") or None)
    return oracledb.connect(user=os.getenv("ORACLE_USER"),password=os.getenv("ORACLE_PASSWORD"),dsn=os.getenv("ORACLE_DSN"))

def ensure_oracle_schema(conn):
    cur=conn.cursor()
    try:
        cur.execute("SELECT 1 FROM records WHERE 1=0")
    except Exception as e:
        if "ORA-00942" not in str(e): raise
        cur.execute("CREATE TABLE records (id VARCHAR2(64) PRIMARY KEY, title VARCHAR2(1000) NOT NULL, summary VARCHAR2(4000), url VARCHAR2(2000), source VARCHAR2(300), category VARCHAR2(300), published VARCHAR2(500), collected_at VARCHAR2(100), quality_score NUMBER, content_hash VARCHAR2(128), tags_json CLOB)")
        conn.commit()
    finally: cur.close()

def persist_oracle_records(items):
    if not oracle_configured() or not items: return False
    try:
        conn=oracle_connect(); ensure_oracle_schema(conn); cur=conn.cursor()
        sql="MERGE INTO records dst USING (SELECT :1 id,:2 title,:3 summary,:4 url,:5 source,:6 category,:7 published,:8 collected_at,:9 quality_score,:10 content_hash,:11 tags_json FROM dual) src ON (dst.id=src.id) WHEN MATCHED THEN UPDATE SET dst.title=src.title,dst.summary=src.summary,dst.url=src.url,dst.source=src.source,dst.category=src.category,dst.published=src.published,dst.collected_at=src.collected_at,dst.quality_score=src.quality_score,dst.content_hash=src.content_hash,dst.tags_json=src.tags_json WHEN NOT MATCHED THEN INSERT (id,title,summary,url,source,category,published,collected_at,quality_score,content_hash,tags_json) VALUES (src.id,src.title,src.summary,src.url,src.source,src.category,src.published,src.collected_at,src.quality_score,src.content_hash,src.tags_json)"
        for r in items:
            cur.execute(sql,[r.get("id"),r.get("title"),r.get("summary"),r.get("url"),r.get("source"),r.get("category"),r.get("published"),r.get("collected_at"),r.get("quality_score"),r.get("content_hash"),json.dumps(r.get("tags",[]))])
        conn.commit(); cur.close(); conn.close(); return True
    except Exception as e:
        print("Oracle upsert failed:",clean(str(e))[:300]); return False

def load_oracle_records(limit=200):
    if not oracle_configured(): return []
    try:
        conn=oracle_connect(); ensure_oracle_schema(conn); cur=conn.cursor()
        cur.execute("SELECT id,title,summary,url,source,category,published,collected_at,quality_score,content_hash,tags_json FROM records ORDER BY collected_at DESC FETCH FIRST :lim ROWS ONLY",lim=limit)
        rows=[]
        for row in cur.fetchall():
            item=dict(zip(["id","title","summary","url","source","category","published","collected_at","quality_score","content_hash","tags_json"],row))
            if hasattr(item.get("tags_json"),"read"): item["tags_json"]=item["tags_json"].read()
            try: item["quality_score"]=int(item.get("quality_score") or 0)
            except Exception: item["quality_score"]=0
            try: item["tags"]=json.loads(item.pop("tags_json") or "[]")
            except Exception: item["tags"]=[]
            rows.append(item); records[item["id"]]=item
        cur.close(); conn.close(); return rows
    except Exception as e:
        print("Oracle read failed:",clean(str(e))[:300]); return []

def persist_records(items):
    if not items: return False
    persisted=False
    if turso_configured():
        try:
            ensure_turso_schema()
            statements=[]
            for r in items:
                statements.append(("INSERT INTO records (id,title,summary,url,source,category,published,collected_at,quality_score,content_hash,tags_json) VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET title=excluded.title,summary=excluded.summary,url=excluded.url,source=excluded.source,category=excluded.category,published=excluded.published,collected_at=excluded.collected_at,quality_score=excluded.quality_score,content_hash=excluded.content_hash,tags_json=excluded.tags_json",[r.get("id"),r.get("title"),r.get("summary"),r.get("url"),r.get("source"),r.get("category"),r.get("published"),r.get("collected_at"),r.get("quality_score"),r.get("content_hash"),json.dumps(r.get("tags",[]))]))
            turso_request(statements); persisted=True
        except Exception as e: print("Turso upsert failed:",clean(str(e))[:300])
    if oracle_configured(): persisted=persist_oracle_records(items) or persisted
    return persisted

def load_records(limit=200):
    rows=load_oracle_records(limit=limit)
    if rows: return rows
    if not turso_configured(): return []
    try:
        ensure_turso_schema()
        results=turso_request([("SELECT id,title,summary,url,source,category,published,collected_at,quality_score,content_hash,tags_json FROM records ORDER BY collected_at DESC LIMIT ?",[limit])])
        result=results[0].get("response",{}).get("result",{})
        cols=[col.get("name") for col in result.get("cols",[])]
        rows=[]
        for row in result.get("rows",[]):
            vals=[v.get("value") if isinstance(v,dict) else v for v in row]
            item=dict(zip(cols,vals))
            try: item["quality_score"]=int(item.get("quality_score") or 0)
            except Exception: item["quality_score"]=0
            try: item["tags"]=json.loads(item.pop("tags_json") or "[]")
            except Exception: item["tags"]=[]
            rows.append(item); records[item["id"]]=item
        return rows
    except Exception as e:
        print("Turso read failed:",clean(str(e))[:300]); return []

def turso_search(query, limit=10):
    rows=load_records(limit=500)
    terms=[t for t in re.findall(r"[a-z0-9]+",query.lower()) if len(t)>2][:4]
    ranked=[]
    for r in rows:
        text=(r.get("title","")+" "+r.get("summary","")).lower()
        score=sum(text.count(t) for t in terms)
        if score: ranked.append((score,r))
    ranked.sort(key=lambda x:(x[0],x[1].get("quality_score",0)),reverse=True)
    return [r for _,r in ranked[:limit]]

def clean(value):
    text = re.sub(r"<[^>]+>", " ", str(value or ""))
    return re.sub(r"\s+", " ", text).strip()

def normalize_url(url):
    try:
        p = urlparse(str(url or "").strip())
        if p.scheme not in ("http", "https") or not p.netloc: return ""
        return urlunparse((p.scheme.lower(), p.netloc.lower(), p.path.rstrip("/"), "", p.query, ""))
    except Exception: return ""

def quality_score(title, summary, url, published):
    score = 0
    if title and len(title) >= 12: score += 30
    if summary and len(summary) >= 80: score += 30
    if normalize_url(url): score += 20
    if published: score += 20
    return score

def parse_feed(source):
    req = Request(source["url"], headers={"User-Agent":"DATARA/0.2 (+public research feed collector)"})
    with urlopen(req, timeout=12) as response: raw = response.read(2_000_000)
    parsed = feedparser.parse(raw); out=[]; now=datetime.now(timezone.utc).isoformat()
    for entry in parsed.entries[:60]:
        url=normalize_url(entry.get("link","")); title=clean(entry.get("title",""))
        summary=clean(entry.get("summary",entry.get("description","")))[:1200]
        if not title: continue
        key=hashlib.sha256((url or title.lower()).encode("utf-8")).hexdigest()[:20]
        published=entry.get("published",entry.get("updated",""))
        out.append({"id":key,"title":title,"summary":summary,"url":url,"source":source["name"],"category":source["category"],"published":published,"collected_at":now,"quality_score":quality_score(title,summary,url,published),"content_hash":hashlib.sha256((title+summary).encode("utf-8")).hexdigest(),"tags":[source["category"].lower()]})
    return out

@app.get("/")
def root(): return {"name":"DATARA","message":"From raw data to refined intelligence.","docs":"/docs","version":"0.2.0"}
@app.get("/api/health")
def health(): return {"status":"ok","name":"DATARA","records":len(records),"storage":"oracle+turso" if oracle_configured() and turso_configured() else "oracle" if oracle_configured() else "turso" if turso_configured() else "runtime-memory","durable_storage":oracle_configured() or turso_configured(),"oracle_configured":oracle_configured(),"turso_configured":turso_configured()}
@app.get("/api/sources")
def sources(): return [{"name":s["name"],"url":s["url"],"category":s["category"],"status":source_status.get(s["name"],{"status":"not_checked"})} for s in FEEDS]
@app.get("/api/collect")
@app.post("/api/collect")
def collect():
    fetched=0; added=0; updated=0; errors=[]
    for source in FEEDS:
        try:
            items=parse_feed(source); source_status[source["name"]]={"status":"healthy","checked_at":datetime.now(timezone.utc).isoformat(),"items":len(items)}; fetched+=len(items)
            for item in items:
                old=records.get(item["id"])
                if old is None: added+=1
                elif old.get("content_hash") != item["content_hash"]: updated+=1
                records[item["id"]]=item
            persist_records(items)
        except Exception as e:
            message=clean(str(e))[:240]; source_status[source["name"]]={"status":"error","checked_at":datetime.now(timezone.utc).isoformat(),"error":message}; errors.append({"source":source["name"],"error":message})
    return {"fetched":fetched,"added":added,"updated":updated,"total":len(records),"errors":errors,"collected_at":datetime.now(timezone.utc).isoformat(),"storage":"oracle+turso" if oracle_configured() and turso_configured() else "oracle" if oracle_configured() else "turso" if turso_configured() else "runtime-memory","persisted":oracle_configured() or turso_configured()}
@app.get("/api/records")
def get_records(q:str="",category:str="",source:str="",limit:int=Query(50,ge=1,le=200)):
    values=list(records.values()); q=q.lower().strip()
    if turso_configured(): values=load_records(limit=200) or values
    if q: values=[r for r in values if q in (r["title"]+" "+r["summary"]).lower()]
    if category: values=[r for r in values if r["category"].lower()==category.lower()]
    if source: values=[r for r in values if r["source"].lower()==source.lower()]
    values.sort(key=lambda x:x["collected_at"],reverse=True)
    return {"items":values[:limit],"count":len(values)}
@app.get("/api/search")
def shared_search(q:str=Query(...,min_length=2),limit:int=Query(10,ge=1,le=20)):
    # Search the shared collected dataset first; optionally use Google Programmable Search.
    query=q.lower().strip()
    terms=[t for t in re.findall(r"[a-z0-9]+",query) if len(t)>2]
    ranked=[]
    for r in records.values():
        text=(r.get("title","")+" "+r.get("summary","")).lower()
        score=sum(text.count(t) for t in terms)
        if score: ranked.append((score,r))
    ranked.sort(key=lambda x:(x[0],x[1].get("quality_score",0)),reverse=True)
    if ranked:
        return {"query":q,"results":[r for _,r in ranked[:limit]],"mode":"shared-knowledge","cached":True}
    cache_key=hashlib.sha256(query.encode()).hexdigest()
    if cache_key in search_cache:
        return {"query":q,"results":search_cache[cache_key],"mode":"memory-cache","cached":True}
    api_key=os.getenv("GOOGLE_CSE_API_KEY"); cse_id=os.getenv("GOOGLE_CSE_ID")
    if not api_key or not cse_id:
        return {"query":q,"results":[],"mode":"not-configured","cached":False,"message":"No match in DATARA's current dataset. Google Search integration requires GOOGLE_CSE_API_KEY and GOOGLE_CSE_ID."}
    params=urlencode({"key":api_key,"cx":cse_id,"q":q,"num":min(limit,10)})
    req=Request("https://www.googleapis.com/customsearch/v1?"+params,headers={"User-Agent":"DATARA/0.3"})
    try:
        with urlopen(req,timeout=10) as response: data=json.loads(response.read().decode())
        results=[]
        for entry in data.get("items",[]):
            url=normalize_url(entry.get("link","")); title=clean(entry.get("title","")); summary=clean(entry.get("snippet",""))
            if not title or not url: continue
            item={"id":hashlib.sha256((url or title.lower()).encode()).hexdigest()[:20],"title":title,"summary":summary,"url":url,"source":urlparse(url).netloc,"category":"Web Search","published":"","collected_at":datetime.now(timezone.utc).isoformat(),"quality_score":quality_score(title,summary,url,""),"content_hash":hashlib.sha256((title+summary).encode()).hexdigest(),"tags":["web","search"]}
            records[item["id"]]=item
            results.append(item)
        search_cache[cache_key]=results
        return {"query":q,"results":results,"mode":"google-search-api","cached":False,"added_to_shared_dataset":len(results)}
    except Exception as e:
        return {"query":q,"results":[],"mode":"search-error","cached":False,"error":clean(str(e))[:200]}

@app.get("/api/records/{record_id}")
def get_record(record_id:str): return records.get(record_id,{"error":"Record not found"})
@app.get("/api/stats")
def stats():
    by_category={}; by_source={}; scores=[]
    for r in records.values():
        by_category[r["category"]]=by_category.get(r["category"],0)+1; by_source[r["source"]]=by_source.get(r["source"],0)+1; scores.append(r.get("quality_score",0))
    return {"total":len(records),"categories":by_category,"sources":by_source,"average_quality":round(sum(scores)/len(scores),1) if scores else 0,"last_collected":max((r["collected_at"] for r in records.values()),default=None),"storage":"oracle+turso" if oracle_configured() and turso_configured() else "oracle" if oracle_configured() else "turso" if turso_configured() else "runtime-memory","durable_storage":oracle_configured() or turso_configured()}
class ChatRequest(BaseModel): message:str
@app.post("/api/chat")
def chat(body:ChatRequest):
    query=body.message.lower().strip(); terms=[t for t in re.findall(r"[a-z0-9]+",query) if len(t)>2]; scored=[]
    for r in records.values():
        text=(r["title"]+" "+r["summary"]).lower(); score=sum(text.count(t) for t in terms)
        if score: scored.append((score,r))
    scored.sort(key=lambda x:(x[0],x[1].get("quality_score",0)),reverse=True); matches=[r for _,r in scored[:5]]
    answer="Here are the most relevant records from DATARA's collected dataset:" if matches else "No matching records were found in the currently collected dataset. Try collecting data or different keywords."
    return {"answer":answer,"results":matches,"matched":len(matches),"note":"Keyword retrieval, ranked by keyword matches and record quality. This is not an AI-generated analysis."}
