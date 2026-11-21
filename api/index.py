from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import feedparser, hashlib, re
from datetime import datetime, timezone
from urllib.parse import urlparse

app = FastAPI(title="DATARA API", description="From raw data to refined intelligence.", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

FEEDS = [
    {"name":"Hacker News", "url":"https://hnrss.org/frontpage", "category":"Technology"},
    {"name":"NASA News", "url":"https://www.nasa.gov/news-release/feed/", "category":"Science"},
    {"name":"BBC Technology", "url":"https://feeds.bbci.co.uk/news/technology/rss.xml", "category":"Technology"},
    {"name":"arXiv AI", "url":"https://export.arxiv.org/rss/cs.AI", "category":"Research"},
    {"name":"arXiv Computer Science", "url":"https://export.arxiv.org/rss/cs", "category":"Research"},
]
records = {}

def clean(text):
    return re.sub(r"\\s+", " ", re.sub(r"<[^>]+>", " ", str(text or ""))).strip()

def parse_feed(source):
    parsed = feedparser.parse(source["url"])
    out=[]
    for entry in parsed.entries[:60]:
        url = entry.get("link","")
        title = clean(entry.get("title",""))
        if not title: continue
        key = hashlib.sha256((url or title).encode()).hexdigest()[:20]
        published = entry.get("published", entry.get("updated", ""))
        out.append({
            "id":key, "title":title, "summary":clean(entry.get("summary",""))[:1200],
            "url":url, "source":source["name"], "category":source["category"],
            "published":published, "collected_at":datetime.now(timezone.utc).isoformat()
        })
    return out

@app.get("/")
def root():
    return {"name":"DATARA","message":"From raw data to refined intelligence.","docs":"/docs"}

@app.get("/api/health")
def health():
    return {"status":"ok","name":"DATARA","records":len(records)}

@app.get("/api/sources")
def sources():
    return [{"name":s["name"],"url":s["url"],"category":s["category"]} for s in FEEDS]

@app.get("/api/collect")
@app.post("/api/collect")
def collect():
    fetched=0; errors=[]
    for source in FEEDS:
        try:
            items=parse_feed(source)
            for item in items:
                records[item["id"]]=item
            fetched += len(items)
        except Exception as e:
            errors.append({"source":source["name"],"error":str(e)})
    return {"fetched":fetched,"total":len(records),"errors":errors,"collected_at":datetime.now(timezone.utc).isoformat()}

@app.get("/api/records")
def get_records(q:str="", category:str="", source:str="", limit:int=Query(50,ge=1,le=200)):
    values=list(records.values())
    q=q.lower().strip()
    if q: values=[r for r in values if q in (r["title"]+" "+r["summary"]).lower()]
    if category: values=[r for r in values if r["category"].lower()==category.lower()]
    if source: values=[r for r in values if r["source"].lower()==source.lower()]
    values.sort(key=lambda x:x["collected_at"], reverse=True)
    return {"items":values[:limit],"count":len(values)}

@app.get("/api/stats")
def stats():
    by_category={}; by_source={}
    for r in records.values():
        by_category[r["category"]]=by_category.get(r["category"],0)+1
        by_source[r["source"]]=by_source.get(r["source"],0)+1
    return {"total":len(records),"categories":by_category,"sources":by_source}

class ChatRequest(BaseModel):
    message:str

@app.post("/api/chat")
def chat(body:ChatRequest):
    query=body.message.lower().strip()
    terms=[t for t in re.findall(r"[a-z0-9]+",query) if len(t)>2]
    scored=[]
    for r in records.values():
        text=(r["title"]+" "+r["summary"]).lower()
        score=sum(text.count(t) for t in terms)
        if score: scored.append((score,r))
    scored.sort(key=lambda x:x[0],reverse=True)
    matches=[r for _,r in scored[:5]]
    if not matches:
        answer="I couldn't find matching records in the currently collected dataset. Try collecting data or use different keywords."
    else:
        answer="Here are the most relevant records in DATARA's collected dataset:"
    return {"answer":answer,"results":matches,"matched":len(matches),"note":"Keyword retrieval over currently collected records; not an AI-generated analysis."}
