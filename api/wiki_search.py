"""Bounded live Wikipedia lookup for questions outside the local index."""
import json
from urllib.parse import urlencode
from urllib.request import Request

from api.collection import fetch_bytes


def search_wikipedia(query):
    if not query.strip():
        return []
    params = {
        "action": "query", "format": "json", "formatversion": "2",
        "generator": "search", "gsrsearch": query[:300], "gsrnamespace": "0",
        "gsrlimit": "3", "prop": "extracts|info", "exlimit": "3", "exintro": "1",
        "explaintext": "1", "inprop": "url",
    }
    request = Request("https://en.wikipedia.org/w/api.php?" + urlencode(params),
                      headers={"User-Agent": "DATARA/2.3 (https://datara-xi.vercel.app/; knowledge lookup)"})
    try:
        payload = json.loads(fetch_bytes(request, timeout=5, max_bytes=500_000, attempts=1))
        pages = sorted(payload.get("query", {}).get("pages", []), key=lambda p: p.get("index", 999))
        return [{"title": p["title"], "summary": p["extract"][:5000],
                 "url": p["fullurl"], "source": "Wikipedia", "category": "Wikipedia"}
                for p in pages if p.get("title") and p.get("extract") and p.get("fullurl")]
    except (OSError, ValueError, KeyError, TypeError):
        return []
