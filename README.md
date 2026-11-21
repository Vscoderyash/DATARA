# DATARA

**From raw data to refined intelligence.**

DATARA is a lightweight data collection and discovery dashboard that fetches public RSS feeds, normalizes records, categorizes them, and exposes search/statistics/chat endpoints.

## API
- `GET /api/health`
- `GET /api/sources`
- `GET /api/collect` or `POST /api/collect`
- `GET /api/records?q=&category=&source=&limit=`
- `GET /api/stats`
- `POST /api/chat` with `{ "message": "..." }`

## Run locally
Install dependencies with `pip install -r requirements.txt`, then run `uvicorn api.index:app --reload`.

## Deploy
Import this repository into Vercel. The project uses `api/index.py` as a Python serverless API and `public/` for the static dashboard.

## Current limitations
Collection is request-triggered. Records are held in process memory and may disappear when the serverless instance restarts. Scheduled collection and durable storage are not yet configured. Add a database and scheduler for production use.

## Sources
Hacker News RSS, NASA news, BBC Technology, arXiv AI, and arXiv Computer Science.

## Shared knowledge search (v0.3)
- `GET /api/search?q=...` checks the currently collected dataset first.
- If no dataset match exists, it can call Google Programmable Search when configured.
- Search results are added to the current runtime dataset and become available to other requests served by the same runtime.
- This is **not yet durable cross-instance storage**. Serverless instances can have separate memory and restart; persistent shared storage is a next step.

### Optional Google Search setup
Configure these server-side environment variables in Vercel:
- `GOOGLE_CSE_API_KEY`
- `GOOGLE_CSE_ID`

Use Google Programmable Search Engine and its API; DATARA does not scrape Google's pages or access private user browsing history. API availability, quotas, and terms apply.
