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
Collection is request-triggered. Records are held in process memory when Oracle is not configured and may disappear when the serverless instance restarts. Scheduled collection is not yet configured.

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


## Turso (libSQL) persistent storage

DATARA uses Turso as its persistent shared database. Without Turso credentials, it falls back to runtime memory and data may disappear when serverless instances restart.

### Configure Turso
1. Create a Turso database.
2. Copy its database URL and generate an auth token.
3. In Vercel → DATARA → Settings → Environment Variables, add:
   - `TURSO_DATABASE_URL`
   - `TURSO_AUTH_TOKEN`
4. Redeploy. DATARA creates the `records` table automatically.

Never put database credentials in frontend code or Git. Verify the connection when `/api/health` reports Turso as configured.

### Storage behavior
Collection writes records to Turso when configured. Reads use the persistent dataset; otherwise the API uses runtime memory. This is shared persistence, not a data warehouse or unlimited storage.