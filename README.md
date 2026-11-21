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


## Supabase persistent shared storage (v0.4)

DATARA can use Supabase PostgreSQL to persist collected and Google Search API results across serverless instances and users.

### Setup
1. Create a Supabase project.
2. In Supabase Dashboard → SQL Editor, run the contents of `supabase/schema.sql`.
3. In Vercel → Project → Settings → Environment Variables, add:
   - `SUPABASE_URL`: your Supabase project URL (for example `https://<project-ref>.supabase.co`).
   - `SUPABASE_SERVICE_ROLE_KEY`: the server-side service-role key from Supabase API settings. **Never put this key in the frontend or commit it.**
4. Redeploy DATARA.

When these variables are configured, `/api/collect` upserts records into the shared `records` table, `/api/search` checks Supabase first, and `/api/records` and `/api/stats` read persistent data. Without the variables, the API falls back to runtime memory and reports that storage is not durable.

### Important
- Supabase is not configured until the project is created, schema SQL is run, and Vercel environment variables are set.
- Current collection is still request-triggered; scheduled/background collection is not implemented yet.
- Search results depend on the records actually collected and any separately configured Google Programmable Search API.
