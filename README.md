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


## Turso persistent shared storage (v0.5)

DATARA supports a shared Turso/libSQL database through Turso's HTTP API. When configured, feed records and Google Search API results are stored in a central database and can be read by separate serverless instances.

### Configure
1. Create a Turso account and a database.
2. Copy the database URL and create a database auth token.
3. In Vercel → DATARA → Settings → Environment Variables, add:
   - `TURSO_DATABASE_URL`: the database URL (typically starts with `libsql://`).
   - `TURSO_AUTH_TOKEN`: the database token. Keep it server-side; never commit or expose it in frontend code.
4. Redeploy.

DATARA creates its `records` table automatically on first use. `/api/collect` upserts collected feed items, `/api/search` persists Google Search API results, and `/api/records`, `/api/stats`, and `/api/chat` load shared records from Turso.

Without these environment variables, DATARA uses temporary runtime memory. Database connection has not been configured until the variables are added and a health check confirms durable storage.

### Limitations
- Collection is request-triggered; a scheduled collector is not yet implemented.
- Search uses collected records and optional Google Programmable Search; it does not scrape private user data.
- Free-tier quotas and storage limits are determined by Turso and may change.


## Oracle Autonomous Database storage (v0.6)

DATARA can also use Oracle Autonomous Database (OCI) as persistent storage. Oracle and Turso are supported as independent storage backends; if both are configured, DATARA writes to both and reads Oracle first, falling back to Turso.

### Configure Oracle
1. Create an Oracle Cloud account and an Always Free Autonomous Database, if available in your region/account.
2. Create a database user and note the service DSN, username, and password.
3. If the database requires a wallet, download its wallet ZIP and encode it as Base64. Configure the wallet values server-side.
4. In Vercel → DATARA → Settings → Environment Variables, configure:
   - `ORACLE_USER`
   - `ORACLE_PASSWORD`
   - `ORACLE_DSN` (service DSN)
   - Optional: `ORACLE_WALLET_BASE64`
   - Optional: `ORACLE_WALLET_PASSWORD`
5. Redeploy. DATARA creates its `records` table automatically on first connection.

Never put Oracle credentials or wallet data in frontend code or Git. Oracle connection has not been verified until credentials are configured and `/api/health` reports Oracle as configured.

### Storage behavior
- Feed collection writes to Oracle and/or Turso when configured.
- Reads prefer Oracle, then Turso, then runtime memory.
- When both databases are configured, write attempts are made to both; a successful write to either is reported as persisted.
- This is not a replication guarantee or transactional synchronization between providers.
