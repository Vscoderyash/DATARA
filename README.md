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


## Oracle Autonomous Database storage (v0.6)

DATARA can also use Oracle Autonomous Database (OCI) as persistent storage. Oracle is the supported persistent storage backend.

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
