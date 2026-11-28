# DATARA

**From raw data to refined intelligence.**

DATARA is a public-information discovery dashboard and API. It collects selected public RSS feeds, cleans and normalizes entries, removes duplicates by stable IDs, assigns source categories, calculates a metadata completeness score, and stores records in Turso (libSQL).

## Live application

- Dashboard: deployed from the `main` branch on Vercel.
- API health: `/api/health`
- Interactive API documentation: `/docs`

## Current capabilities

- Responsive dashboard with dataset search, category/source filters, collection controls, and source health monitoring.
- Public RSS collection from Hacker News, NASA News, BBC Technology, arXiv AI, and arXiv Computer Science.
- Normalized records with title, summary, source, category, publication date, canonical URL, content hash, tags, and quality score.
- Persistent shared storage through Turso.
- Dataset search and ranked keyword-based question retrieval.
- Optional Google Programmable Search integration when server-side credentials are configured.
- API endpoints for health, sources, collection, records, search, statistics, record lookup, and dataset Q&A.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | API and Turso connection diagnostics |
| GET | `/api/sources` | Configured feeds and their latest status |
| GET / POST | `/api/collect` | Fetch, normalize, deduplicate, and store feed entries |
| GET | `/api/records?q=&category=&source=&limit=` | Search and filter stored records |
| GET | `/api/records/{record_id}` | Retrieve one record |
| GET | `/api/search?q=&limit=` | Search the dataset, then optionally Google Programmable Search |
| GET | `/api/stats` | Record totals, category/source counts, and quality score |
| POST | `/api/chat` | Keyword-based retrieval over the collected dataset |

## Deployment and storage

The project uses `api/index.py` as a FastAPI serverless function and `public/index.html` as the dashboard.

Set these environment variables in Vercel (server-side only):

- `TURSO_DATABASE_URL`
- `TURSO_AUTH_TOKEN`

Optional wider-web search:

- `GOOGLE_CSE_API_KEY`
- `GOOGLE_CSE_ID`

Never commit credentials or expose them in frontend JavaScript. The API creates its `records` table automatically. Check `/api/health` and confirm `turso_connected: true`, `storage: "turso"`, and `durable_storage: true`.

## Important limitations

- Collection is request-triggered. A user or external scheduler must call `POST /api/collect`; continuous background collection is not enabled by this repository alone.
- The included chat endpoint uses keyword matching and ranking. It is not an LLM and does not generate independent analysis.
- Wider web search requires a Google Programmable Search Engine and API credentials, with applicable quotas and terms.
- DATARA indexes selected public sources; it does not crawl the entire internet, collect private user browsing history, or guarantee completeness or accuracy.
- Verify important claims against the original publisher and respect source terms and copyright.

## Local development

```bash
pip install -r requirements.txt
uvicorn api.index:app --reload
```
