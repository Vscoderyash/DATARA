# DATARA

From raw data to refined intelligence.

DATARA is a personal knowledge engine and API. Each account receives an independent API key and an isolated knowledge index. The collector imports approved public RSS feeds, normalizes and deduplicates entries, and stores the resulting records under that account.

## Live application
- Main dashboard: https://datara-xi.vercel.app/
- Personal API and Claude setup: https://datara-xi.vercel.app/claude
- API documentation: /docs
- Health: /api/health
- MCP endpoint: /mcp

## Personal architecture
- POST /api/personal/register creates a personal API identity and returns its key once.
- Personal records are partitioned by user_id in Turso.
- API keys are stored as SHA-256 hashes; the original key is only returned at creation or rotation.
- Personal endpoints require Authorization: Bearer YOUR_DATARA_API_KEY.
- Claude Desktop connects through MCP and can call search_knowledge, get_latest_data and get_knowledge_stats.
- This is retrieval-based personal knowledge, not fine-tuning or automatic retraining of Claude.

## Personal API
| Method | Endpoint | Purpose |
|---|---|---|
| POST | /api/personal/register | Create a personal API identity |
| GET | /api/personal/me | Read account details |
| POST | /api/personal/rotate-key | Revoke the old key and issue a new one |
| POST | /api/personal/collect | Collect configured feeds into the caller's private index |
| GET | /api/personal/records | List/search personal records |
| POST | /api/personal/search | Search the personal index |
| GET | /api/personal/sources | Per-user source health |
| GET | /api/personal/stats | Personal index statistics |
| GET | /api/personal/cron | Scheduled background collection; requires CRON_SECRET |
| POST | /mcp | MCP JSON-RPC tools for Claude Desktop |

## Storage and environment
Required Vercel production variables:
- TURSO_DATABASE_URL
- TURSO_AUTH_TOKEN
- CRON_SECRET

Personal tables are created automatically. Verify /api/health and confirm turso_connected is true and durable_storage is true.

## Collection cadence and hosting limits
The current Vercel project is on the Hobby plan. Vercel Hobby cron supports daily scheduling, not frequent continuous polling. The project therefore configures a daily scheduled collection pass and offers manual collection. Frequent always-on collection requires a continuously running worker or a plan/platform that supports more frequent scheduled execution. A browser tab does not keep a serverless function alive.

The collector currently has 25 configured public RSS feeds. This is an initial curated registry, not a claim that 100 sources are already operational. Add sources only after checking feed health, terms, rate limits and quality. The collector stores feed metadata and summaries, not unrestricted copies of entire publisher sites.

## Claude Desktop
Open /claude for setup instructions. The MCP server exposes search_knowledge, get_latest_data and get_knowledge_stats. Use mcp-remote with the personal API key as an Authorization header. Keep the key private.

## Legacy shared dataset
The original shared dashboard and API remain available for backward compatibility. The new personal endpoints do not read or expose the legacy shared records.

## Local development
Install requirements with pip install -r requirements.txt, then run uvicorn api.index:app --reload for the legacy dashboard. The personal API is a separate FastAPI app in api/personal.py.
