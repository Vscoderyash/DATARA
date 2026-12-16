# DATARA

From raw data to refined intelligence.

DATARA is a personal knowledge engine and API. Each account receives an independent API key and an isolated knowledge index. The collector imports approved public RSS feeds, normalizes and deduplicates entries, and stores the resulting records under that account.

## Live application
- Main dashboard: https://datara-xi.vercel.app/
- Personal API and Claude setup: https://datara-xi.vercel.app/claude
- Shared API documentation: /api/docs
- Personal API documentation: /api/personal/docs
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
| GET | /api/personal/health | Check personal storage and collector configuration |
| GET | /api/personal/me | Read account details |
| POST | /api/personal/rotate-key | Revoke the old key and issue a new one |
| POST | /api/personal/revoke-key | Permanently revoke the current key |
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
The production Vercel Cron Jobs in `vercel.json` run daily (`0 3 * * *` and `0 4 * * *`, UTC). Vercel Hobby permits one run per day per cron with up to 59 minutes of timing variance; Pro and Enterprise permit once per minute. The project's Vercel plan must be checked in the Vercel dashboard before changing these schedules. The shared collector also has an optional GitHub Actions schedule in `.github/workflows/collect.yml` that requests a run every five minutes. Enable it by setting the Actions repository variable `DATARA_COLLECTION_ENABLED` to `true` and adding the Actions secret `DATARA_CRON_SECRET` with the same value as Vercel's `CRON_SECRET`. It skips safely if either setting is missing. GitHub scheduled runs are best-effort and may be delayed or dropped, and can be disabled after 60 days without repository activity; inspect Actions run history before treating that cadence as active. The daily Vercel schedule remains the fallback.

Each shared collection run uses a durable Turso lease. Public Wikipedia collection is limited to one request per 15 minutes, and per-user collection is limited server-side to one five-feed batch every five minutes per key. Source requests retry transient network and server errors once, with bounded timeouts and response sizes. The status API and dashboard report the schedule, latest collector trigger, last Wikipedia and feed events, the Vercel secret's configured/not-detected state, and recent source failure reasons. A visible personal page asks for another batch every five minutes; this is active-tab collection, not a permanently running worker or real-time streaming.

The registry contains 105 feed streams: 25 curated publisher/research RSS feeds plus 80 Google News RSS topic searches. The Google News streams are topic queries, not 80 separate publishers and not full Google Search access. Each collection request processes only five feeds to stay within serverless execution limits. For one active user, the visible tab can cycle the registry in roughly 21 minutes if requests succeed; the daily scheduled background pass alone cycles it more slowly. Feed health is tracked per user. The collector stores feed metadata and summaries, not unrestricted copies of entire publisher sites.

## Claude Desktop
Open /claude for setup instructions. The MCP server exposes search_knowledge, get_latest_data and get_knowledge_stats. Use mcp-remote with the personal API key as an Authorization header. Keep the key private.

## Legacy shared dataset
The original shared dashboard and API remain available for backward compatibility. The new personal endpoints do not read or expose the legacy shared records.

## Local development
Install requirements with pip install -r requirements.txt, then run uvicorn api.index:app --reload for the legacy dashboard. The personal API is a separate FastAPI app in api/personal.py.

Run the lightweight route and persistence regression tests with:

```bash
python -m unittest discover -s tests -v
```


## DATARA Brain 2.0

Brain 2.0 adds deterministic, explainable retrieval ranking without changing legacy API routes:
- Shared brain status: `GET /api/brain`
- Shared brain search: `GET /api/brain/search?q=...`
- Personal brain status: `GET /api/personal/brain` (Bearer personal API key)
- Personal brain search: `GET /api/personal/brain/search?q=...` (Bearer personal API key)
- Personal feedback: `POST /api/personal/brain/feedback` with `{"record_id":"...","rating":1}` or rating -1.

Ranking combines lexical relevance, existing quality scores, publication freshness and (for personal search) the account owner's explicit record feedback. Feedback is isolated by user_id. The feedback table is additive and does not alter or delete existing records.

### Learning versus model training

Collection and retrieval improvements run without paid model calls. The brain endpoints report eligible high-quality records as *training candidates*, not trained examples or a trained model. Fine-tuning remains disabled and no training job is launched automatically. A later fine-tuning workflow must require explicit approval, dataset review, privacy checks and a cost estimate before any external provider is called. Private records must never enter the shared training set.

### Tests

Run Brain 2.0 unit tests with:

```bash
python -m unittest discover -s tests -p 'test_brain.py' -v
```


## Incremental knowledge ingestion (2.1)

- The shared collector runs daily in the background and includes a bounded Wikipedia category batch.
- Wikipedia ingestion starts with 20 broad categories and stores plain-text introductory extracts with canonical source URLs. It uses MediaWiki continuation tokens, so batches resume instead of restarting.
- Each batch is capped at 35 pages, deduplicated by Wikipedia page ID and content hash, and stored in the existing Turso `records` table. Existing rows and personal records are not deleted.
- `GET /api/ingestion/status` reports the actual Wikipedia record count and latest ingestion event.
- `POST /api/ingestion/wikipedia` requests one additional batch.
- `GET /v1/models` and `POST /v1/chat/completions` (also available under `/mcp/v1/`) provide an OpenAI-shaped **retrieval bridge** called `datara-brain`. It returns source-attributed DATARA context; it is not a language model and does not generate independent reasoning by itself.
- The dashboard's data-flow animation is tied to an ingestion event with status `running`; it is not a decorative always-on animation.

### Important coverage limits

This is not a complete Wikipedia mirror. It indexes introductory extracts from selected categories in small scheduled batches. A complete Wikipedia import requires a dedicated bulk-import worker, substantial storage, and ongoing dump processing; a Vercel serverless request is not suitable for importing the entire encyclopedia. The 1,000-website directory is a target, not a currently populated or verified source count. The current shared publisher feeds remain the existing five RSS feeds. Do not interpret a target count as live coverage.

The retrieval bridge does not remove Claude/ChatGPT usage limits or replace their language models. For Claude Desktop, use an MCP-compatible connection; for another client, use its supported custom OpenAI-compatible endpoint or tool/connector mechanism. DATARA itself does not require a third-party model API key to collect or retrieve data.


## Shared source registry and ingestion

The shared Brain now uses the same curated source directory as the personal collector:
- 25 publisher/research RSS feeds
- 80 Google News topic-search RSS streams
- 105 configured feed streams total; topic searches are not separate publishers and do not provide unrestricted Google Search access.
- The scheduled shared collector processes two registry streams per run, alongside one bounded Wikipedia batch. The visible personal page requests another five-feed personal batch every five minutes; the API enforces a per-key cooldown.
- The source directory is visible at `GET /api/sources/registry`; actual collection health and coverage are reported by `GET /api/ingestion/status`.
- `POST /api/ingestion/sources` is protected by the Vercel `CRON_SECRET` bearer token.
- Shared scheduled and chat-triggered collection use a Turso-backed lease and cooldown so separate serverless instances cannot all start collection at once.
- Failed source streams remain at the durable cursor for up to two scheduled retries before the cursor advances and revisits them on the next cycle.
- Retrieval query normalization removes common question words and ranking now gives stronger weight to title matches than incidental summary matches.

The configured feed streams are not 1,000 independent websites. The 1,000-source target remains future work and must be populated with verified publishers and official feeds before being counted as achieved.


## Hybrid retrieval (Brain 2.1)

Shared and personal retrieval combine explicit concept aliases, field-weighted lexical ranking, corpus-aware IDF, sparse TF-IDF cosine similarity, freshness, quality, and personal feedback. The vector layer is calculated from words and adjacent word pairs at request time; it is a lightweight sparse vector model, not a neural embedding model and does not claim deep semantic understanding. A separately hosted embedding model can be added later without coupling knowledge ingestion to model training.


## DATARA 10M model (experimental)
- A separate local decoder-only model is defined in `training/model.py`.
- Its current architecture has 10,164,288 trainable parameters; the model checks that it meets the 10M minimum.
- The shared Brain corpus can be exported in authenticated pages through `GET /api/model/corpus`; requests require `Authorization: Bearer CRON_SECRET`.
- The export contains only public shared records and includes the record ID, content hash, source, and source URL; it does not export private user indexes.
- The optional local training dependencies are in `requirements-training.txt`; follow `training/README.md`.
- Training is not performed by the Vercel deployment. The checkpoint is created only after a local training run completes.
- The 10M model is an untrained experimental configuration, not a replacement for a modern foundation model. Parameter count alone is not a quality measure.
- Brain retrieval and model weights are separate: adding records updates retrieval immediately, while changing model weights requires a separate training run. Automatic collection does not perform forward passes, calculate loss, run backpropagation, or update model parameters.
- API keys are created and stored as hashes for the personal MCP service. A trained-model API and inference host are not configured or deployed by this repository yet; do not use `datara-brain` as if it were generated model output.

