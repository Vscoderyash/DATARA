# DATARA

DATARA collects source-linked public information into a shared Brain, cleans and deduplicates records, and serves retrieval-grounded answers through its own API and compact trained models.

## Live application

- Brain dashboard: https://datara-xi.vercel.app/
- Connect an app and manage a DATARA key: https://datara-xi.vercel.app/claude
- API base URL: `https://datara-xi.vercel.app/v1`
- Health: `https://datara-xi.vercel.app/api/health`
- Shared ingestion status: `https://datara-xi.vercel.app/api/ingestion/status`
- API docs: `https://datara-xi.vercel.app/api/docs`

## Connect an app to DATARA

1. Open `/claude` and create a DATARA API key, or enter a key you already have.
2. Choose a model listed by `GET /v1/models`.
3. Configure your chat client to use `https://datara-xi.vercel.app/v1` as its custom OpenAI-compatible base URL.
4. Send `POST /v1/chat/completions` with `Authorization: Bearer YOUR_DATARA_API_KEY`.

Example request:

```javascript
const response = await fetch("https://datara-xi.vercel.app/v1/chat/completions", {
  method: "POST",
  headers: {
    Authorization: `Bearer ${process.env.DATARA_API_KEY}`,
    "Content-Type": "application/json"
  },
  body: JSON.stringify({
    model: "datara-1m",
    messages: [{ role: "user", content: "What does DATARA know about machine learning?" }],
    max_tokens: 96,
    stream: true
  })
});
```

The compact models select an answer span from retrieved evidence and return its surrounding source sentence. Responses identify this as `datara.answer_mode: extractive_qa`; they are not freely generated prose. When no usable span is available the API returns a source excerpt. Responses carry source links. These models need evidence and are not general-purpose assistants. `datara-brain` returns retrieved records without a model. The chat API accepts positive `max_tokens` values and caps model output at 128 tokens; source links and retrieval-only records may be longer. The chat API limits each key to one request per second. It does not forward messages to an outside AI provider.

Chat retrieval uses recent user messages to resolve explicit follow-ups such as “How does it work?” Include the preceding messages in `messages` to enable this. Retrieved excerpts are ranked for relevance and selected to reduce repeated information across sources. A new topic without a follow-up reference is searched independently.

The chat also searches an attributed index of Stanford SQuAD 1.1 training questions and Wikipedia answer sentences. It uses close question matches and exact article titles, with links to the source article. Simple arithmetic and percentages are calculated directly. The index broadens factual coverage; it does not make the compact models general-purpose assistants. See [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) and [training instructions](training/README.md).

Keys are created by `POST /api/personal/register`. Only SHA-256 hashes are stored. The raw key is shown once; rotate it with `POST /api/personal/rotate-key` or revoke it with `POST /api/personal/revoke-key`. The same key authorizes the shared chat endpoint and that account's separate private collection features. Keep it in your server's environment, not public browser code.

## Available DATARA models

| Model ID | Trainable parameters | Behavior |
|---|---:|---|
| `datara-100k` | 101,282 | Extractive question answering |
| `datara-500k` | 500,082 | Extractive question answering |
| `datara-1m` | 1,000,130 | Extractive question answering |
| `datara-brain` | Retrieval service | Returns retrieved source records without model generation |
| `datara-coder-1m` | 1,000,000 | From-scratch causal text-and-code generation |
| `datara-coder-5m` | 5,000,000 | From-scratch causal text-and-code generation |
| `datara-coder-10m` | 9,072,960 | Approximately 10M from-scratch causal text-and-code generation |

The DATARA Connect page now selects `datara-coder-10m` by default when the live model catalog is available, and uses the API's full 128-token response limit for a new JARVIS connection. Select a smaller model or reply limit there if needed. The model is first-party DATARA inference; JARVIS receives the selected model ID and calls the DATARA API.

Model IDs appear in `GET /v1/models` only when NumPy inference weights (or their verified parts), tokenizer, and training manifest are present in the deployment. Training uses PyTorch locally; the deployed API runs the same compact models with NumPy, keeping the serverless package small. Each trained model folder includes its weights, tokenizer, configuration, training/validation counts, loss, and digests. The corpus and intermediate training data stay local and are not committed.

### Needlepack context compression

Coder chat requests use Needlepack to choose distinct, query-relevant source sentences and fit them to the selected model's actual BPE token budget. The full Brain records and source URLs remain stored as before; Needlepack only compacts the evidence placed in the model prompt, so the 256-token context can carry more distinct evidence with less repetition. In a local three-record vehicle/battery example, the old excerpts used 336 BPE tokens; Needlepack kept three relevant evidence lines in 82 tokens, about 76% fewer. Savings depend on the query and source overlap. Non-streaming responses report `datara.context_pack` counts; streaming responses include the same metrics on the initial chunk. The metrics compare the old title-plus-400-character excerpts with the packed evidence and report the final prompt token count.

The shared Brain is continuously updated by bounded scheduled and manually requested batches. Adding records changes retrieval immediately; it does not train or change model parameters. A new training run is required to update model weights.

## Collection and schedule

The Brain stores shared public records in Turso. `GET /api/ingestion/status` reports the real record totals, source health, last event, latest scheduled-run evidence, and recent failures. A manual Wikipedia batch can be requested from the Brain dashboard or `POST /api/ingestion/wikipedia`; the public endpoint applies a shared 15-minute cooldown and a collection lease. Collection records keep their source URLs.

Production has Vercel Cron jobs at `0 3 * * *` and `0 4 * * *` UTC. The Vercel schedule is the daily fallback. A GitHub Actions workflow is prepared for shared collection every five minutes. It runs only after both repository settings are configured:

- Actions variable `DATARA_COLLECTION_ENABLED=true`
- Actions secret `DATARA_CRON_SECRET`, set to the existing production `CRON_SECRET`

The secret must be copied through GitHub's encrypted Actions secret settings; never commit it or put it in the browser. The workflow skips if either setting is missing. GitHub scheduled runs are best effort and the schedule's actual last run is shown only when recorded by the collector. See [Vercel Cron usage limits](https://vercel.com/docs/schedules/cron-jobs/usage-and-pricing) and [GitHub scheduled workflow behavior](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule) before changing the interval.

Each scheduled shared run collects one bounded Wikipedia category batch and a small feed batch. Feed sources are configured as 25 publisher/research RSS feeds plus 80 Google News topic streams; the topic streams are searches, not 80 independent publishers. The collector uses durable shared concurrency limits, retry state, source ID and normalized content deduplication, and avoids replacing better saved summaries with empty or degraded content.

## Training the current models

The current readers train on Stanford SQuAD 1.1 questions and Wikipedia passages, with a separate official development split. The attributed retrieval index contains training questions only. See [training instructions](training/README.md) for data preparation and training.

From the repository root:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.venv\Scripts\python.exe -m training.build_qa_index
.venv\Scripts\python.exe -m training.train_spans
.venv\Scripts\python.exe -m training.promote_spans
```

Download the official SQuAD files as described in the training instructions first. The trainer records validation loss, span exact match and token F1, parameter counts, and checkpoint digests. Training attribution is described in `models/ATTRIBUTION.md`.

The production model API serves the checkpoint files from `models/`. The `models/` folder is intentionally part of the deployment so model discovery reports only weights that are actually available. The raw corpus and run logs remain in ignored `training/artifacts/`.

## Environment and operations

Required Vercel production variables:

- `TURSO_DATABASE_URL`
- `TURSO_AUTH_TOKEN`
- `CRON_SECRET`

The health endpoint should report durable Turso storage and a connected database. Preserve existing database contents and secret values when updating the deployment.

## Local development and verification

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m compileall -q api training tests
```

The separate `training/model.py` 10M architecture is a legacy, untrained experiment. It is not listed or served by the DATARA production API.

The current larger code model is a separate trained architecture, documented in [training/CODER_10M.md](training/CODER_10M.md). The legacy `training/model.py` experiment remains unrelated and untrained.
