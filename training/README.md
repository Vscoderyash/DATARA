# DATARA compact model training

## Low-memory expert storage prototype

The experimental [paged expert storage design](PAGED_EXPERTS.md) stores weights
as blockwise Q4 shards and caps the decoded expert cache. Its storage and LRU
behavior are covered by `tests/test_paged_experts.py`. It explains how a future
sparse model could keep a 1T-parameter archive on persistent storage while
loading a much smaller active set into memory. It is not a trained model or an
API backend yet.

## Phase 2: English Wikipedia

The website's **Input** tab queues an authenticated job for a worker you run on
your own machine. Enter a DATARA key in the tab and select **Check job status**
to connect the browser for eight hours. The server stores a hash of a session
token; the browser receives an HttpOnly cookie. Select **Extract all & train**,
then run the displayed commands from the repository. The worker asks for the
same key. It sends job progress to DATARA; the key is not saved by the worker
or the page. Set `DATARA_API_KEY` in the local environment if needed.

To begin without a key, use `python -m training.wiki_worker --standalone`.
The run writes its status to `training/artifacts/phase2/<run-id>/status.json`.
Stop it with Ctrl+C, queue a job in Input, and run the normal worker with
`--resume-from <run-id>` to report its progress to the website. Standalone
status is local until the run is linked to an account.

To display a standalone run without stopping it, start
`python -m training.link_run RUN_ID` in another terminal. Copy the contents
of the generated `pairing-code.txt` from the run folder into **Link local run**
in Input. Keep the link process running alongside the worker. The code grants
only access to link and report that run; keep it private.

```powershell
python -m pip install -r requirements-training.txt
python -m training.wiki_worker --base https://datara-xi.vercel.app
```

The worker streams the [official English Wikipedia article dump](https://dumps.wikimedia.org/enwiki/latest/).
The compressed dump is tens of GB, and the cleaned SQLite corpus, optimizer
checkpoints and model require additional disk space. A GPU is recommended;
one pass over the entire corpus can take a very long time. Adjust the batch size
with `--batch-size` if GPU memory is limited. Use the same batch size when
resuming. The worker uses article pages, skips redirects and very short or empty
pages, removes markup and exact normalized duplicates, and retains article
titles and source links in `articles.sqlite`. It reserves a deterministic 1%
of article IDs for validation.

The model has 12 transformer blocks of width 256 and roughly 10.6 million
parameters. The worker first trains next-token prediction on the cleaned
articles, then fine-tunes an extractive reader on the official SQuAD 1.1
training split and records validation metrics. This does not guarantee
knowledge of every article. The website also looks up English Wikipedia live
for questions without a close indexed question match; search terms are sent
to Wikipedia and results depend on its availability. The local corpus is
not uploaded to DATARA.

Artifacts are under `training/artifacts/phase2/<job-id>/`. Press Ctrl+C to
release the job, then restart the worker on the same machine to resume.
Extraction restarts the stream and skips saved articles; training resumes from
its latest checkpoint. After a failure, use **Resume failed job** in Input
after checking the worker error. If the latest dump changed, start a new job
instead. If the worker crashes, its lease expires after 30 minutes.

After completion, install the verified QA model locally:

```powershell
python -m training.promote_phase2 YOUR_JOB_ID
```

Then commit the generated `models/datara-phase2/` files and
`models/manifest.json` and deploy them to enable `datara-phase2` in
`/v1/models`. Review the recorded validation metrics before deployment.
Training does not automatically publish weights. The deployment must have
enough memory and execution time for the larger model.

## Extractive question answering checkpoints

The current QA training pipeline uses Stanford [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/), distributed under CC BY-SA 4.0. Download the official `train-v1.1.json` and `dev-v1.1.json` into `training/artifacts/squad/train.json` and `dev.json`. The scripts verify their published SHA-256 digests. The official development split is held out from training and the retrieval index.

```powershell
.venv\Scripts\python.exe -m training.build_qa_index
.venv\Scripts\python.exe -m training.train_spans
.venv\Scripts\python.exe -m training.promote_spans
```

Training uses a deterministic sample of up to 16,000 questions and 1,500 validation questions. The readers predict answer spans within supplied passages. Checkpoints are staged under ignored `training/artifacts/span_stage` before promotion. The index contains deduplicated training questions and attributed Wikipedia answer sentences; closely matching chat questions can retrieve these directly. Each model manifest records validation span metrics and its weight digest. The readers require evidence and cannot answer arbitrary questions from memory.

## Earlier Brain corpus experiment

For the separately preserved 1,000,000-parameter experiment and its limitations, see [DATARA 1M text-and-code Transformer](CODER_1M.md). The scalable trainer builds a local Python standard-library corpus, trains a BPE tokenizer and decoder model, and can train `datara-coder-5m` or `datara-coder-10m`; see [DATARA 5M text-and-code Transformer](CODER_5M.md) and [DATARA 10M text-and-code Transformer](CODER_10M.md).

DATARA trains three compact transformer readers:

| Model | Vocabulary | Width | Blocks | Heads | Context | Trainable parameters |
|---|---:|---:|---:|---:|---:|---:|
| `datara-100k` | 672 | 48 | 2 | 4 | 256 | 101,282 |
| `datara-500k` | 3,072 | 80 | 3 | 5 | 256 | 500,082 |
| `datara-1m` | 4,333 | 96 | 5 | 6 | 256 | 1,000,130 |

The actual trainable count is computed from each PyTorch model. The readers use bidirectional attention and a trained start/end span head.

## Build the corpus and train

Install the training packages and fetch a rowid-paginated, fixed snapshot of the public Brain:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-training.txt
$env:DATARA_API_KEY = "YOUR_DATARA_API_KEY"
.venv\Scripts\python.exe training/train_sizes.py --fetch
```

By default this trains all three models with 1,000, 1,400, and 1,800 gradient steps. You can select one model with `--model datara-100k`, `--model datara-500k`, or `--model datara-1m`, or set a shared step count with `--steps 100` for a short experiment. Training uses CUDA when available and CPU otherwise.

The trainer applies these gates and records the results:

- Only English Wikipedia extracts with `en.wikipedia.org` page URLs are used for gradients. These pages provide CC BY-SA source attribution. Other Brain records remain retrieval-only until their individual reuse terms are verified.
- Markup and repeated whitespace are removed; unusable, duplicate-ID, and normalized duplicate-content records are excluded.
- A deterministic 90/10 split separates training and validation records before model training.
- Each model gets its own tokenizer with the exact vocabulary size required by its architecture.
- Training loss is calculated on answer tokens. The best validation-loss checkpoint is saved.
- The trainer requires at least 20,000 training answer tokens for this initial experiment. This is an execution floor, not a data-sufficiency or quality target.
- Corpus digest, record/source/category counts, removed duplicates, excluded sources, validation metrics, exact parameter count, and checkpoint SHA-256 are written to manifests.
- `models/ATTRIBUTION.md` lists the source pages used by the run. See [Wikimedia Terms of Use](https://foundation.wikimedia.org/wiki/Terms_of_Use) and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The corpus endpoint requires a valid `DATARA_API_KEY` and enforces a shared one-page-per-second limit. The current shared Brain has substantially more feed records than Wikipedia records, but those feed records are not added to training until their terms are confirmed. A small parameter count and a falling validation loss do not establish broad language ability. These models are experimental; DATARA retrieves current source records at inference time and includes their URLs in answers.

## Files

Each completed model has a deployment folder:

- `models/<model-id>/weights.npz.part-*` — compressed float32 weights for the NumPy inference runtime, stored in small verified parts
- `models/<model-id>/tokenizer.json` — matching BPE tokenizer
- `models/<model-id>/manifest.json` — config, dataset provenance, measured metrics, and PyTorch/NumPy weight digests
- `models/manifest.json` — available model summary
- `models/ATTRIBUTION.md` — page-level source links

The PyTorch training checkpoint is a local intermediate and is ignored by Git. The raw corpus and intermediate dataset manifest are stored in ignored `training/artifacts/data/`. The compact NumPy weights and tokenizer are included in the deployment so `/v1/models` lists only models the API can actually load. Inference reassembles `weights.npz.part-*` in memory and checks its SHA-256 digest before loading.

## API inference

`api/knowledge.py` validates a DATARA key created by `POST /api/personal/register`, retrieves shared Brain records, and supplies that evidence to the selected DATARA model. Training uses PyTorch; runtime inference uses NumPy and the matching tokenizer. A repetition and evidence-overlap check replaces a weak model draft with readable source excerpts and marks the fallback in `datara.generation_fallback`. The API supports OpenAI-compatible `GET /v1/models` and `POST /v1/chat/completions`, including server-sent-event streaming. Each model's context is limited to 256 tokens and the API accepts at most 128 generated tokens; the API key is limited to one chat request per second.

The legacy `training/model.py` 10M experiment is not deployed and is not advertised as a trained DATARA model.
