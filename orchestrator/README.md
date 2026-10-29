# Orchestrator

One long-running service that drives the whole pipeline by itself, plus a REST
API to watch and feed it. Start it once and it keeps cycling:

```
data source  ->  flow buffer  ->  GNN prediction  ->  RAG  ->  slice request
(generator,      (in memory,      (GNN/predict_       (slice_classifier,
 POST /flows,     newest N)        fused.py)           slicefilter, skill:
 or a puller)                                          retrieval + LLM)
```

Every `ORCH_INTERVAL_SECONDS` one cycle:

1. **Intake** - new flows from the configured source go into an in-memory buffer
   (no database to set up).
2. **Prediction** - `GNN/predict_fused.py` forecasts the next horizon for every
   node active in the newest window.
3. **Slice recommendation** - the RAG chain, run exactly as the RAG container
   runs it: `slice_classifier.py` labels each node URLLC/eMBB/Other,
   `slicefilter.py` drops "Other" and zero-valued ones, `functions/skill.py`
   aggregates per slice, retrieves knowledge, asks the LLM for the data rates
   and sends one attach request per slice to the slice API.
4. **Record** - a summary of the cycle at `GET /history` and in
   `orchestrator/runs/history.jsonl`.

A failing stage is recorded and the loop carries on; the next cycle tries again.

The data system the project will eventually read from isn't set up yet, so by
default the VAE generator (`Engine/flow_generator.py`) stands in for it, and a
local stand-in records slice requests instead of sending them
(`ORCH_SLICE_API=mock`).

## Running it on the VM with Docker

The VM needs Docker Engine with Compose v2, and the repository checked out on
the `gnn` branch. From the project root:

```bash
docker compose -f Docker/orchestrator.compose.yml up -d --build
```

That starts two containers - the orchestrator and its LLM (the team's ollama
image with mistral) - which restart on their own, also after a VM reboot as long
as Docker starts on boot. The first build downloads the Python packages, the
embedding model and mistral (several GB together); the knowledge base is built
into the image, so after that nothing needs the internet. The two images take
about 21 GB of disk (ollama with mistral 17 GB, the orchestrator 3.3 GB), so
leave roughly 25 GB free.

The LLM runs on the CPU by default. On a 6-core desktop CPU (i5-12400F) one
LLM call takes about 30 s and a cycle about a minute. Only the first call after
ollama starts runs past `functions/llm_test.py`'s 120 s timeout - it reads the
whole prompt cold - and its retry finishes from ollama's cache. A VM with fewer
or slower cores takes longer; if its log shows `Read timed out` on every
attempt, it needs more cores or a GPU.

If the machine has an NVIDIA GPU, run the LLM on it - a cycle then takes a few
seconds. Add the GPU file to this and every later `up` or `run` command
(leaving it out of an `up` moves the LLM back to the CPU):

```bash
docker compose -f Docker/orchestrator.compose.yml -f Docker/orchestrator.gpu.yml up -d --build
```

Check every stage once, inside the image:

```bash
docker compose -f Docker/orchestrator.compose.yml run --rm orchestrator -m orchestrator.smoke_test
```

Over the VPN, open `http://<vm-address>:8000/docs`. To follow the log:

```bash
docker compose -f Docker/orchestrator.compose.yml logs -f orchestrator
```

To stop both containers:

```bash
docker compose -f Docker/orchestrator.compose.yml down
```

Settings are `ORCH_*` lines in the repository's `.env` (see Configuration below);
run the `up -d` command again after changing them. Cycle history, the log and
recorded slice requests are written to `orchestrator/runs/` on the host.

### If the VM has no internet

Build on a machine that has it, then save both images into one file and copy it
over (e.g. with `scp` through the VPN):

```bash
docker save orchestrator:latest ollama-mistral:latest -o orchestrator-images.tar
```

On the VM, load the images:

```bash
docker load -i orchestrator-images.tar
```

Then start without building:

```bash
docker compose -f Docker/orchestrator.compose.yml up -d
```

## Running it without Docker

Python 3.11, the repository checked out on the `gnn` branch, from the project root:

```bash
pip install -r orchestrator/requirements.txt
```

The RAG side needs two things the GNN doesn't:

- **An LLM server.** ollama with the model in `OLLAMA_MODEL` (default `mistral`),
  reachable at `OLLAMA_URL` (default `http://localhost:11434/api/generate`):

  ```bash
  ollama pull mistral
  ```

- **The knowledge base.** Build it once on the VM; the first run downloads the
  embedding model (`BAAI/bge-base-en-v1.5`, about 440 MB):

  ```bash
  python functions/build_kb.py
  ```

Before leaving it running, run the smoke test - one pass through every stage
(model files, flow generation, GNN prediction, LLM server, knowledge base, the
RAG chain through to a slice request, and the REST API), each reported PASS /
WARN / FAIL / SKIP with what to fix. It exits non-zero if anything failed:

```bash
python -m orchestrator.smoke_test
```

On a machine without ollama, `--stub-llm` replaces only the LLM's answer so
the rest of the RAG chain still runs; the output then says the real LLM call
was not tested:

```bash
python -m orchestrator.smoke_test --stub-llm
```

Then start the service:

```bash
python -m orchestrator
```

To keep it running after you log out of the VM, create the output folder once,
then start it in the background:

```bash
mkdir -p orchestrator/runs
```

```bash
nohup python -m orchestrator > orchestrator/runs/stdout.log 2>&1 &
```

Over the VPN, open `http://<vm-address>:8000/docs` for the interactive API.
Without ollama the loop still runs and predicts; the RAG stage then reports
"LLM server not reachable" in `/status` and `/history`.

## Configuration

Environment variables, or lines in the project's `.env`:

| Variable | Default | Meaning |
|---|---|---|
| `ORCH_SOURCE` | `generator` | `generator` (synthetic flows), `push` (only `POST /flows`), `pull` (poll `ORCH_PULL_URL`) |
| `ORCH_PULL_URL` | - | Endpoint polled each cycle when `ORCH_SOURCE=pull` |
| `ORCH_INTERVAL_SECONDS` | `60` | Time between cycles |
| `ORCH_FLOWS_PER_CYCLE` | `300` | Flows the generator adds per cycle |
| `ORCH_WARMUP_FLOWS` | `0` | Flows generated before the first cycle; `0` = one prediction window |
| `ORCH_BUFFER_MAX_FLOWS` | `20000` | Newest flows kept in memory |
| `ORCH_MODEL_PATH` | `GNN/outputs/trained_fused_model.pt` | Trained GNN |
| `ORCH_LSTM_CHECKPOINT` | `GNN/outputs/lstm_weights.pt` | LSTM weights the GNN uses |
| `ORCH_VAE_CHECKPOINT` | `Engine/vae_artifacts/vae_checkpoint.pt` | Generator model |
| `ORCH_RAG_ENABLED` | `1` | `0` stops after prediction |
| `ORCH_SLICE_API` | `mock` | `mock` records requests locally; `passthrough` uses `functions/slice_api.SliceAPI` |
| `ORCH_USER_QUERY` | functions/main.py's query | What the RAG is asked for each slice |
| `ORCH_STATE_DIR` | `orchestrator/runs` | History, log, recorded slice requests |
| `ORCH_HOST` / `ORCH_PORT` | `0.0.0.0` / `8000` | Where the API listens |
| `OLLAMA_URL` / `OLLAMA_MODEL` | see `functions/config.py` | LLM server and model (with Docker, `OLLAMA_URL` is set to the ollama container) |

## API

| Endpoint | What it does |
|---|---|
| `GET /status` | Loop state, buffer, model, LLM reachability, last cycle |
| `GET /predictions/latest` | Newest GNN prediction (same JSON as `predict_fused.py`) |
| `GET /recommendations/latest` | Newest slice recommendations: aggregated prediction, LLM data rates, slice API answer |
| `GET /history?limit=20` | Recent cycle summaries |
| `GET /slice-requests` | Attach requests received by the slice API stand-in |
| `POST /flows` | Push flow records into the buffer |
| `POST /control/run-now` | Start the next cycle immediately |
| `POST /control/pause`, `/control/resume` | Stop / restart starting new cycles |
| `GET /health` | Liveness check |

## Connecting the real data system later

It's not known yet whether that system will push its data or serve it:

- **It pushes:** set `ORCH_SOURCE=push` and have it `POST` JSON lists of flow
  records to `/flows`, with the columns of a CICFlowMeter CSV export
  (`Timestamp` optional). A batch missing columns is rejected with a 422 that
  lists them.
- **It serves:** set `ORCH_SOURCE=pull` and `ORCH_PULL_URL` to an endpoint
  returning a JSON list of records (or `{"flows": [...]}`); adapt
  `orchestrator/sources.py`'s `PullSource` if its format differs.

Once the real slice-management API exists, `ORCH_SLICE_API=passthrough` hands the
requests to `functions/slice_api.SliceAPI` instead of the stand-in.

## If the RAG stage fails

`GET /status` shows the last cycle's error. The LLM's answers are in the
orchestrator log (`LLM response:` and `Invalid LLM response:` lines):

```bash
docker compose -f Docker/orchestrator.compose.yml logs orchestrator
```

- **"Could not generate valid JSON after 5 attempts."** The LLM answered five
  times without usable data rates, or timed out (`LLM request failed: ... Read
  timed out`, after 120 s). Two causes seen so far:
  - The prompt didn't fit: the ollama log (`logs ollama`) shows `truncating
    input prompt`. The RAG prompt is about 5,100 tokens; ollama cuts a prompt
    longer than the `num_ctx` that `functions/llm_test.py` asks for to its last
    `num_ctx/2` tokens, which drops the rules at its start.
  - One answer had decimals or zeros (`functions/models.py` wants whole numbers
    from 1). llm_test.py's retry message repeats the output template with `0`s,
    and the LLM then answered `0` on almost every retry. 3 of 17 test cycles
    ended this way; the next cycle tries again.

  `skill.py` stops at the first slice that fails; requests it had already sent
  for the slices before it are listed under `sent_before_error` in that cycle's
  `rag` stage.
- **"LLM server not reachable"** - the ollama container is starting or stopped
  (`docker compose -f Docker/orchestrator.compose.yml ps`).

## Good to know

- The API has no authentication - keep the port reachable only through the VPN.
- The RAG chain consumes `GNN/outputs/jsonpredictions/*.json` every cycle, as it
  does in the Docker stack, so git shows changes in that folder while it runs.
- The pipeline modules print to stdout; the orchestrator's own log is
  `orchestrator/runs/orchestrator.log`.
