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
2. **Prediction** - `GNN/predict_fused.py` (or `GNN/predict_ahstgnn.py`, see
   [Other datasets and models](#other-datasets-and-models)) forecasts the next
   horizon for every node active in the newest window.
3. **Slice recommendation** - the RAG chain, run exactly as the RAG container
   runs it: `slice_classifier.py` labels each node URLLC/eMBB/Other,
   `slicefilter.py` drops "Other" and zero-valued ones, `functions/skill.py`
   aggregates per slice, retrieves knowledge, asks the LLM for the data rates
   and sends one attach request per slice to the slice API.
4. **Record** - a summary of the cycle at `GET /history` and in
   `orchestrator/runs/history.jsonl`.

A failing stage is recorded and the loop carries on; the next cycle tries again.

The data system the project will eventually read from isn't set up yet, so by
default the VAE generator (`Engine/flow_generator.py`) stands in for it - or,
for a model trained on a 5G dataset, a replay of that dataset's real flows
(see [Where the flows come from](#where-the-flows-come-from)) - and a
local stand-in records slice requests instead of sending them
(`ORCH_SLICE_API=mock`). To send them to the slice manager, see
[Connecting the slice manager](#connecting-the-slice-manager).

## Running it on the VM with Docker

### On a fresh Ubuntu VM

Install Docker Engine with the Compose plugin. Docker's install script also
makes Docker start on every boot:

```bash
curl -fsSL https://get.docker.com -o get-docker.sh
```

```bash
sudo sh get-docker.sh
```

Let your user run `docker` without `sudo` (log out and back in afterwards):

```bash
sudo usermod -aG docker $USER
```

Get the code. The repository is private, so git asks for your GitHub user name
and a personal access token (GitHub > Settings > Developer settings) as the
password:

```bash
git clone -b GNN https://github.com/hsnlab/Agentic-RAG-Orchestrated-Network-Slice-Management.git
```

```bash
cd Agentic-RAG-Orchestrated-Network-Slice-Management
```

No `.env` is needed - every setting has a default (see Configuration below).
Sending the attach requests to the slice manager takes two lines in it - see
[Connecting the slice manager](#connecting-the-slice-manager).

### Starting it

From the project root (the `GNN` branch):

```bash
docker compose -f Docker/orchestrator.compose.yml up -d --build
```

That starts two containers - the orchestrator and its LLM (the team's ollama
image with mistral) - which restart on their own, also after a VM reboot as long
as Docker starts on boot. The first build downloads the Python packages, the
embedding model and mistral (several GB together); the knowledge base is built
into the image, so after that nothing needs the internet.

What it needs: about 30 GB of disk for Docker (the images 21 GB - ollama with
mistral 17 GB, the orchestrator 3.3 GB - mistral's copy in the model volume
4.4 GB, plus the build cache) and about 6 GB of RAM (ollama 5.4 GB with mistral
loaded, the orchestrator 0.4 GB). A VM with 4 vCPUs, 16 GB of RAM and a 60 GB
disk is enough; container logs are capped, and the run history grows by under
1 GB a year.

The LLM runs on the CPU by default. In a test with both containers limited to
4 vCPUs of an i5-12400F, a typical LLM call took about 30 s and a cycle 1-3
minutes. Two things run past `functions/llm_test.py`'s 120 s timeout there: the
first call after ollama starts, which reads the whole prompt cold, and the odd
answer where mistral writes a long explanation. Both retries then finish from
ollama's cache, though the first cycle after a start may fail. Slower vCPUs
take longer; if the log shows `Read timed out` on most attempts, the VM needs
more vCPUs or a GPU.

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

Cycle history, the log and recorded slice requests are written to
`orchestrator/runs/` on the host.

### Launching with different settings

The container reads its settings from the repository's `.env` (the `ORCH_*`
lines and the others in [Configuration](#configuration)). An empty or missing
`.env` gives the defaults: the fused model, VARIoT, generated flows, slice
requests recorded locally.

To change them:

1. Edit `.env` on the VM (create it if there is none).
2. Recreate the container. `up -d` notices the changed `.env` and restarts only
   the orchestrator; ollama keeps running:

   ```bash
   docker compose -f Docker/orchestrator.compose.yml up -d
   ```

3. Check what it runs with. The first log lines name the predictor, dataset and
   flow source (`Predictor ... trained on ...`, and `Replaying ...` for a
   replay); `GET /status` shows them under `model` and `source`:

   ```bash
   docker compose -f Docker/orchestrator.compose.yml logs --tail 20 orchestrator
   ```

Settings alone never need a rebuild. Code and model files are copied into the
image, so they do:

| What changed | Command |
|---|---|
| `.env` | `up -d` |
| A newly trained or retrained model in `GNN/outputs/`, or any code | `up -d --build` |
| Nothing, just restart | `restart orchestrator` |

Add `-f Docker/orchestrator.gpu.yml` after the first `-f` to every one of
these if the LLM runs on the GPU.

**Ready-made `.env` settings.** Put the lines in `.env`, then `up -d`. Each
recipe replaces the previous one; lines from another recipe stay in force until
you remove them.

The fused model on VARIoT with generated flows is the default, so there's
nothing to set.

AHSTGNN on VARIoT (generated flows):

```
ORCH_PREDICTOR=ahstgnn
```

A model trained on a 5G dataset, on that dataset's real flows. `replay` is
automatic for a 5G dataset; `ORCH_PREDICTOR` is `fused`, `ahstgnn` or `mgae`,
`ORCH_DATASET` is `5g-nidd` or `5g-cgad`:

```
ORCH_PREDICTOR=mgae
ORCH_DATASET=5g-cgad
```

The same, starting the replay later in the test period (`0.9` by default):

```
ORCH_PREDICTOR=fused
ORCH_DATASET=5g-nidd
ORCH_REPLAY_START=0.95
```

Faster cycles for a demo (every 10 s, 100 new flows each):

```
ORCH_INTERVAL_SECONDS=10
ORCH_FLOWS_PER_CYCLE=100
```

Predictions only, without the LLM (nothing reaches the slice manager):

```
ORCH_RAG_ENABLED=0
```

Flows pushed by the real data system to `POST /flows` instead of generated
ones (see [Connecting the real data system later](#connecting-the-real-data-system-later)):

```
ORCH_SOURCE=push
```

Attach requests sent to the slice manager (see
[Connecting the slice manager](#connecting-the-slice-manager)):

```
ORCH_SLICE_API=live
BASE_URL=http://10.10.10.35:8080
```

The model must exist for the chosen pair. The container refuses to start
otherwise, and its log names the training command. Which pairs are trained is
in [Other datasets and models](#other-datasets-and-models).

**Trying settings without editing `.env`.** `run` starts a separate, one-off
container, and `-e` overrides any setting for it alone. To check another pair
with the smoke test, which exits when done and changes nothing in the running
service:

```bash
docker compose -f Docker/orchestrator.compose.yml run --rm -e ORCH_PREDICTOR=ahstgnn -e ORCH_DATASET=5g-nidd orchestrator -m orchestrator.smoke_test
```

To run the service itself with other settings for a while, stop the regular
one first (both use port 8000):

```bash
docker compose -f Docker/orchestrator.compose.yml stop orchestrator
```

Then start a one-off service on port 8000, with as many `-e` as needed; Ctrl+C
stops it:

```bash
docker compose -f Docker/orchestrator.compose.yml run --rm --service-ports -e ORCH_PREDICTOR=mgae -e ORCH_DATASET=5g-nidd orchestrator
```

Afterwards, bring the regular service back with its `.env` settings:

```bash
docker compose -f Docker/orchestrator.compose.yml up -d
```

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

Python 3.11, the repository checked out on the `GNN` branch, from the project root:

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
RAG chain through to a slice request, the slice manager's port with
`ORCH_SLICE_API=live`, and the REST API), each reported PASS / WARN / FAIL /
SKIP with what to fix. It sends nothing to the slice manager, and exits
non-zero if anything failed:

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
| `ORCH_SOURCE` | `generator` with `ORCH_DATASET=variot`, `replay` otherwise | `generator` (synthetic VARIoT flows), `replay` (the dataset's real flows, streamed in time order), `push` (only `POST /flows`), `pull` (poll `ORCH_PULL_URL`) |
| `ORCH_REPLAY_CSV` | - | A CICFlowMeter CSV to replay instead of the dataset's own flows |
| `ORCH_REPLAY_START` | `0.9` | Where in the flows the replay starts and wraps back to, as a fraction; `0.9` is the test period the models didn't train on |
| `ORCH_PULL_URL` | - | Endpoint polled each cycle when `ORCH_SOURCE=pull` |
| `ORCH_INTERVAL_SECONDS` | `60` | Time between cycles |
| `ORCH_FLOWS_PER_CYCLE` | `300` | Flows the generator adds per cycle |
| `ORCH_WARMUP_FLOWS` | `0` | Flows generated before the first cycle; `0` = one prediction window |
| `ORCH_BUFFER_MAX_FLOWS` | `20000` | Newest flows kept in memory |
| `ORCH_PREDICTOR` | `fused` | The model: `fused` (GNN+LSTM), `ahstgnn` (adapted AHSTGNN) or `mgae` (NetFlow masked graph autoencoder). All write the same prediction files for the RAG - see [Other datasets and models](#other-datasets-and-models) |
| `ORCH_DATASET` | `variot` | The dataset the model was trained on: picks the model folder, `GNN/outputs/` for `variot`, `GNN/outputs/<name>/` for the others |
| `ORCH_MODEL_PATH` | `<folder>/trained_fused_model.pt`, `ahstgnn_model.pt` or `mgae_model.pt` | Trained model; set it only to override the folder's file |
| `ORCH_LSTM_CHECKPOINT` | `<folder>/lstm_weights.pt` | LSTM weights the fused model uses (ignored by the others) |
| `ORCH_VAE_CHECKPOINT` | `Engine/vae_artifacts/vae_checkpoint.pt` | Generator model |
| `ORCH_RAG_ENABLED` | `1` | `0` stops after prediction |
| `ORCH_SLICE_API` | `mock` | `mock` records requests locally; `live` sends them to the slice manager at `BASE_URL`; `passthrough` uses `functions/slice_api.SliceAPI`, which posts to a public echo service |
| `BASE_URL` | - | The slice manager's address; required with `ORCH_SLICE_API=live` (see [Connecting the slice manager](#connecting-the-slice-manager)) |
| `ORCH_USER_QUERY` | functions/main.py's query | What the RAG is asked for each slice |
| `ORCH_STATE_DIR` | `orchestrator/runs` | History, log, recorded slice requests |
| `ORCH_HOST` / `ORCH_PORT` | `0.0.0.0` / `8000` | Where the API listens |
| `OLLAMA_URL` / `OLLAMA_MODEL` | see `functions/config.py` | LLM server and model (with Docker, `OLLAMA_URL` is set to the ollama container) |

## Other datasets and models

By default the orchestrator runs the fused GNN+LSTM trained on VARIoT
(`Engine/iot_flows.csv`). Two `.env` lines pick another model and dataset:

```
ORCH_PREDICTOR=mgae
ORCH_DATASET=5g-nidd
```

| `ORCH_PREDICTOR` | Model | Trained with | Model file |
|---|---|---|---|
| `fused` | GNN+LSTM (ours) | `GNN/train_fused.py` | `trained_fused_model.pt` + `lstm_weights.pt` |
| `ahstgnn` | AHSTGNN (Wang et al. 2023), adapted as in `GNN/benchmark_models.py` | `GNN/train_ahstgnn.py` | `ahstgnn_model.pt` |
| `mgae` | NetFlow masked graph autoencoder (2026), re-implemented in `GNN/benchmark_models.py` | `GNN/train_mgae.py` | `mgae_model.pt` |

The model file is looked up in the dataset's folder: `GNN/outputs/` for
`variot`, `GNN/outputs/<dataset>/` for the others (`ORCH_MODEL_PATH` overrides
it). All three return the same prediction, so the RAG chain needs no change: it
reads the same per-IP files, with the same 7 fields and units.

Trained so far: VARIoT - fused (with its LSTM) and AHSTGNN; 5G-NIDD - fused,
AHSTGNN and MGAE; 5G-CGAD - only the LSTM. Any other pair has to be trained first
(below); the orchestrator refuses to start without its model file and says
which script makes it.

### The datasets

| Name | CSV (repository root unless noted) | Window / horizon / stride |
|---|---|---|
| `variot` | `Engine/iot_flows.csv` | 1500 flows / 600 s / 250 |
| `5g-cgad` | `benign_labeled.csv` | 60 flows / 20 s / 5 |
| `5g-nidd` | `5g_nidd_benign.csv` (made by `GNN/prepare_5g_nidd.py` from the 5G-NIDD captures) | 60 flows / 20 s / 5 |

`python datasets.py` (in `GNN/`) lists them with their LSTM commands. The two
5G CSVs are in git; VARIoT's (135 MB) is over GitHub's file limit, so each
machine that trains on it needs its own copy. Each entry also has a
`keep_ratio`: the share of raw flows preprocessing keeps (5G-CGAD repeats many
flows and keeps about half). The orchestrator reads window / keep_ratio raw
flows so a full window survives. To add a dataset,
add an entry to `DATASETS` in `GNN/datasets.py`. It must be a CICFlowMeter
export, in either column-naming scheme.

### Training for a dataset

Run these from `GNN/`, on the machine with the CSVs (training is not done on
the VM). The examples use `5g-nidd`; for `5g-cgad` swap the name. Each command
saves into the folder `ORCH_DATASET` looks in.

**Fused GNN+LSTM.** First export the dataset's flows after its filters (left-out
captures, NAT duplicates):

```bash
python datasets.py export 5g-nidd outputs/5g-nidd/flows.csv
```

Train the LSTM on them:

```bash
python network_traffic_model.py --data outputs/5g-nidd/flows.csv --save-path outputs/5g-nidd/lstm_weights.pt
```

Then train the fused model, with the dataset's window settings from the table
above (`train_fused.py` defaults to VARIoT's):

```bash
python train_fused.py --data-path outputs/5g-nidd/flows.csv --lstm-checkpoint outputs/5g-nidd/lstm_weights.pt --window-size 60 --horizon-seconds 20 --stride 5 --save-path outputs/5g-nidd/trained_fused_model.pt
```

**AHSTGNN** and **NetFlow MGAE.** One command each. `--dataset` applies the
dataset's filters and window settings, and saves to its folder
(`outputs/5g-nidd/ahstgnn_model.pt`, `outputs/5g-nidd/mgae_model.pt`):

```bash
python train_ahstgnn.py --dataset 5g-nidd
```

```bash
python train_mgae.py --dataset 5g-nidd
```

Both print the test MAE. Without `--dataset` they train on VARIoT
(`gnn_config`'s CSV) and save to `outputs/`.

### Starting it with a model and dataset

In the repository's `.env`, then restart:

```
ORCH_PREDICTOR=ahstgnn
ORCH_DATASET=5g-nidd
```

- **With Docker**: `up -d` after editing `.env`, or `up -d --build` after
  training a new model, since the model files are copied into the image. See
  [Launching with different settings](#launching-with-different-settings) for
  more recipes and for trying a pair without touching `.env`.
- **Without Docker**, restart `python -m orchestrator`.

The smoke test's `settings` line shows the pair, and `model files` checks that
the checkpoint exists and matches `ORCH_PREDICTOR`. `GET /status` shows them
under `model`.

### Where the flows come from

The model has to see flows from the network it was trained on. `ORCH_DATASET`
takes care of it: the default source follows the dataset.

- **VARIoT: `generator`.** The VAE (`Engine/train_vae.py`) is trained on
  `Engine/iot_flows.csv` and generates those IoT devices' traffic and IPs.
- **5G-CGAD and 5G-NIDD: `replay`.** The orchestrator streams the dataset's own
  flows (`GNN/datasets.py`, after its filters), `ORCH_FLOWS_PER_CYCLE` per
  cycle, in time order:
  - It starts at `ORCH_REPLAY_START` (default 90% in, the test period the
    models never trained on) and wraps back there at the end.
  - Timestamps keep their real spacing, shifted to the present, so the buffer
    reads like a live capture.
  - The two 5G CSVs are in git and in the Docker image. `ORCH_REPLAY_CSV`
    replays another CICFlowMeter CSV instead.
- **The real system: `push` or `pull`** (see
  [Connecting the real data system later](#connecting-the-real-data-system-later)).

Forcing `ORCH_SOURCE=generator` with a 5G dataset works, but the smoke test
warns and the log says so at startup: a 5G model then predicts on IoT traffic,
and AHSTGNN predicts nothing, because none of the generated IPs are ones it
was trained on.

In a short 5G window the slice classifier often labels every node "Other", so
that cycle sends no slice request. The smoke test reports this as a WARN, not
a FAIL. A later start (`ORCH_REPLAY_START=0.95`) or the next cycles show the
whole chain.

### Differences between the models

- **AHSTGNN only predicts for the IPs it was trained on.** It learns one
  embedding per node. Flows to or from other IPs are dropped before the
  prediction, and `GET /predictions/latest` reports how many IPs that was
  (`unknown_ips`). The fused model and the MGAE take any IPs.
- **The MGAE's connection features include one column per protocol** seen in
  training. A window without one of them gets zeros there;
  `GET /predictions/latest` lists those (`missing_feature_columns`).
- **AHSTGNN reads more flows per prediction.** The first cycle waits until the
  buffer holds that many (`GET /status`, `buffer.needed_for_prediction`). Keep
  `ORCH_BUFFER_MAX_FLOWS` above it: it is 6,700 with VARIoT, well under the
  default 20,000.
- **No model's slice label reaches the RAG.** `GNN/slice_classifier.py`
  labels every prediction file, whichever model wrote it.
- **Accuracy:** see the benchmark (`GNN/outputs/benchmark/comparison.md`). The
  MGAE is the least accurate of the three on every dataset.

## API

| Endpoint | What it does |
|---|---|
| `GET /status` | Loop state, buffer, model, LLM reachability, last cycle |
| `GET /predictions/latest` | Newest GNN prediction (same JSON as `predict_fused.py`) |
| `GET /recommendations/latest` | Newest slice recommendations: aggregated prediction, LLM data rates, slice API answer |
| `GET /history?limit=20` | Recent cycle summaries |
| `GET /slice-requests` | Attach requests: recorded by the stand-in, or with `live` sent to the slice manager, with its status code and answer |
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

## Connecting the slice manager

By default nothing reaches the slice manager: the stand-in only records the
attach requests. To send them, put these two lines in the repository's `.env`
on the VM (create the file if there is none):

```
ORCH_SLICE_API=live
BASE_URL=http://10.10.10.35:8080
```

`10.10.10.35` is the slice manager's address OTE gave the team: the testbed's
local Slice Plugin, which serves `/sliceUE/attach` according to the VITAL-5G
multi-site slice inventory's API description. The addresses listed there,
`172.28.18.101` (DEV) and `172.28.18.69` (PROD), belong to the Slice
Inventory, not to the plugin. `functions/config.py` falls back to the DEV one,
so `live` refuses to start without `BASE_URL`.

Run the `up -d` command again, so the orchestrator container picks them up:

```bash
docker compose -f Docker/orchestrator.compose.yml up -d
```

Each cycle then sends `POST <BASE_URL>/sliceUE/attach` once per slice the RAG
recommends, with the JSON body `knowledge/api/endpoint.json` describes: `imsi`,
`sliceId`, and `usedDataRateUL` / `usedDataRateDL` in Mbps. The slice manager
answers `200` when the UE is attached and `501` when not. The IMSI and slice
ID are fixed in `functions/skill.py`, and have to exist on the slice manager's
side: URLLC is `slice1` with IMSI `202031001004123`, eMBB is `slice2` with
`202031001004122`. Every cycle sends them again, with that cycle's data rates.

- `GET /status` shows under `rag.slice_manager` whether the slice manager's port
  takes a connection from inside the container. Nothing is sent for this check.
- The smoke test's `slice manager` line checks the same.
- `GET /slice-requests` lists each request with the slice manager's status code
  and answer. A refused or failed request ends that cycle's `rag` stage with
  the error, and the next cycle tries again.

`ORCH_SLICE_API=passthrough` doesn't reach the slice manager:
`functions/slice_api.SliceAPI` ignores `BASE_URL` and posts to
`https://postman-echo.com/post`, a public echo service. So does the RAG team's
own stack (`Docker/stack.compose.yml`).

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
- **`ConnectionError` or `HTTPError` for `/sliceUE/attach`** (with
  `ORCH_SLICE_API=live`) - the slice manager didn't take the request;
  `GET /slice-requests` has its answer, if there was one. `HTTPError: 501`
  means it was reached but didn't attach the UE: check that it knows the slice
  ID and IMSI from `functions/skill.py`. To see whether the VM reaches it at
  all, run this on the VM:

  ```bash
  curl -sS --connect-timeout 5 -o /dev/null -w '%{http_code}\n' http://10.10.10.35:8080/
  ```

  A status code such as `200` or `404` means it does. `000` with `Failed to
  connect` or `timed out` means a wrong address, or no route from the VM. If
  the VM reaches it but the container
  doesn't, a Docker network may be using the same addresses: Docker takes its
  own from 172.17.x.x to 172.31.x.x. This lists them:

  ```bash
  docker network inspect $(docker network ls -q) --format '{{.Name}} {{range .IPAM.Config}}{{.Subnet}} {{end}}'
  ```

## Good to know

- The API has no authentication - keep the port reachable only through the VPN.
  Docker opens published ports past `ufw`, so a `ufw` rule on the VM doesn't
  close it.
- The RAG chain consumes `GNN/outputs/jsonpredictions/*.json` every cycle, as it
  does in the Docker stack, so git shows changes in that folder while it runs.
- The pipeline modules print to stdout; the orchestrator's own log is
  `orchestrator/runs/orchestrator.log`.
