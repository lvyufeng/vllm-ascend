# Mistral 5 Nano: NemoChonk (Experimental)

## 1 Introduction

Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) is a sparse Mixture-of-Experts model with multimodal capability. Its text backbone combines gated delta-product (GDP) blocks with sparse MQA and indexer attention blocks, and includes native MTP-3 speculative decoding. The text path is the validated baseline; this branch also implements the Pixtral vision tower, `patch_merge` projector, image processor wiring and an opt-in `--vision` launcher switch (CPU unit tests cover the vision path; run an end-to-end image check on your stack before relying on it). The checkpoint stores routed experts as packed MXFP4 (E2M1 values with UE8M0 block scales), attention and dense weights in BF16, and some unquantized weights such as the router in FP32.

This guide covers single-node deployment on 4 × Ascend 910C devices (A3, 8 dies total) with TP8, optional W8A8 conversion, loopback-only serving, functional verification, accuracy comparison, and performance evaluation. The text path is enabled by default; image input is enabled with the launcher's `--vision` switch. It does not cover video/audio input, prefix caching, or multi-node deployment. This is an experimental development-branch deployment: it is not part of a published vLLM Ascend release, no released image is claimed to contain it, and the configuration may change.

Validated development stack:

| Component | Validated version |
| --- | --- |
| Hardware | 4 × Ascend 910C (A3, 8 dies total), single node, TP8 |
| vLLM | commit `f990bbe30` |
| vLLM Ascend | development branch containing this guide's scripts, not a published release |
| CANN | 9.1.0 |
| PyTorch / torch_npu | 2.12 / 2.12 |
| triton-ascend | 3.6.0.post3 |
| FLA NPU | 26.11 |

!!! note
    These are the tested build pins, not the default dependencies on main. Do not assume that a `{{ vllm_version }}` or `{{ vllm_ascend_version }}` release image includes this support.

## 2 Supported Features

The following features are the ones exercised by the commands in this guide. Other features are not validated for this experimental path.

| Feature | Status | Configuration |
| --- | --- | --- |
| Text-only generation | Validated | `--language-model-only` |
| Tensor parallelism 8 | Validated | `--tensor-parallel-size 8` |
| Native packed MXFP4 experts to BF16 | Validated baseline | original checkpoint, without `--quantization` |
| W8A8_DYNAMIC conversion | Validated for EXP and ALL | `tools/convert_mistral5_w8a8.py`, then `--quantization ascend` |
| Grouped fallback | Supported by the converter, not in the accuracy table | `--exclude-blocks` or `--exclude-regex` |
| MTP-3 speculative decoding | Validated | enabled by default in `examples/serve_mistral5.py` |
| Decode-only ACL graph | Validated | `FULL_DECODE_ONLY` |
| Context length | 131,072 tokens total per request | `--max-model-len 131072` |
| INT8 (C8) main KV cache | Experimental, default off | launcher `--kv-int8` or `--kv-cache-dtype int8`; indexer and MTP draft stay BF16 |
| Automatic prefix caching | Not used | keep `--no-enable-prefix-caching` |
| Vision image input | Implemented; CPU unit-tested, end-to-end image check pending on this stack | add `--vision` to the launcher (removes `--language-model-only`) |
| Data parallelism, pipeline parallelism, PD separation, multi-node | Not validated | use the single-node TP8 configuration |

See the [Supported Models](../../user_guide/support_matrix/supported_models.md) and the [Feature Guide](../../user_guide/feature_guide/index.md) for the wider support matrix and feature configuration.

## 3 Prerequisites

### 3.1 Model Weight

| Checkpoint | Hardware | Download |
| --- | --- | --- |
| `NemoChonk-Nano-95B-A7B-Preview` | 4 × Ascend 910C (A3, 8 dies total), TP8 | [Hugging Face](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) \| [ModelScope](https://www.modelscope.cn/models/mistralai/NemoChonk-Nano-95B-A7B-Preview) |

The original checkpoint directory must contain `params.json`, `tekken.json`, and `consolidated.safetensors.index.json`. A converted W8A8 directory contains the same files plus `quant_model_description.json`.

**Path description:** Define quoted variables for the paths recorded on your machine:

```bash
export MODEL_PATH="<YOUR_MODEL_PATH>"
export CONVERTED_MODEL_PATH="<YOUR_CONVERTED_MODEL_PATH>"
```

Replace the placeholders with absolute paths. Allow about 106 GB of additional disk space per conversion plus headroom for temporary files. The int8 checkpoint is **larger** on disk than the original packed MXFP4 checkpoint. It saves device memory relative to expanding the experts to BF16 at load time.

Read the [model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) before use. Retain the required notices. The temporary internal evaluation exception does not allow third-party access. Check the commercial license requirements, including the service and revenue conditions, before extending access or moving beyond evaluation.

### 3.2 Hardware and Software Checks

Run the following inside the environment where you will start the server:

```bash
export SOC_VERSION=910_9382
export HCCL_OP_EXPANSION_MODE=AIV
python - <<'PY'
import torch
import torch_npu
import vllm
import vllm_ascend

print("NPU device count:", torch.npu.device_count())
print("vLLM:", vllm.__version__)
print("vLLM Ascend import: OK")
PY
```

Check that eight authorized, available dies are visible to PyTorch. Inside a container, `npu-smi info` may show a subset. Confirm the allocation with the operator rather than inferring availability from a partial reading.

## 4 Installation

### 4.1 Source Code Installation

Follow [Installation](../../getting_started/installation.md) for the base environment. Use the development checkout containing this guide for the plugin and the vLLM revision in [Section 1](#1-introduction). Use the matched dependencies for this stack rather than replacing PyTorch or CANN in a working environment.

Activate the CANN 9.1.0 environment and the Python environment with torch 2.12 and torch_npu 2.12 before running any command. In the validated environment, the ATB environment script under the CANN installation was also sourced; for example:

```bash
source /usr/local/Ascend/nnal/atb/9.1.0/atb/set_env.sh
```

Adjust that path to your CANN installation. Without the ATB environment, workers may fail to load `libatb.so`. Set `SOC_VERSION=910_9382` and `HCCL_OP_EXPANSION_MODE=AIV` as shown in [Section 3.2](#32-hardware-and-software-checks).

Confirm the module paths match the intended installations:

```bash
python - <<'PY'
import vllm
import vllm_ascend

print("vLLM module:", vllm.__file__)
print("vLLM Ascend module:", vllm_ascend.__file__)
PY
```

Run the commands in this guide from the repository root so that `examples/serve_mistral5.py`, `benchmarks/benchmark_mistral5_serving.py`, `benchmarks/eval_mistral5_w8a8.py`, and `tools/convert_mistral5_w8a8.py` come from the same development branch.

### 4.2 Convert to W8A8_DYNAMIC (Optional)

The BF16 baseline loads the original checkpoint and expands its packed MXFP4 routed experts to BF16. The offline CPU converter `tools/convert_mistral5_w8a8.py` uses symmetric int8 weights with a BF16 scale per output channel by default. The MTP draft, router, GDP and indexer projections, norms, embeddings, and `lm_head` are not targeted. The runtime quantizes activations per token.

Run a dry run first, then the conversion:

```bash
python tools/convert_mistral5_w8a8.py \
  "$MODEL_PATH" "$CONVERTED_MODEL_PATH" \
  --groups experts --dry-run
python tools/convert_mistral5_w8a8.py \
  "$MODEL_PATH" "$CONVERTED_MODEL_PATH" \
  --groups experts
```

The output directory must be absent or empty, and the input and output directories must not contain each other. The converter writes `quant_model_description.json` with `model_quant_type` set to `W8A8_DYNAMIC` and a `w8a8_conversion_manifest.json` recording the selected groups, exclusions, and output statistics. The serving script selects `--quantization ascend` automatically when it finds a valid `quant_model_description.json`.

Conversion profiles:

| Profile | Command option | Weights quantized to W8A8 | Weights copied unchanged |
| --- | --- | --- | --- |
| EXP | `--groups experts` | Routed experts only | Shared experts, dense FFN, attention, router, GDP, indexer, norms, embeddings, `lm_head`, and the MTP draft |
| ALL | `--groups all` | Experts, shared experts, dense FFN, and attention | Router, GDP, indexer, norms, embeddings, `lm_head`, and the MTP draft |
| Grouped fallback | Add `--exclude-blocks` or `--exclude-regex` to either profile | Selected groups only | Excluded blocks or regex-matched groups are left unquantized as atomic units: expert `w1` and `w2` together, DSA QKV together, and attention `wo` separately |

The measured fallback keeps the two decoder blocks with the largest reconstruction error in BF16. The block numbers are not raw checkpoint sublayer indices, and the converter reports which groups each excluded block dropped. Select a new output directory:

```bash
python tools/convert_mistral5_w8a8.py \
  "$MODEL_PATH" "${CONVERTED_MODEL_PATH}-fallback" \
  --groups all --exclude-blocks 38,39
```

This profile was converted, served and measured with the configuration in [Section 5](#5-online-service-deployment). It quantized 28,764 matrices (28,672 expert, 56 shared, 4 dense and 32 attention projections), left the four dense matrices of those two blocks in BF16, passed the 17 API checks and the 130,020-token retrieval, and appears in the accuracy table in [Section 7](#7-accuracy-evaluation). Evaluate any other grouped fallback with the same procedure before relying on it.

## 5 Online Service Deployment

### 5.1 Single-Node Online Deployment

Single-node deployment runs prefill and decode on one node with TP8 across the 8 dies. The service is loopback-only and is intended for local evaluation. `examples/serve_mistral5.py` fixes `--host 127.0.0.1`, enables MTP-3, disables prefix caching, and keeps private credentials out of the command line and environment.

Activate the CANN and vLLM environment first. In a new shell, define the model paths from [Section 3.1](#31-model-weight), then prepare a node-local private state directory and temporary directory:

```bash
export STATE_DIR="<NODE_LOCAL_STATE_DIR>"
export SOC_VERSION=910_9382
export HCCL_OP_EXPANSION_MODE=AIV
umask 077
install -d -m 700 "$STATE_DIR" "$STATE_DIR/tmp"
export TMPDIR="$STATE_DIR/tmp"
```

Start the BF16 server:

```bash
python examples/serve_mistral5.py --state-dir "$STATE_DIR" \
  start "$MODEL_PATH" \
  --seqs 32 --blocks 4096 --long-prefill-tokens 2048 --prefill-interval 8
```

To serve the converted checkpoint, use `"$CONVERTED_MODEL_PATH"` instead of `"$MODEL_PATH"`. Wait for the canary check before sending traffic:

```bash
python examples/serve_mistral5.py --state-dir "$STATE_DIR" wait --timeout 1800
```

The expected startup output has the form:

```text
Started PID <pid>, not yet ready. Log: <NODE_LOCAL_STATE_DIR>/serve-<timestamp>.log
Ready: <YOUR_MODEL_PATH> at http://127.0.0.1:8000/v1, PID <pid>
```

`wait` checks process ownership, health, anonymous rejection (401), a blocked alternate route (404), authenticated model identity and context length, and a chat reply of `42`. Use `status` for an inexpensive non-generating probe and `check` for a fresh generation:

```bash
python examples/serve_mistral5.py --state-dir "$STATE_DIR" status
python examples/serve_mistral5.py --state-dir "$STATE_DIR" check
```

For a machine-readable snapshot and a drain-safe shutdown, use `metrics` and the guarded form of `stop`:

```bash
python examples/serve_mistral5.py --state-dir "$STATE_DIR" metrics
python examples/serve_mistral5.py --state-dir "$STATE_DIR" stop --expect-pid <pid> --if-idle
```

`metrics` prints one JSON object with the running, waiting and KV gauges, the per-reason finish counters, both admission-rejection counters, preemptions, prompt and generation token totals, and the MTP draft and accepted totals. It contains no prompts, outputs, paths or credentials. `--if-idle` refuses to signal while any of the three gauges is non-zero, so stop new admissions first; `--expect-pid` refuses to act if the server was replaced. Plain `stop` remains available for a deliberate immediate shutdown.

Key scheduling options:

| Option | Script default | Configuration in this guide | Description |
| --- | --- | --- | --- |
| `--seqs` | 16 | 32 | `--max-num-seqs`; also determines decode graph capture sizes. With MTP-3, the script captures up to `--seqs` × 4 tokens. |
| `--blocks` | 2048 | 4096 | `--num-gpu-blocks-override`; KV cache blocks. Increase only within available HBM. |
| `--long-prefill-tokens` | 512 | 2048 | Per-request prefill chunk cap with competing requests. `0` disables the cap. A single request still uses the whole step budget. |
| `--prefill-interval` | 1 | 8 | Admit prefills every N engine steps while other requests decode. `1` interleaves on every step, which slows concurrent long requests. |
| `--batch-tokens` | 8192 | 8192 | `--max-num-batched-tokens`. Lower it for lower per-step latency or raise it for prefill throughput, then re-measure. |
| `--mtp` / `--no-mtp` | enabled | enabled | Enables `{"method": "mtp", "num_speculative_tokens": 3}`. Use `--no-mtp` only for baseline or troubleshooting runs. |
| `--kv-int8` | off | off | Adds `--kv-cache-dtype int8` and stores the DSA main KV plane as packed int8 C8 rows. The indexer key and MTP draft cache remain BF16. See [Section 11](#11-int8-c8-kv-cache-and-1m-context-feasibility). |
| `--vision` | off | off (add it for images) | Removes `--language-model-only`, builds the Pixtral vision tower and switches the middleware to `NanoVisionRoutes` for base64 image requests. |

The script also sets `--max-model-len 131072`, `--no-enable-prefix-caching`, `--dtype bfloat16`, `--language-model-only`, `--gpu-memory-utilization 0.65`, `--override-generation-config '{"max_new_tokens":8192}'`, and `FULL_DECODE_ONLY`. With `--vision`, it omits `--language-model-only`; the rest of the command line is unchanged by default, so existing text deployments keep exactly the same argv. The context limit is the total prompt plus generated tokens. Prefix caching is deliberately disabled; do not add `--enable-prefix-caching` to this configuration.

The vision tower adds about 1.65B BF16 parameters (roughly 0.41 GB per rank at TP8) plus image activations and encoder cache. If the vision launch approaches HBM limits, lower `--blocks` (for example to 2048), keep `--batch-tokens` at 8192, or try `--no-mtp` while validating. The W8A8 converter leaves vision/projector tensors in BF16 (`FLOAT` in `quant_model_description.json`).

**Supported loopback interface.** Only `GET /health`, `GET /metrics`, `GET /v1/models`, `POST /v1/chat/completions`, and `POST /v1/completions` are allowed. POST requests must include `Content-Length`, use an uncompressed body of at most 2 MiB, send a single prompt, and use `n=1`. With `--vision`, the launcher selects `NanoVisionRoutes`, which raises the request-body limit to 64 MiB so that base64-encoded images fit; all other route and header checks are unchanged. The API key protects `/v1`, not the local probes. Use a dedicated network namespace and an authenticated TLS gateway with per-user and token limits before any shared use. Do not forward the probes to clients.

**Credentials.** Keep `api.key` and the generated `auth.yaml` private (0600 in a 0700 directory). The launcher passes `--config` to the Python frontend and removes inherited key and debugging settings. Never print credentials, commit the state directory, pass `--api-key`, or export `VLLM_API_KEY`: some worker libraries log environment values. To rotate a key, drain and stop the server, replace `api.key` with a fresh owner-only token using a secret manager, then start again to regenerate `auth.yaml`. Verify authentication before resuming traffic.

**Remote access.** The server must remain bound to `127.0.0.1`. If you need to reach it from another host, use an SSH local forward or an external authenticated gateway; do not change the bind address to `0.0.0.0`.

### 5.2 Supervised Service (Optional)

For unattended evaluation, `examples/supervise_mistral5.py` wraps the launcher with crash recovery. It reuses the same state directory, ownership checks, launch arguments, private `auth.yaml` and process stop logic. It never copies or prints the API key, and it keeps the service on `127.0.0.1`.

Start a detached supervisor with the recommended configuration:

```bash
python examples/supervise_mistral5.py --state-dir "$STATE_DIR" \
  start "$CONVERTED_MODEL_PATH" \
  --seqs 32 --blocks 4096 --long-prefill-tokens 2048 --prefill-interval 8
python examples/supervise_mistral5.py --state-dir "$STATE_DIR" status
```

Use `run` instead of `start` to keep the supervisor in the foreground (for example under a service manager). `status` reports the ownership-checked supervisor and replica PIDs; it does not read or display credentials. The supervisor writes its own `supervisor.json` and `supervisor.log` (0600) in the state directory. The log contains only lifecycle events, with credentials redacted and no prompts or generated output; it is not an access log.

After a crash, the replica restarts with exponential backoff. Defaults are a 5 s base, a 300 s ceiling, at most 5 restarts inside a 1,800 s window, and a 600 s stable-run reset. Tune them with `--backoff-base`, `--backoff-max`, `--max-restarts`, `--restart-window` and `--stable-seconds`. If the restart budget is exhausted, the supervisor exits non-zero instead of looping forever.

If the API server dies abnormally, its `VLLM::EngineCore` and `VLLM::Worker_TP*` descendants can survive and keep holding device memory. The supervisor snapshots the server's descendant PIDs and identities while it runs and persists them in `supervisor.json`. Before a restart it re-checks each snapshot entry (PID, creation time, process name and command line) and terminates only the matching processes with `SIGTERM`, then `SIGKILL` after `--orphan-timeout` seconds (default 30, bounded by `--max-descendants`, default 64). Mismatched or already-exited entries are skipped with an `orphan_skipped` event and never signalled. If any orphan survives, the supervisor logs `orphan_reap_failed` and `restart_refused`, keeps the surviving entries for a later supervisor, and exits non-zero instead of starting a replica that would compete for device memory.

Stop the supervised replica through the supervisor so it is not mistaken for a crash:

```bash
python examples/supervise_mistral5.py --state-dir "$STATE_DIR" stop --if-idle --expect-pid <server pid>
```

The supervisor drains the child through the launcher, records a deliberate stop and exits without restarting it. Sending `SIGTERM`/`SIGINT` to the supervisor, or stopping the child through the launcher's guarded `stop` (which sends `SIGTERM`), is also treated as deliberate. `SIGKILL`, a segfault or any other abnormal exit is restarted.

**Boundaries.** The supervisor does not expose the service, authenticate clients or replace the gateway. Refuse-to-start checks reject a second supervisor and any already-running owned replica; never use `pkill -f`. If the supervisor itself is killed with `SIGKILL`, its child keeps running and a new supervisor refuses to start until that replica is stopped with `examples/serve_mistral5.py ... stop --if-idle`. Do not run the launcher's `start` while a supervisor is active; use the supervisor's `stop`/`status` paths.

**Rollback.** Run `supervise_mistral5.py ... stop --if-idle`, confirm `status` reports no running supervisor or replica, then start and stop the service with `examples/serve_mistral5.py` exactly as in [Section 5.1](#51-single-node-online-deployment). `supervisor.json` and `supervisor.log` can be left in place or removed after the supervisor exits; the launcher does not depend on them.

### 5.3 Multi-Node Online Deployment

Not covered by this experimental validation. Use the single-node TP8 configuration in [Section 5.1](#51-single-node-online-deployment).

## 6 Functional Verification

For a manual check, read the key inside the client and print only the final answer:

```bash
python - <<'PY'
import os
from pathlib import Path

import requests

key = (Path(os.environ["STATE_DIR"]) / "api.key").read_text().strip()
session = requests.Session()
session.trust_env = False
session.headers["Authorization"] = f"Bearer {key}"
response = session.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    json={
        "model": "nemochonk-nano",
        "messages": [{"role": "user", "content": "请只回答一个数字：23加19等于几？"}],
        "reasoning_effort": "low",
        "include_reasoning": False,
        "temperature": 0,
        "n": 1,
        "max_tokens": 256,
    },
    timeout=180,
    allow_redirects=False,
)
response.raise_for_status()
choice = response.json()["choices"][0]
print(choice["finish_reason"], (choice["message"]["content"] or "").strip())
PY
```

Expected final line:

```text
stop 42
```

`include_reasoning: false` hides intermediate reasoning, but it still counts against the generation budget. Low reasoning effort and greedy decoding are for this regression, not a universal sampling recommendation. For the full API test, including SSE, a mock tool exchange, and structured output, run the following on an idle replica. Omit `--cancel` to skip the intentional abort and recovery check.

```bash
python benchmarks/check_mistral5_api.py --api-key-file "$STATE_DIR/api.key" --guards --cancel
```

### 6.1 Vision Input (Opt-In)

Start the server with `--vision` added to `start`:

```bash
python examples/serve_mistral5.py --state-dir "$STATE_DIR" \
  start "$MODEL_PATH" --vision \
  --seqs 32 --blocks 4096 --long-prefill-tokens 2048 --prefill-interval 8
```

`--vision` is a launcher-only switch; the server's HTTP API is still OpenAI-compatible. Send one image in a chat message as an `image_url` (a data URI is the simplest loopback form):

```python
import base64
import io
import os
from pathlib import Path

import requests
from PIL import Image

key = (Path(os.environ["STATE_DIR"]) / "api.key").read_text().strip()
image = Image.new("RGB", (224, 224), (255, 0, 0))
buffer = io.BytesIO()
image.save(buffer, format="PNG")
data_uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

session = requests.Session()
session.trust_env = False
session.headers["Authorization"] = f"Bearer {key}"
response = session.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    json={
        "model": "nemochonk-nano",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What color is this image? Reply with one word."},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        }],
        "temperature": 0,
        "max_tokens": 64,
    },
    timeout=300,
    allow_redirects=False,
)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

Image input constraints:

- Only the `image` modality is supported (`image_url` with a data URI or a URL reachable by the server). Video and audio are rejected.
- The processor resizes images up to 1540 × 1540 pixels and to multiples of 28 pixels (patch size 14 × spatial merge 2). The largest image produces a 55 × 55 = 3025-token vision grid, i.e. 3025 image embeddings and 3080 prompt tokens including row breaks/end markers. The smallest 28 × 28 image produces one embedding token. A 224 × 224 image produces 64 embeddings.
- The prompt template must be the Mistral chat template (`--tokenizer-mode mistral`, already set by the launcher) so that image placeholder tokens (`10`), break tokens (`12`) and end tokens (`13`) match `tekken.json`.
- Image tokens count toward the 131,072-token context and toward `--max-num-batched-tokens`. Vision mode also allows a 64 MiB request body for base64 payloads.
- The encoder result is cached per image hash by vLLM's multimodal processor cache; repeated requests with the same image avoid re-running the tower. Prefix caching remains disabled as for the text path.

Known limitations of the vision path:

- The vision path is experimental on this branch: the vision tower, projector, processor token layout, cache metadata and mixed text/image embedding scatter are covered by CPU unit tests, while the end-to-end image accuracy/latency check must be run on the target stack.
- Only one vision tower layout is supported: Pixtral patch 14, hidden 2048, 30 layers, 16 heads, spatial merge 2, `patch_merge` projector, `adapter_bias=false`. Other configs are rejected at startup.
- No video/audio, no prefix caching, no encoder CUDA graphs (`cudagraph_mm_encoder` remains off), and no data/pipeline/context parallelism or multi-node deployment.
- The W8A8 conversion quantizes the text backbone only; vision and projector weights remain BF16. MTP-3 with images is not validated separately; use `--no-mtp` for a vision-only baseline if needed.

## 7 Accuracy Evaluation

The repository includes `benchmarks/eval_mistral5_w8a8.py` for comparing two sequentially served checkpoints on the same inputs. It is a local comparison utility, not `lm_eval`, and the numbers below are not `lm_eval` results. It captures prompt log probabilities for a text corpus and optionally evaluates a local GSM8K test JSONL, then reports perplexity, GSM8K accuracy, top-1 agreement, and a partition KL lower bound.

Snapshots contain token IDs from which text can be recovered. Use public or approved data only, keep the snapshots private (0600), and do not attach them to issues. The regression uses the first 100 rows of the WikiText-2 raw test split, one nonempty line per document (61 documents, 5,338 scored tokens), and all 1,319 GSM8K test questions. It scores only the final numeric answer with zero-shot prompting, low reasoning effort, temperature 0 and a 1,024-token budget.

```bash
export CORPUS_PATH="<YOUR_PUBLIC_CORPUS.txt>"
export GSM8K_PATH="<YOUR_GSM8K_TEST.jsonl>"
python benchmarks/eval_mistral5_w8a8.py capture "$STATE_DIR/bf16.json" \
  --base-url http://127.0.0.1:8000 \
  --api-key-file "$STATE_DIR/api.key" \
  --text "$CORPUS_PATH" \
  --gsm8k "$GSM8K_PATH" \
  --top-k 20 --workers 12 --max-tokens 1024
```

Stop new admissions and wait for the running and waiting gauges to reach zero. Stop the BF16 server, start the converted checkpoint, wait for readiness, and capture it to a new path:

```bash
python examples/serve_mistral5.py --state-dir "$STATE_DIR" stop
python examples/serve_mistral5.py --state-dir "$STATE_DIR" \
  start "$CONVERTED_MODEL_PATH" \
  --seqs 32 --blocks 4096 --long-prefill-tokens 2048 --prefill-interval 8
python examples/serve_mistral5.py --state-dir "$STATE_DIR" wait --timeout 1800
python benchmarks/eval_mistral5_w8a8.py capture "$STATE_DIR/candidate.json" \
  --base-url http://127.0.0.1:8000 \
  --api-key-file "$STATE_DIR/api.key" \
  --text "$CORPUS_PATH" \
  --gsm8k "$GSM8K_PATH" \
  --top-k 20 --workers 12 --max-tokens 1024
```

Compare the snapshots:

```bash
python benchmarks/eval_mistral5_w8a8.py compare \
  "$STATE_DIR/bf16.json" "$STATE_DIR/candidate.json" \
  --max-ppl-increase 0.02 --max-gsm8k-drop-pp 1 --min-top1 0.90
```

The thresholds above are example regression gates, not a quality guarantee. Without the flags, `compare` only reports metrics. Use matching corpora, top-k and generation settings. If a gate fails, drain and stop the candidate, repeat Section 5 with `"$MODEL_PATH"`, verify `wait`, and investigate or rebuild with fewer quantized groups. A single TP8 replica is unavailable during a restart.

Measured results on the validated 910C TP8 stack, all captured with the configuration in [Section 5](#5-online-service-deployment):

| Checkpoint | Quantized groups | Wiki PPL | GSM8K | Top-1 agreement | Mean partition KL lower bound (nats) |
| --- | --- | --- | --- | --- | --- |
| Original weights, first capture | none (packed MXFP4 experts dequantized to BF16 in the loader) | 15.31695 | 1274/1319 | — | — |
| Original weights, re-run | none | 15.28922 | 1274/1319 | 98.07% | 0.001114 |
| W8A8 EXP | routed experts | 15.27306 | 1268/1319 | 97.88% | 0.001505 |
| W8A8 ALL | experts, shared, dense, and attention | 15.28928 | 1276/1319 | 97.15% | 0.002390 |
| Grouped fallback | ALL without decoder blocks 38 and 39 | 15.25343 | 1273/1319 | 97.53% | 0.002145 |

Top-1 agreement and KL in the last four rows are computed against the matched original-weight re-run on the same prompt token IDs. The KL value is a partition KL lower bound using shared top-k tokens plus one merged tail bin, not full-vocabulary KL; it is reported as `mean_partition_kl_lower_bound_nats` by the script.

Read the table with two limits in mind. The original weights were captured twice with the same code and data, and the two captures differ by 0.18% in perplexity and 0.0011 nats in the KL proxy, so the same-weight variation is not negligible next to the quantization gap. The GSM8K spread across the five rows, 1268 to 1276 of 1319, is inside one standard error of about 0.5 percentage points, so it does not separate the profiles; do not read a higher GSM8K score as a more accurate checkpoint. The grouped fallback shows that leaving the two worst dense blocks in BF16 lowers perplexity and raises agreement against ALL, at the cost of four matrices that are no longer quantized.

## 8 Performance Evaluation

Use `benchmarks/benchmark_mistral5_serving.py` with the API key file; it reads the key from disk and does not place it in argv or the environment. The script prints one JSON line per concurrency level and does not write prompts, generated text, token IDs, reasoning, or credentials.

```bash
python benchmarks/benchmark_mistral5_serving.py \
  --api-key-file "$STATE_DIR/api.key" \
  --workload fixed --concurrency 1 4 8 16 32 64 --rounds 6
python benchmarks/benchmark_mistral5_serving.py \
  --api-key-file "$STATE_DIR/api.key" \
  --workload chat --concurrency 4 8 16 32 --rounds 5 --max-tokens 256
python benchmarks/benchmark_mistral5_serving.py \
  --api-key-file "$STATE_DIR/api.key" \
  --workload needle --concurrency 1 --position middle
python benchmarks/benchmark_mistral5_serving.py \
  --api-key-file "$STATE_DIR/api.key" \
  --workload mixed --concurrency 8 --max-tokens 256
python benchmarks/benchmark_mistral5_serving.py \
  --api-key-file "$STATE_DIR/api.key" \
  --no-warmup --expect-rejections --concurrency 80 --max-tokens 128
```

The 13,000-repetition filler prompt has 130,020 tokens, and `--reps 13103` gives 131,050 tokens for the exact-boundary check. The needle budget is 16 tokens so a complete first-line sentence fits; a smaller budget can truncate an answer for a needle near the beginning.

`fixed` checks the initial continuation, token count and stream completion, not the entire generated text. `chat` checks short bilingual arithmetic answers. Clients are closed-loop; throughput includes queuing and excludes warmup. Time to first token (TTFT) can include reasoning, while `answer_ms` measures first visible content. TPOT is the time from first token to stream end divided by the remaining token count, not by the number of SSE events. A single event can contain multiple tokens under MTP. The `mixed` report contains a `short` summary for short requests only.

### 8.1 Measurement conditions

Every row below comes from one loopback replica started with `--seqs 32 --blocks 4096 --long-prefill-tokens 2048 --prefill-interval 8`, MTP-3 enabled and prefix caching disabled, on the validated 910C TP8 stack. They are measurements from that run, not a performance guarantee. Two caveats apply to all of them:

- **The first sweep after a cold start is not steady state.** A multi-second TTFT tail appeared at 32 clients in some first sweeps and not in others, and a hot repeat at the same concurrency stayed at or below 1.9 s. Warm the service at the concurrency you intend to admit before trusting latency.
- **Rows are single runs on a shared machine.** One die is used by another process of about 10 GiB, and the container exposes only two dies to `npu-smi`, so memory figures are samples of those two dies, not a total.

### 8.2 Short-request throughput

Output tokens per second for the `fixed` 128-token workload, six measured rounds per client:

| Profile | 1 | 4 | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- | --- | --- |
| Original weights | 116 | 301 | 581 | 937 | 1539 | 1128 |
| W8A8 EXP | 104 | 308 | 566 | 928 | 1426 | 991 |
| W8A8 ALL | 106 | 285 | 487 | 773 | 697 | 834 |

TTFT p95 in seconds for the same runs:

| Profile | 1 | 4 | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- | --- | --- |
| Original weights | 0.17 | 1.30 | 0.65 | 1.06 | 1.11 | 4.66 |
| W8A8 EXP | 0.21 | 0.88 | 1.00 | 1.14 | 1.85 | 5.12 |
| W8A8 ALL | 0.16 | 0.76 | 1.11 | 1.16 | 9.48 | 6.13 |

Hot repeats at 32 clients reached 1,559 tok/s with the original weights at a 128-token budget, 1,519 tok/s with W8A8 EXP at 256 tokens and 1,466 tok/s with W8A8 ALL at 256 tokens. The budgets differ, so those three rows are not a like-for-like comparison; they show that the cold tail is not a steady-state property.

### 8.3 Interactive answers

| Profile | Clients | Completed | Output tok/s | TTFT p95 (s) | Visible answer p95 (s) |
| --- | --- | --- | --- | --- | --- |
| Original weights | 4 | 20/20 | 112 | 0.46 | 1.19 |
| Original weights | 8 | 40/40 | 202 | 0.67 | 1.34 |
| Original weights | 16 | 80/80 | 325 | 0.75 | 1.49 |
| Original weights | 32 | 160/160 | 231 | 9.57 | 11.49 |
| W8A8 EXP | 4 | 20/20 | 112 | 0.55 | 1.28 |
| W8A8 EXP | 8 | 40/40 | 198 | 0.65 | 1.39 |
| W8A8 EXP | 16 | 80/80 | 323 | 0.77 | 1.48 |
| W8A8 EXP | 32 | 160/160 | 405 | 1.65 | 2.95 |
| W8A8 ALL | 4 | 20/20 | 111 | 0.51 | 1.22 |
| W8A8 ALL | 8 | 40/40 | 199 | 0.67 | 1.25 |
| W8A8 ALL | 16 | 80/80 | 298 | 0.96 | 1.68 |
| W8A8 ALL | 32 | 160/160 | 394 | 1.35 | 2.65 |

### 8.4 Long context

| Profile | Single 130,020-token request, start / middle / end (s) | 131,050-token request (s) | Two concurrent 130,020-token requests (s) | Mixed: long TTFT (s) / short visible answer p95 (s) |
| --- | --- | --- | --- | --- |
| Original weights | 14.39 / 14.20 / 14.19 | 14.32 | 30.13 | 15.28-15.88 / 1.56-2.16 |
| W8A8 EXP | 14.54 / 14.30 / 14.30 | 14.43 | 30.59 | 15.79 / 2.00 |
| W8A8 ALL | 14.57 / 14.37 / 14.36 | 14.50 | 30.62 | 15.57-16.20 / 1.58-2.31 |

Every retrieval returned the correct first line. At the exact boundary, a 131,050-token prompt with a forced 22-token continuation reached a total of 131,072 tokens on all three profiles, and the forced output matched the natural answer token for token up to its end-of-sequence. Only the 131,072 total is validated; the 1,048,576 figure in the model configuration is a limit, not a tested capacity.

### 8.5 Deliberate overload

| Profile | Completed | Refusals by kind | Engine rejection counter |
| --- | --- | --- | --- |
| Original weights | 64/80 | 13 pre-token SSE 503, 3 HTTP 503 | 16 |
| W8A8 EXP | 64/80 | 16 pre-token SSE 503 | 16 |
| W8A8 ALL | 64/80 | 16 pre-token SSE 503 | 16 |

The refusals are the queue limit doing its job, not a crash: every accepted request completed, the engine rejection counter matches the refusals, and the replica stayed healthy afterwards. The corresponding `QueueOverflow` tracebacks in the server log are expected.

### 8.6 Closed-loop soak

Each phase drains before the next one starts, and the phase counters are checked for aborts, errors, preemptions and refusals.

**Original weights, short soak**

| Phase | Completed | Seconds | Requests/s | Output tok/s | Visible answer p95 (s) | Drained | Bad counters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chat x8 | 800 | 122.4 | 6.54 | 184 | 1.50 | yes | 0 |
| chat x16 | 480 | 45.9 | 10.45 | 295 | 1.83 | yes | 0 |
| fixed x16 | 320 | 95.6 | 3.35 | 857 | 0.77 | yes | 0 |
| fixed x32 | 640 | 119.5 | 5.36 | 1371 | 0.84 | yes | 0 |

**W8A8 EXP, short soak**

| Phase | Completed | Seconds | Requests/s | Output tok/s | Visible answer p95 (s) | Drained | Bad counters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chat x8 | 800 | 135.2 | 5.92 | 168 | 1.67 | yes | 0 |
| chat x16 | 480 | 46.9 | 10.24 | 289 | 1.79 | yes | 0 |
| fixed x16 | 320 | 101.2 | 3.16 | 810 | 0.75 | yes | 0 |
| fixed x32 | 640 | 118.7 | 5.39 | 1380 | 0.83 | yes | 0 |

**W8A8 EXP, long endurance**

| Phase | Completed | Seconds | Requests/s | Output tok/s | Visible answer p95 (s) | Drained | Bad counters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chat x8 | 3200 | 545.9 | 5.86 | 165 | 1.69 | yes | 0 |
| fixed x16 | 960 | 320.4 | 3.00 | 767 | 0.79 | yes | 0 |
| fixed x32 | 1280 | 239.3 | 5.35 | 1369 | 0.80 | yes | 0 |

After the endurance the replica reported 6,141 stop and 4,804 length finishes, zero aborts, zero errors, zero preemptions and 16 admission refusals, all of them from the deliberate overload run, with 1,190,901 generated tokens. These runs are tens of minutes, not a 24-hour stability claim.

### 8.7 Memory

| Profile | Weight memory per die | HBM after startup (MB) | HBM after the capacity sweep (MB) |
| --- | --- | --- | --- |
| Original weights | 23.79 GiB | 46,507-46,766 | 49,538-49,785 |
| W8A8 EXP | 13.36 GiB | 35,828-36,071 | 38,852-39,163 |
| W8A8 ALL | 13.21 GiB | 35,677-35,943 | 38,786-38,945 |

The 4096-block override plans 516,222 tokens of KV cache, about 3.94 times 131,072. That is a planning figure, not a concurrency guarantee: fragmentation, queueing and long requests all reduce what is usable.

## 9 Performance Tuning and Recommended Configuration

The following values are the ones measured in [Section 8](#8-performance-evaluation), not globally optimal ones. Re-measure before changing any of them, and change one at a time:

| Option | Recommended | Reason |
| --- | --- | --- |
| `--seqs` | 32 | Allows more concurrent requests while keeping MTP-3 decode capture sizes within the graph budget. Use 64 only after checking HBM headroom. |
| `--blocks` | 4096 | Provides more KV cache blocks for long context and concurrency than the 2048 used for the earlier baseline. |
| `--long-prefill-tokens` | 2048 | Caps a competing long prefill without starving it. The earlier 512 cap made two concurrent 130K requests take 74-77 s instead of 28-31 s. |
| `--prefill-interval` | 8 | Reserves steps for decoding while long prefills run. Combined with the 2048 cap it keeps short answers visible in about 2 s during a 130K prefill. |
| `--batch-tokens` | 8192 | Script default. Lower it for lower per-step latency or raise it for prefill throughput, then re-measure. |
| `--no-mtp` | not recommended for serving | Keeps MTP-3 enabled by default; use `--no-mtp` only for baseline comparisons or troubleshooting. |

**Checkpoint choice.** The three checkpoints were measured with the configuration above:

| Checkpoint | Weight memory per die | First-sweep 32-client tok/s | Top-1 agreement | KL lower bound (nats) | GSM8K |
| --- | --- | --- | --- | --- | --- |
| Original weights | 23.79 GiB | 1539 | — | — | 1274/1319 |
| W8A8 EXP | 13.36 GiB | 1426 | 97.88% | 0.001505 | 1268/1319 |
| W8A8 ALL | 13.21 GiB | 697 | 97.15% | 0.002390 | 1276/1319 |

Serve W8A8 EXP by default: it quantizes the fewest matrices, matches the original weights in throughput, and leaves about 10 GiB more HBM per die. Keep the original weights as the immediate rollback target. W8A8 ALL quantizes 96 more matrices than EXP for about 0.15 GiB less weight memory and roughly twice the KL gap, so it is not the default. The W8A8 ALL throughput row is the cold-tail case; its hot repeat at 32 clients reached 1,466 tok/s.

Keep prefix caching disabled and keep the server on loopback. Use the same benchmark command, prompt mix and concurrency levels so that results remain comparable. The first sweep after a cold start is not a steady-state measurement: warm the service at the concurrency you intend to admit before trusting latency.

## 10 FAQ

For general environment, installation, and parameter questions, refer to the [Public FAQs](../../faqs.md). This section covers only issues specific to this deployment.

- **401 without a token:** expected. Use the helper or read `api.key` in a client process; do not print the token or put it in a shell command.
- **"Expected a W8A8_DYNAMIC checkpoint":** the description has an incompatible `model_quant_type`. Confirm the correct conversion output and manifest. The original BF16 path has no quantization description.
- **Worker fails to load `libatb.so`:** source the ATB environment script for your CANN 9.1.0 installation as described in [Section 4.1](#41-source-code-installation).
- **KV cache allocation fails:** check die availability and free memory with the operator. Reduce `--blocks` or `--seqs` and revalidate the target context length before admitting requests.
- **Service is not reachable from another host:** intentional. Use an SSH local forward or an external authenticated gateway; do not change the bind address.

## 11 INT8 (C8) KV Cache and 1M Context Feasibility

### 11.1 What the C8 path changes

`--kv-int8` (which adds `--kv-cache-dtype int8`) changes only the main KV plane of the eight DSA sparse-MQA blocks. The launcher keeps the switch off by default, so the default command line and behavior are unchanged. When the switch is off, the BF16 layout is still a single `[K(256) | V(256)]` row per token plus an indexer-key row; when it is on, the main plane is stored as one 528-byte row per token:

| Bytes in the main row | Contents |
| --- | --- |
| `0..255` | K, symmetric int8, 256 values |
| `256..511` | V, symmetric int8, 256 values |
| `512..527` | four FP32 dequantization scales: K tile 0, K tile 1, V tile 0, V tile 1 |

A tile is 128 consecutive values, so K and V each have two independent scales. The quantization boundary is the paged-cache write: the Ascend kernel in `sparse_mqa.py` quantizes each `[K | V]` row per 128-value tile on insertion, with scale `max(abs(tile)) / 127` clamped away from zero. The dequantization boundary is inside `npu_kv_quant_sparse_flash_attention_vllm` (`key_quant_mode=value_quant_mode=2`, `tile_size=128`, `rope_head_dim=0`, `attention_mode=2`): the operator reads the packed row, applies its tile scales and returns the same 512-dimensional output for the query padded with 256 zeros, so the second 256 output elements are still the weighted sum of V. There is no full-cache BF16 dequantization workspace.

The scale view is a zero-copy FP32 reinterpretation of each row tail: with a contiguous main plane of shape `[blocks, kernel_block_size, 1, 528]`, its scale view has shape `[blocks, kernel_block_size, 1, 4]` and strides `(kernel_block_size * 132, 132, 132, 1)` in FP32 elements. The main plane must be contiguous along the last dimension and 4-byte aligned; the backend rejects other views instead of silently copying. The two cache components remain contiguous planes in this order: main plane first, then the indexer plane.

The indexer key is deliberately **not** quantized. It stays a contiguous BF16 `[blocks, kernel_block_size, 1, 128]` plane, so the lightning indexer's top-k selection runs on exactly the same BF16 inputs as the baseline. Only the main K/V used by sparse attention is int8. The MTP draft is a plain dense MQA layer and is also kept in BF16 even when `--kv-cache-dtype int8` is set; the GDP blocks keep their BF16 convolution history and FP32 recurrent state. This makes the C8 change narrower than W8A8 weight quantization and leaves the indexer, draft and GDP numerics untouched.

The per-token cache accounting changes from `(256 + 256 + 128) * 2 = 1280` bytes to `528 + 128 * 2 = 784` bytes, a **38.75% reduction for the DSA rows** (the main KV payload itself drops by 48.4%, but the BF16 indexer row and the four FP32 scales are not reduced). For one 4096-block plan this saves about 1.94 GiB per die out of the reported 24.92 GiB planned KV cache, because only the eight DSA planes shrink.

### 11.2 One-million-token memory account

The 1,048,576-token limit in the model configuration has not been hardware-validated. The following is a planning estimate from the measured 131,072-context configuration (`--num-gpu-blocks-override 4096`, planner reports 516,222 usable tokens and 24.92 GiB per-die KV cache). At 128 tokens per block, one million tokens need at least 8,192 logical blocks. The observed planner overhead (516,222 / 524,288 usable tokens per 4096-block override, about 1.5%) means the override should be about **8,320 blocks** (8,192 minimum plus headroom).

At 4096 blocks the eight DSA planes account for `4096 * 128 * 8 * 1280 = 5.0 GiB` (4.92 GiB for the 516,222 planned tokens). The other **about 19.9 GiB** of the 24.92 GiB plan is per-block GDP convolution/recurrent state and other non-DSA cache, which scales with the block count, not with the DSA token width. At 1M (about 8,320 blocks) that non-DSA part becomes roughly **40.5 GiB**. Therefore:

| Per-die item at ~8,320 blocks | BF16 KV (GiB) | INT8 C8 main KV (GiB) |
| --- | --- | --- |
| Eight DSA planes | 10.16 | 6.22 |
| GDP convolution/recurrent state and other per-block cache | 40.46 | 40.46 |
| **Planned KV total** | **50.62** | **46.68** |
| W8A8 EXP weights | 13.36 | 13.36 |
| Activation and decode graph | ~1.85 | ~1.85 |
| **Total per die** | **~65.8** | **~61.9** |

Read this table as an estimate, not a measurement: the 40.46 GiB GDP term is inferred from the reported total minus the eight DSA planes, and the planner may pad or reserve additional memory. The conclusion is nonetheless clear. C8 alone is **necessary but not sufficient** for 1M on the current 8-die TP8 node:

- The original-weight checkpoint (23.79 GiB weights) cannot fit even on a fully free 64 GiB die at 1M; use W8A8 EXP (13.36 GiB).
- With W8A8 EXP and C8, the estimated total is about 61.9 GiB per die. A clean 64 GiB die leaves only about 2 GiB of headroom, which is not enough to treat as a safe deployment margin.
- One die on the current shared node already has another process using about 10 GiB, leaving roughly 54 GiB. That die cannot start the 1M configuration at all.
- The dominant 1M cost is the per-block GDP state (about 40.5 GiB), not the DSA KV rows. Quantizing the DSA main KV with C8 removes about 3.94 GiB; also quantizing the indexer key would remove only another 1.0 GiB, so indexer C8 is not a solution by itself.

Recommended paths to a reliable 1M service, in order of expected engineering cost:

1. **Reduce per-block GDP state**: the 8,320-block plan allocates a state slot per block although only `--max-num-seqs` requests are active. Allocating GDP state per active request, or offloading/compressing it, is the only change that removes tens of GiB.
2. **Use a larger or dedicated memory budget**: for an 8-die node, a clean 64 GiB per die with W8A8 EXP and C8 is borderline; a node with more free HBM or a validated wider parallel configuration is needed for margin. Within this implementation, TP8 is the maximum supported configuration (TP must divide both 16 attention heads and 24 GDP heads; DP/PP/EP are rejected by `Mistral5NanoConfig`). More dies in the same TP group would only help if the DSA KV and GDP state are actually sharded; the single MQA KV head is replicated across TP ranks today.
3. **Further quantization/offload** (indexer C8, GDP state quantization, host offload) as a research follow-up; none is implemented or validated here.

### 11.3 Prefill latency extrapolation

The measured single-request prefill of 130,020 tokens is 14.2-14.6 s on this TP8 stack. Scaling by tokens linearly (8.06x for 1,048,576 tokens) gives an optimistic **about 115-118 s** per 1M prefill. That is a lower bound: the lightning indexer must score candidate keys for every query, so if its work remains dense in the sequence length the prefill cost grows quadratically, and 130k-to-1M is 65x, or roughly **15-16 minutes**. GDP, MoE and the top-k sparse attention itself are linear in the token count, so the indexer is the component to measure first. With `--max-num-batched-tokens 8192`, a 1M request is also split into about 128 prefill chunks; chunking and the growing prefix should be measured at 256k and 512k before extrapolating further. None of these 1M numbers are measured results.

### 11.4 Precision risk and verification plan

Only the DSA main K/V is quantized. The indexer key, MTP draft, GDP state and all weights stay in their existing precision, so top-k selection and recurrent state remain bit-identical to the baseline path for the same inputs. The main risk is sparse-attention output error from per-128-tile symmetric int8 rounding: every tile has max error up to half an int8 step, and an outlier in a 128-value tile can reduce the resolution of the other 127 values. The dynamic per-token, per-tile FP32 scale absorbs most outliers, but long-context needle retrieval is the most sensitive test because a distant, low-magnitude value can be rounded away and the attention softmax can still amplify it. Use the existing `benchmarks/benchmark_mistral5_serving.py --workload needle` harness at 130k first (start, middle and end), then at 256k, 512k and finally 1M if memory allows. Compare C8 against the same W8A8 EXP BF16-KV capture with `benchmarks/eval_mistral5_w8a8.py` (perplexity, GSM8K, top-1 agreement and the partition-KL proxy): require the same needle answer at all positions and keep the existing gates (for example `--max-ppl-increase 0.02 --max-gsm8k-drop-pp 1 --min-top1 0.90`). Also log the first mismatch and check low-magnitude/zero tiles explicitly; all-zero tiles clamp their scale to `1e-12` and dequantize to exactly zero. Stop and revert to BF16 KV if retrieval fails or the KL gap approaches the W8A8 ALL gap.

## 12 Declaration

This document describes an experimental development-branch deployment. It is not a production support commitment, no released image is claimed to include these changes, and the supported configuration, scripts, and interfaces may change. The service is intended for loopback-only evaluation and must not be exposed publicly or used without an external gateway and an appropriate model license.
