# Mistral 5 Nano: NemoChonk (Experimental)

## 1 Introduction

Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) is a sparse Mixture-of-Experts model with multimodal capability. Its text backbone combines gated delta-product (GDP) blocks with sparse MQA and indexer attention blocks, and includes native MTP-3 speculative decoding. The checkpoint stores routed experts as packed MXFP4 (E2M1 values with UE8M0 block scales), attention and dense weights in BF16, and some unquantized weights such as the router in FP32.

This guide covers loopback-only deployment on 4 × Ascend 910C devices (A3, 8 dies total) with TP8. Start with text generation, BF16 KV and prefix caching off. Test image input, hybrid prefix caching and C8 KV separately. These development-branch features are not a production support commitment or part of a published release. Video, audio and multi-node serving are outside this guide.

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
| Grouped fallback | Validated for ALL excluding blocks 38 and 39 | `--exclude-blocks` or `--exclude-regex` |
| MTP-3 speculative decoding | Validated | enabled by default in `examples/serve_mistral5.py` |
| Decode-only ACL graph | Validated | `FULL_DECODE_ONLY` |
| Context length | 131,072 tokens total per request | `--max-model-len 131072` |
| INT8 (C8) main KV cache | Experimental, default off | launcher `--kv-int8` or `--kv-cache-dtype int8`; indexer and MTP draft stay BF16 |
| Hybrid prefix caching | Experimental, text with BF16 KV only | `--prefix-caching`; see [Section 6.2](#62-hybrid-prefix-caching-opt-in) before enabling |
| Vision image input | Synthetic image and mixed-request smoke tests on TP8 | `--vision` with `--blocks 2048` |
| Single-replica crash recovery | Validated on process exit, not a hang detector | `examples/supervise_mistral5.py` |
| TLS gateway | Loopback-only text evaluation | `examples/mistral5_gateway`, one shared credential |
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

`W8A8` names a quantization format, not a source checkpoint. The EXP measurements here use the official `mistralai/NemoChonk-Nano-95B-A7B-Preview`, not a separately fine-tuned derivative. Record the source repository, revision and shard checksums alongside each conversion. The manifest's `input_index` is a filename, not a unique identifier for the weights.

All four source shards matched the published SHA-256 values for revision `001e8a39c5a0559a4da5683056bcc5547f0a2a18`. As a separate check on EXP, re-quantizing eight sampled rows in each of 56 expert matrices across all 28 MoE layers reproduced the stored weights, scales and offsets. Eight sampled rows from each of the 40 attention output projections also matched the original. This was a sample of the converted weights, not a full reconversion.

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

Single-node deployment runs prefill and decode together across the eight dies. The service is for local evaluation. `examples/serve_mistral5.py` fixes `--host 127.0.0.1`, enables MTP-3 and disables prefix caching by default. It keeps private credentials out of the command line and environment.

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
python examples/serve_mistral5.py --state-dir "$STATE_DIR" stop --expect-pid "${SERVER_PID:?set the verified server PID}" --if-idle
```

`metrics` prints one JSON object with the running, waiting and KV gauges, the per-reason finish counters, both admission-rejection counters, preemptions, prompt and generation token totals, and the MTP draft and accepted totals. When exported, `prefix_cache_{queries,hits}_total` count tokens and `mm_cache_{queries,hits}_total` count multimodal items. There are no prompts, outputs, paths or credentials. Stop admissions first. `--if-idle` refuses to signal while any of the three gauges is non-zero; `--expect-pid` refuses to act on a replacement server.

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
| `--prefix-caching` | off | off | Enables aligned, local GDP and DSA state reuse. Incompatible with `--vision` and `--kv-int8`. |

The baseline uses `--max-model-len 131072`, `--no-enable-prefix-caching`, `--dtype bfloat16`, `--language-model-only`, `--gpu-memory-utilization 0.65`, `--override-generation-config '{"max_new_tokens":8192}'`, and `FULL_DECODE_ONLY`. The context limit is the total prompt plus generated tokens.

The vision tower adds about 1.65B BF16 parameters (roughly 0.41 GB per rank at TP8) plus image activations and encoder cache. If the vision launch approaches HBM limits, lower `--blocks` (for example to 2048), keep `--batch-tokens` at 8192, or try `--no-mtp` while validating. The W8A8 converter leaves vision/projector tensors in BF16 (`FLOAT` in `quant_model_description.json`).

**Supported loopback interface.** Only `GET /health`, `GET /metrics`, `GET /v1/models`, `POST /v1/chat/completions`, and `POST /v1/completions` are allowed. POST requests must include `Content-Length`, use an uncompressed body of at most 2 MiB, send a single prompt, and use `n=1`. With `--vision`, the launcher selects `NanoVisionRoutes`, which raises the request-body limit to 64 MiB so that base64-encoded images fit; all other route and header checks are unchanged. The API key protects `/v1`, not the local probes. Use a dedicated network namespace and an authenticated TLS gateway with per-user and token limits before any shared use. Do not forward the probes to clients.

**Credentials.** Keep `api.key` and the generated `auth.yaml` private (0600 in a 0700 directory). The launcher passes `--config` to the Python frontend and removes inherited key and debugging settings. Never print credentials, commit the state directory, pass `--api-key`, or export `VLLM_API_KEY`: some worker libraries log environment values. To rotate a key, drain and stop the server, replace `api.key` with a fresh owner-only token using a secret manager, then start again to regenerate `auth.yaml`. Verify authentication before resuming traffic.

**Remote access.** The server must remain bound to `127.0.0.1`. If you need to reach it from another host, use an SSH local forward or an external authenticated gateway; do not change the bind address to `0.0.0.0`.

### 5.2 Supervised Service (Optional)

For unattended evaluation, `examples/supervise_mistral5.py` wraps the launcher with crash recovery. It reuses the same state directory, ownership checks, launch arguments, private `auth.yaml` and process stop logic. It never copies or prints the API key, and it keeps the service on `127.0.0.1`.

Use this **instead of** starting the server directly. Drain and stop any existing replica first. The supervisor accepts the same server options as the launcher:

```bash
python examples/supervise_mistral5.py --state-dir "$STATE_DIR" \
  start "$CONVERTED_MODEL_PATH" \
  --seqs 32 --blocks 4096 --long-prefill-tokens 2048 --prefill-interval 8
python examples/supervise_mistral5.py --state-dir "$STATE_DIR" status
python examples/serve_mistral5.py --state-dir "$STATE_DIR" wait --timeout 1800
```

Use `run` instead of `start` to keep the supervisor in the foreground (for example under a service manager). `status` reports the ownership-checked supervisor and replica PIDs; it does not read or display credentials. The supervisor writes its own `supervisor.json` and `supervisor.log` (0600) in the state directory. The log contains only lifecycle events, with credentials redacted and no prompts or generated output; it is not an access log.

After a crash, the replica restarts with exponential backoff. Defaults are a 5 s base, a 300 s ceiling, at most 5 restarts inside a 1,800 s window, and a 600 s stable-run reset. Tune them with `--backoff-base`, `--backoff-max`, `--max-restarts`, `--restart-window` and `--stable-seconds`. If the restart budget is exhausted, the supervisor exits non-zero instead of looping forever.

If the API server dies abnormally, its `VLLM::EngineCore` and `VLLM::Worker_TP*` descendants can survive and keep holding device memory. The supervisor snapshots the server's descendant PIDs and identities while it runs and persists them in `supervisor.json`. Before a restart it re-checks each snapshot entry (PID, creation time, process name and command line) and terminates only the matching processes with `SIGTERM`, then `SIGKILL` after `--orphan-timeout` seconds (default 30, bounded by `--max-descendants`, default 64). Mismatched or already-exited entries are skipped with an `orphan_skipped` event and never signalled. If any orphan survives, the supervisor logs `orphan_reap_failed` and `restart_refused`, keeps the surviving entries for a later supervisor, and exits non-zero instead of starting a replica that would compete for device memory.

Stop the supervised replica through the supervisor so it is not mistaken for a crash:

```bash
python examples/supervise_mistral5.py --state-dir "$STATE_DIR" stop --if-idle --expect-pid "${SERVER_PID:?set the verified server PID}"
```

The supervisor drains the child through the launcher, records a deliberate stop and exits without restarting it. In an isolated crash test the API parent died, the supervisor reclaimed the recorded engine and workers, and the replacement passed the readiness check about 327 seconds later. That includes the 5-second backoff and model startup. This is downtime, not failover. A live but unresponsive process requires separate health monitoring.

**Boundaries.** The supervisor does not expose the service, authenticate clients or replace the gateway. Refuse-to-start checks reject a second supervisor and any already-running owned replica; never use `pkill -f`. If the supervisor itself is killed with `SIGKILL`, its child keeps running and a new supervisor refuses to start until that replica is stopped with `examples/serve_mistral5.py ... stop --if-idle`. Do not run the launcher's `start` while a supervisor is active; use the supervisor's `stop`/`status` paths.

**Rollback.** Use the guarded supervisor stop above, confirm `status` reports no running supervisor or replica and no cleanup failures, then return to [Section 5.1](#51-single-node-online-deployment). Retain the private state for investigation if cleanup failed.

### 5.3 Loopback TLS Gateway

The optional `examples/mistral5_gateway` directory contains source, not an nginx binary or credentials. Copy the clean directory outside the checkout as a non-root user. Install nginx with its matching HTTP Perl module and Perl bindings, OpenSSL and Python 3. See `examples/mistral5_gateway/README.md` for rootless installation and a mock test. On the gateway host, with the text replica ready:

```bash
umask 077
cp -r examples/mistral5_gateway "$HOME/nano-gateway"
cd "$HOME/nano-gateway"
./gateway.sh check
./gateway.sh start
./gateway.sh verify --state-dir "$STATE_DIR"
```

TLS listens on `127.0.0.1:18443`. The plaintext listener on `127.0.0.1:18444` redirects; never send credentials there. The verifier checks the certificate and host name, reads the private key file locally and prints only verdicts. Replace the generated self-signed certificate with a trusted internal certificate before shared use. Run `./gateway.sh stop` and verify the listeners have closed to roll back without stopping the backend.

This gateway exposes only `GET /v1/models` and the two generation POST routes. It blocks the local probes, limits requests to 2 MiB, checks the top-level field list and limits each credential to 5 requests/s with a burst of 10. It forwards the Bearer token for backend authentication. This is **one shared credential**, not user isolation, token-based quotas or a public API. Use the direct loopback endpoint for benchmarks, cache salts, log probabilities and large images. Keep prefill and decode together on this single TP8 replica.

On the host, `verify` returned the expected redirect, route, authentication, size, field, model-list and rate-limit responses (308, 404, 401, 413, 400, 200 and 429). It does not start a generation. Separate authenticated TLS requests to the live backend verified both POST routes: chat streamed the visible answer `42`, a stop reason and `[DONE]`, and text completion returned the expected answer prefix. The active key was absent from the gateway, supervisor and replica logs checked after the test.

### 5.4 Multi-Node Online Deployment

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

After stopping the text replica, start the image profile. The tested checkpoint was W8A8 EXP:

```bash
python examples/serve_mistral5.py --state-dir "$STATE_DIR" \
  start "$CONVERTED_MODEL_PATH" --vision \
  --seqs 32 --blocks 2048 --long-prefill-tokens 2048 --prefill-interval 8
python examples/serve_mistral5.py --state-dir "$STATE_DIR" wait --timeout 1800
python benchmarks/check_mistral5_vision.py --api-key-file "$STATE_DIR/api.key"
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
        "reasoning_effort": "low",
        "include_reasoning": False,
        "max_tokens": 256,
    },
    timeout=300,
    allow_redirects=False,
)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

Image input constraints:

- Use inline `image_url` data URIs for trusted inputs. Do not permit untrusted remote URLs or local paths. The loopback size limit is not an outbound network policy. Video and audio are not supported.
- The processor resizes images up to 1540 × 1540 pixels and to multiples of 28 pixels (patch size 14 × spatial merge 2). The largest image produces a 55 × 55 = 3025-token vision grid, i.e. 3025 image embeddings and 3080 prompt tokens including row breaks/end markers. The smallest 28 × 28 image produces one embedding token. A 224 × 224 image produces 64 embeddings.
- The prompt template must be the Mistral chat template (`--tokenizer-mode mistral`, already set by the launcher) so that image placeholder tokens (`10`), break tokens (`12`) and end tokens (`13`) match `tekken.json`.
- Image tokens count toward the 131,072-token context and toward `--max-num-batched-tokens`. Vision mode also allows a 64 MiB request body for base64 payloads.
- The processor cache uses image hashes. Its item counters measure processor reuse, not whether the vision tower executed. Do not infer a hit from latency alone. Text prefix caching is disabled in this profile.

On W8A8 EXP with 2,048 blocks and MTP-3, a cold 224-pixel red square, the same image again, a blue square and a 1540-pixel red square each added one processor query. Hit increments were `0, 1, 0, 0`. All four visible answers were correct. With the probe's text, the small and large prompts used 98 and 3,106 tokens. A separate mixed test returned correct text and image responses concurrently.

Known limitations of the vision path:

- In a synthetic red-square check, the 224 × 224 image used 95 total prompt tokens and completed in 1.476 s, then 0.901 s on repeat. The 1540 × 1540 image used 3,105 total tokens (3,025 features, 55 separators and 25 other tokens) and completed in 1.609 s. Concurrent text and image requests returned the expected answers in 2.222 and 2.644 s. These are individual smoke tests, not a vision accuracy or throughput benchmark. Leave enough budget for reasoning; 64 tokens can expire before a visible answer.
- Only one vision tower layout is supported: Pixtral patch 14, hidden 2048, 30 layers, 16 heads, spatial merge 2, `patch_merge` projector, `adapter_bias=false`. Other configs are rejected at startup.
- No video/audio, no prefix caching, no encoder CUDA graphs (`cudagraph_mm_encoder` remains off), and no data/pipeline/context parallelism or multi-node deployment.
- W8A8 conversion quantizes the text backbone only; vision and projector weights remain BF16. The image smoke test used MTP-3, not an isolated comparison of MTP on versus off.

### 6.2 Hybrid Prefix Caching (Opt-In)

Use an isolated text replica with BF16 KV. The hybrid manager must find both the sparse-MQA K/V and indexer K blocks and a GDP checkpoint at the same committed boundary. The GDP checkpoint carries the convolution history and FP32 recurrent state. The suffix runs in separate working slots; speculative rollback slots are not shared. Only aligned prefill checkpoints can be reused, not every possible 128-token block. A different suffix, eviction, changing the salt or a restart can reduce hits.

For a matched control, start the **uncached** replica without forcing AIV, then run the uncached check below. Drain and stop it before starting the cached profile. Use the same weights and scheduling options on both. The launcher automatically removes `HCCL_OP_EXPANSION_MODE` from the cache-enabled server child's environment only. The normal uncached deployment retains the setting from the shell.

```bash
env -u HCCL_OP_EXPANSION_MODE python examples/supervise_mistral5.py --state-dir "$STATE_DIR" \
  start "$CONVERTED_MODEL_PATH" --seqs 32 --blocks 4096 --long-prefill-tokens 2048 --prefill-interval 8
python examples/serve_mistral5.py --state-dir "$STATE_DIR" wait --timeout 1800
python benchmarks/check_mistral5_prefix.py --api-key-file "$STATE_DIR/api.key" --uncached --long --strict
```

```bash
python examples/supervise_mistral5.py --state-dir "$STATE_DIR" \
  start "$CONVERTED_MODEL_PATH" --prefix-caching \
  --seqs 32 --blocks 4096 --long-prefill-tokens 2048 --prefill-interval 8
python examples/serve_mistral5.py --state-dir "$STATE_DIR" wait --timeout 1800
python benchmarks/check_mistral5_prefix.py --api-key-file "$STATE_DIR/api.key" --long --strict
```

Each case uses a fresh `cache_salt`, repeats the same input twice with that salt and forces another cold request with a different salt. The probe checks the actual prompt IDs and hit deltas. It checks the first answer line and reports token and finish-reason differences separately; `--strict` fails on either difference. It computes partition KL only while the histories match, including the first differing decision. The reference case also changes the requested answer after the shared prefix. The reported `seconds` includes the entire non-streamed response with log probabilities; use the streaming benchmark for time to first token (TTFT).

In the matched TP8 runs without forced AIV, `--long` plus four rounds of the short suite yielded 116/116 correct first lines, 5/5 changed-suffix answers and 17/17 API checks **per profile**. Within each profile, all 87 replay comparisons matched token IDs and finish reasons, with zero measured partition KL. With AIV forced in earlier trials, some continuations differed even with caching off. The control does not establish the cause or guarantee bitwise identity across workloads and batch shapes.

With the compact allocator and the cache-enabled launcher, an isolated 130,020-token probe recorded `0, 129920, 129920, 0` hits. A separate streamed needle at the start of the prompt took 14.461 s to first token cold and 0.266 s on replay. Second turns reused 2,816 tokens out of 2,866 in chat and 2,949 in a simulated tool exchange. Both answered correctly; no generated tool was executed. These are synthetic repeated inputs, not typical traffic hit rates or a general speedup.

Keep the default profile for ordinary service. Do not share one cache across trust boundaries: the salt is an input to caching, not authentication. To roll back, drain the supervisor, remove `--prefix-caching`, restore the baseline communication settings, and repeat the readiness and API checks.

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
python examples/serve_mistral5.py --state-dir "$STATE_DIR" stop --if-idle --expect-pid "${SERVER_PID:?set the verified server PID}"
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

The second row compares two original-weight captures. The last three rows use the matched original-weight re-run as the reference on the same prompt token IDs. The KL value is a partition KL lower bound using shared top-k tokens plus one merged tail bin, not full-vocabulary KL; it is reported as `mean_partition_kl_lower_bound_nats` by the script.

The two original-weight captures differ by 0.18% in perplexity and 0.0011 nats in the KL proxy. The scores span eight GSM8K questions (0.61 percentage points). These single runs do not establish a statistically significant ranking. The grouped fallback had slightly lower perplexity and higher agreement than ALL in this run, at the cost of four matrices that were no longer quantized.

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

Unless a different profile is specified, these measurements use one loopback replica started with `--seqs 32 --blocks 4096 --long-prefill-tokens 2048 --prefill-interval 8`, MTP-3 enabled and prefix caching disabled, on the validated 910C TP8 stack. They are not a performance guarantee. Two caveats apply:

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

Every retrieval returned the correct first line. At the exact boundary, a 131,050-token prompt with a forced 22-token continuation reached a total of 131,072 tokens on all three profiles, and the forced output matched the natural answer token for token up to its end-of-sequence. The three-profile comparison stops at 131,072. See [Section 11.3](#113-isolated-long-context-measurements) for a separate single-request experiment with EXP.

### 8.5 Deliberate overload

| Profile | Completed | Refusals by kind | Engine rejection counter |
| --- | --- | --- | --- |
| Original weights | 64/80 | 13 pre-token SSE 503, 3 HTTP 503 | 16 |
| W8A8 EXP | 64/80 | 16 pre-token SSE 503 | 16 |
| W8A8 ALL | 64/80 | 16 pre-token SSE 503 | 16 |

The refusals are the queue limit doing its job, not a crash: every accepted request completed, the engine rejection counter matches the refusals, and the replica stayed healthy afterwards. The corresponding `QueueOverflow` tracebacks in the server log are expected.

### 8.6 Closed-loop soak

Each phase drains before the next starts. For a timed test, replace `--rounds` with `--duration` in seconds. Each client starts the next request after the previous one finishes until the shared deadline; outstanding responses then drain. Warmup is excluded. Use an isolated replica and compare counters before and after every level. Reject PID changes, missed health checks, incorrect answers, errors, aborts, preemptions and refusals.

MTP-3 proposes up to three draft tokens per step. To verify it is active, check that both `spec_decode_num_draft_tokens_total` and `spec_decode_num_accepted_tokens_total` increase on the same process. Divide the accepted-token delta by the draft-token delta for that workload. This ratio is not a throughput speedup; that requires a matched `--no-mtp` baseline.

```bash
python benchmarks/benchmark_mistral5_serving.py --api-key-file "$STATE_DIR/api.key" \
  --workload chat --concurrency 8 --max-tokens 256 --duration 3000
python benchmarks/benchmark_mistral5_serving.py --api-key-file "$STATE_DIR/api.key" \
  --workload fixed --concurrency 16 --max-tokens 256 --duration 1800
python benchmarks/benchmark_mistral5_serving.py --api-key-file "$STATE_DIR/api.key" \
  --workload fixed --concurrency 32 --max-tokens 256 --duration 2400
```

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

The 16 admission refusals in that replica's lifetime counters were from a separate, deliberate overload run. A subsequent supervised run completed 30,400 requests in 5,668 measured seconds (94 minutes 28 seconds), not two hours. All three stages drained with no incorrect answers, errors, aborts, preemptions or refusals. Fixed 32-client output averaged 1,129 tokens/s at 256 tokens per request. This is not a 24-hour stability claim.

**W8A8 EXP, two-hour timed run after compact allocation**

The three `--duration` commands above ran sequentially on the same supervised TP8 server, using the direct loopback API rather than the rate-limited gateway. Each phase stopped issuing new requests at its deadline and drained the last batch. The measured windows totaled **7,206.835 s**, excluding warmup and transitions. The benchmark completed **43,220 requests and 5,170,869 output tokens**.

| Phase | Completed | Seconds | Requests/s | Output tok/s | Visible answer p95 (s) | End-to-end p95 (s) | MTP accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat, 8 clients | 25,680 | 3,000.770 | 8.558 | 226.82 | 1.395 | 1.425 | 45.50% |
| Fixed, 16 clients | 6,144 | 1,802.676 | 3.408 | 872.52 | 0.724 | 5.590 | 60.55% |
| Fixed, 32 clients | 11,396 | 2,403.389 | 4.742 | 1,213.86 | 0.939 | 8.027 | 60.89% |

The model accepted 3,290,772 of 5,630,913 proposed tokens (58.44%, excluding warmup). The benchmark reported no failed requests or answer-check failures. Engine counters showed no new aborts, errors, repetition stops, preemptions or admission refusals. All 691 health and device samples passed, with unchanged server PID and 33,072–33,357 MB of device HBM across the two visible dies. The previous short smoke window reached 8.94 s p95 to first visible token at 32 clients, so warmup and workload transitions matter. These synthetic results do not establish an SLA.

### 8.7 Memory

These historical capacity sweeps predate the private-plane allocation fix in [Section 11.2](#112-one-million-token-memory-account). HBM is device-wide, not just cache memory. The monitoring command exposed two of the eight dies.

| Profile | Weight memory per die | HBM after startup (MB) | HBM after the capacity sweep (MB) |
| --- | --- | --- | --- |
| Original weights | 23.79 GiB | 46,507-46,766 | 49,538-49,785 |
| W8A8 EXP | 13.36 GiB | 35,828-36,071 | 38,852-39,163 |
| W8A8 ALL | 13.21 GiB | 35,677-35,943 | 38,786-38,945 |

The 4096-block override plans 516,222 tokens of KV cache, about 3.94 times 131,072. That is a planning figure, not a concurrency guarantee: fragmentation, queueing and long requests all reduce what is usable.

**After compact allocation**, startup samples on the two visible dies were:

| W8A8 EXP profile | Blocks | Worker memory (MB) | Device HBM (MB) |
| --- | ---: | ---: | ---: |
| Text, BF16 KV, prefix off | 4096 | 27,226–27,236 | 30,054–30,326 |
| Text, BF16 KV, prefix on | 4096 | 27,135–27,139 | 29,961–30,223 |
| Text, C8, prefix off | 4096 | 24,932–24,936 | 27,758–28,020 |
| Image input, BF16 KV | 2048 | 22,046–22,070 | 24,897–25,156 |

The default supervised text replica passed all 17 API checks. It retrieved all three 130,020-token needles in 14.292–14.510 s to first token, then passed the exact 131,072 boundary check. With 128 output tokens and six measured rounds per client it returned 108.08 output tokens/s at one client and 1,494.70 aggregate tokens/s at 32. The corresponding TTFT p95 values were 161 and 965 ms. Do not compare these short sweeps directly with the 256-token sustained workloads.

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

The indexer key is deliberately **not** quantized. It stays a contiguous BF16 `[blocks, kernel_block_size, 1, 128]` plane. The MTP draft uses dense MQA and BF16 KV. GDP keeps BF16 convolution history and FP32 recurrent state. Their storage types are unchanged, but earlier attention outputs can change later inputs, index selection and generated tokens.

Each DSA row shrinks from `(256 + 256 + 128) * 2 = 1280` bytes to `528 + 128 * 2 = 784` bytes, a **38.75% reduction before padding**. The main plane, including scales, shrinks by 48.4%. Neither ratio is the reduction in allocated KV memory.

### 11.2 One-million-token memory account

The launcher caps each request at **131,072 tokens including output**. The separate 1,048,576-position experiment does not change this limit. `Available KV cache memory` is the **budget before the override**, not the allocation at 4,096 blocks.

With TP8, MTP-3 and prefix caching off, eight DSA layers and one BF16 draft use a single attention group. Each of four GDP groups contains eight state layers. The largest group determines the shared backing size. A raw GDP state uses 123,648 bytes per rank. The DSA pages have 128 tokens each: 163,840 bytes for BF16 or 100,352 bytes for C8 before padding. The draft needs 131,072 bytes, so the common attention page is 160 KiB or 128 KiB respectively.

Contiguous DSA and draft planes cannot overlay whole-page GDP state. Their independent buffers start at byte zero and need only their own span, not another entire pool each. Both the planner and the worker now count `9 shared + 8 DSA + 1 draft = 18` padded pages per block. This is 2,949,120 bytes per rank for BF16 and 2,359,296 for C8. The old allocation reserved 27 pages even though the planner charged only 9.

| KV only, per TP8 rank | BF16 KV (GiB) | C8 main KV (GiB) |
| --- | ---: | ---: |
| 4,096 blocks, before compact allocation | 16.875 | 13.500 |
| 4,096 blocks, compact allocation | 11.250 | 9.000 |
| 8,209 blocks, projected minimum for one 1M request | 22.547 | 18.037 |
| 8,320 blocks, BF16 measured and C8 projected | 22.852 | 18.281 |

At 1M, a single request would need `8192 + 4 * (1 + 3) = 8208` usable blocks: one block per 128 attention tokens and four state slots per GDP group. Reserve another block for the permanent null block. **8,209 is a theoretical minimum**, not a safe deployment setting. At 128K the corresponding planner estimate `floor(4096 * 131072 / (1024 + 16)) = 516222` is aggregate capacity, not a constant overhead ratio to extrapolate.

With synthetic TP8 layouts, the pinned CPU planner accepted the minimum of 1,041 blocks at 128K and 8,209 at 1M for both dtypes and rejected one block less. A manual block override replaces the profiled capacity during this check. It is not protection against allocating too much physical memory.

At 1M, the EXP server reported 24.77 GiB available per rank. With 8,320 blocks it allocated 12,268,339,200 bytes each for shared and private buffers (22.852 GiB total per rank). The resulting 1,062,884-token cache estimate is not a per-request limit. This table excludes weights, workspaces, graphs, allocator overhead and other processes.

### 11.3 Isolated long-context measurements

The official EXP weights ran on a separate loopback replica with TP8, MTP-3, BF16 KV, prefix caching off and an 8,192-token step budget. Only one request ran at a time. The experimental launcher used `--max-model-len 1048576`, `--num-gpu-blocks-override 8320` and `--max-num-queued-tokens 1064960`. The 4,718,454-byte prompt required a private 6 MiB text-body limit. Neither the normal launcher nor the 2 MiB gateway was used for these requests.

The test inserted a different five-digit code at the indicated position in repeated English filler and asked for it at the end. It checked the first line and natural stop, and reconciled token counts with both Tekken and the engine counters. TTFT is measured to the first nonempty text in the stream. Each entry below is one observation, not a percentile.

| Input tokens | Code position | TTFT (s) | Output tokens | Correct |
| ---: | --- | ---: | ---: | --- |
| 262,120 | Middle | 37.610 | 4 | Yes |
| 524,260 | Middle | 109.103 | 4 | Yes |
| 1,048,550 | Start | 354.926 | 9 | Yes |
| 1,048,550 | Middle | 355.028 | 9 | Yes |
| 1,048,550 | End | 354.575 | 9 | Yes |

For the exact limit, two more requests used the same middle prompt. Their prompt token IDs matched. Natural generation stopped after nine tokens, including EOS. With `ignore_eos` enabled, the same first nine tokens were followed by 17 more, so **1,048,550 input + 26 output = 1,048,576 tokens**. Only the natural answer was scored. The extra text after EOS tests length, not quality.

All seven requests drained without errors, aborts, preemptions or admission refusals. Across 235 samples, peak KV usage was 98.67%. Device-wide HBM peaked at 45,694 and 45,436 MB on the two visible dies. With almost the entire KV pool in use and about six minutes to first text, keep this test separate from interactive traffic.

The three longest streams had 30 proposed and 14 accepted draft tokens in total. This confirms speculative decoding activity on this stack, not the precise kernel dispatch or support across versions. The public fused inference attention documentation lists a KV length limit of 262,144 for a single-query decode path. Revalidate on any different software stack. Simple retrieval in repetitive input does not establish multi-document reasoning quality, sustained long outputs, concurrent 1M service or C8 compatibility at 1M.

### 11.4 Precision risk and verification plan

Before compact allocation, an EXP comparison over 61 documents and 5,338 scored tokens measured perplexity 15.27306 with BF16 KV and 15.31686 with C8 (+0.287%). Top-1 agreement was 97.60% and the mean top-20 partition KL lower bound was 0.001561 nats. GSM8K was 1,268/1,319 versus 1,273/1,319. The five-question difference is not evidence of an accuracy improvement.

After compact allocation, C8 passed 17/17 API checks. TTFT at 130,020 tokens was 14.561, 14.360 and 14.351 s for correct start, middle and end retrievals. A forced 22-token continuation of a 131,050-token prompt matched the natural answer through EOS. Workers on the two visible dies used 24,932–24,936 MB after startup. At four rounds per client and 128 output tokens per request, the single-client and 32-client fixed workloads returned 106.22 and 1,447.70 output tokens/s. These runs do not establish a speed advantage over BF16 KV.

Use `--kv-int8` on the text profile, not with `--prefix-caching`. Check all three needle positions, exact context length and API behavior after changing the layout. A large outlier in one tile reduces resolution for its neighbors. Re-run the comparison from Section 7 on representative data before adopting C8. Drain and restart without `--kv-int8` to return to BF16 KV.

## 12 Declaration

This document describes an experimental development-branch deployment. It is not a production support commitment, no released image is claimed to include these changes, and the supported configuration, scripts, and interfaces may change. The service is intended for loopback-only evaluation and must not be exposed publicly or used without an external gateway and an appropriate model license.
