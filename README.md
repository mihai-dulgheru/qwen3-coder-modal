# Qwen3-Coder-30B on Modal

Test the **`qwen3-coder:30b`** model (HuggingFace: `Qwen/Qwen3-Coder-30B-A3B-Instruct`)
on a cloud GPU using [Modal](https://modal.com). Your laptop runs only a thin
client; Modal provisions the GPU, downloads the weights, serves an
OpenAI-compatible API, and bills per-second only while a container is running.

> **Why the cloud?** This machine has an **AMD Radeon 890M** integrated GPU
> (~0.3 GB dedicated VRAM) and **32 GB system RAM**, with no CUDA. Qwen3-Coder-30B
> is a Mixture-of-Experts model (~30.5B params, ~3.3B active) whose BF16 weights
> are ~61 GB — it cannot run locally here at usable speed. Modal gives you an
> 80 GB NVIDIA GPU on demand instead.

---

## What's in this project

| File               | Purpose                                                                                                     |
|--------------------|-------------------------------------------------------------------------------------------------------------|
| `serve_vllm.py`    | **Recommended.** Serves the model with [vLLM](https://docs.vllm.ai) as an OpenAI-compatible API on an H100. |
| `serve_ollama.py`  | Alternative. Serves the exact `qwen3-coder:30b` Ollama tag (quantized, ~19 GB).                             |
| `test_client.py`   | Local client that streams a few coding prompts to the endpoint via the `openai` SDK.                        |
| `requirements.txt` | Local Python deps (`modal`, `openai`). The GPU-side deps live in the Modal image.                           |

---

## Prerequisites

- **Python 3.10+** installed and on your `PATH` (check with `python --version`).
- A free **Modal account** — sign up at https://modal.com (no credit card needed
  to start; new accounts include free monthly compute credits).
- Internet access. Nothing GPU-related is installed on your laptop.

---

## 1. Set up (run once)

All commands below are **Windows PowerShell** (this machine's shell). macOS/Linux
equivalents are noted where they differ.

```powershell
# From inside this project folder:  C:\tmp\qwen3-coder-modal

# Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# (macOS/Linux:  python3 -m venv .venv  &&  source .venv/bin/activate)

# If activation is blocked by execution policy, run this once for the session:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned

# Install the local tools
python -m pip install --upgrade pip
pip install -r requirements.txt
#   (or just:  pip install modal openai)

# Authenticate with Modal — opens a browser to link your account/token
python -m modal setup
#   (the task wrote `python3 -m modal setup`; on Windows use `python`)
```

`python -m modal setup` writes a token to `~/.modal.toml`. You only do this once
per machine.

---

## 2. Serve the model (Option A — vLLM, recommended)

`modal serve` runs the app **live** while the command is open (auto-reloads on
edits, shuts down on `Ctrl-C`). Great for testing.

```powershell
modal serve serve_vllm.py
```

Modal builds the image, then prints a public URL like:

```
https://<your-workspace>--qwen3-coder-vllm-serve.modal.run
```

> **First run is slow** (several minutes): it builds the CUDA image and downloads
> ~61 GB of weights into a Modal Volume. Subsequent starts reuse the cache and
> come up in well under a minute. Keep this terminal open.

### Configure the `.env` (recommended)

`test_client.py` auto-loads a `.env` file from this folder, so you don't have to
re-set environment variables in every terminal. Copy the template and fill in the
URL Modal printed:

```powershell
Copy-Item .env.example .env
notepad .env        # set MODAL_VLLM_URL to your endpoint
```

`.env` keys read by the **client** (`test_client.py`):

| Key              | Meaning                                                                                                                                     |
|------------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| `MODAL_VLLM_URL` | The endpoint from `modal serve`/`modal deploy`. `modal serve` URLs end in `-dev`; `modal deploy` drops it. The client appends `/v1` itself. |
| `VLLM_API_KEY`   | Bearer token; must match `API_KEY` in `serve_vllm.py`.                                                                                      |
| `VLLM_MODEL`     | Served model name (`qwen3-coder`, or `qwen3-coder:30b` for Ollama).                                                                         |

Optional `.env` keys read by the **server** (`serve_vllm.py` also loads `.env`):

| Key                | Meaning                                                                                           |
|--------------------|---------------------------------------------------------------------------------------------------|
| `HF_SECRET_NAME`   | HuggingFace token secret name. Defaults to `huggingface-secret`; set `""` to run unauthenticated. |
| `VLLM_SERVE_MODEL` | Override the served model (e.g. the tiny smoke-test model).                                       |
| `VLLM_SERVE_GPU`   | Override the GPU type (e.g. `L4`).                                                                |

> Server keys in `.env` **persist across runs** (unlike per-session shell vars).
> Comment out `VLLM_SERVE_MODEL` / `VLLM_SERVE_GPU` before the real 30B run.

`.env` is git-ignored. The `.env` already in this folder is pre-filled with the
`modal serve` dev URL for the `dulgherumihai19` workspace — adjust it if your URL
differs. Loading `.env` requires `python-dotenv` (in `requirements.txt`); if it
isn't installed, env vars / CLI flags still work.

### Test it from a second terminal

Open a **new** PowerShell window in the same folder and activate the venv. With a
`.env` in place, no extra setup is needed:

```powershell
.\.venv\Scripts\Activate.ps1

# Run the built-in demo prompts (streams output) — reads .env automatically
python test_client.py

# Or ask your own question
python test_client.py --prompt "Write a thread-safe LRU cache in Python."
```

Prefer not to use `.env`? Set the variable inline instead and CLI flags / env
vars take precedence:

```powershell
$env:MODAL_VLLM_URL = "https://<your-workspace>--qwen3-coder-vllm-serve-dev.modal.run"
python test_client.py
```

### Or test with `curl` (OpenAI Chat Completions format)

```powershell
curl "$env:MODAL_VLLM_URL/v1/chat/completions" `
  -H "Authorization: Bearer qwen3-coder-test-key" `
  -H "Content-Type: application/json" `
  -d '{\"model\":\"qwen3-coder\",\"messages\":[{\"role\":\"user\",\"content\":\"Reverse a linked list in C.\"}]}'
```

### Deploy persistently (optional)

To keep the endpoint up after you close the terminal (it still scales to zero
when idle, per `scaledown_window`):

```powershell
modal deploy serve_vllm.py
```

---

## 2b. Smoke-test on a tiny model first (recommended)

Before paying for an H100 to load 61 GB, validate the whole pipeline (image →
download → serve → client → auth) on a ~1 GB model and a cheap GPU. `serve_vllm.py`
reads two optional env vars, so **no code edit is needed** — set them in the
**server terminal** before `modal serve`:

```powershell
# Server terminal (Terminal 1)
$env:VLLM_SERVE_MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"   # ~1 GB, loads in seconds
$env:VLLM_SERVE_GPU   = "L4"                                 # cheap 24 GB GPU
modal serve serve_vllm.py
```

Everything else is unchanged — **same app, same URL, same client**. In Terminal 2:

```powershell
python test_client.py
```

The `qwen3-coder` model alias still maps to whatever is loaded, so your `.env`
needs no edits. (A 0.5B model is far weaker than the real thing — this only
proves the plumbing works.)

**Switch back to the 30B model:** close the server terminal (env vars are
per-session), or clear them explicitly, then serve again:

```powershell
Remove-Item Env:VLLM_SERVE_MODEL, Env:VLLM_SERVE_GPU
modal serve serve_vllm.py
```

---

## 3. Serve the model (Option B — Ollama, exact `qwen3-coder:30b` tag)

If you specifically want Ollama's quantized build and tag:

```powershell
modal serve serve_ollama.py
```

It pulls `qwen3-coder:30b` on first start (cached afterward) and also exposes an
OpenAI-compatible API at `/v1`, so the same client works — just point it at the
Ollama URL and use the full tag as the model name:

```powershell
$env:MODAL_VLLM_URL = "https://<your-workspace>--qwen3-coder-ollama-serve.modal.run"
python test_client.py --model qwen3-coder:30b --api-key ollama
```

---

## Configuration knobs

Edit the constants at the top of `serve_vllm.py`:

| Constant             | Default                  | Notes                                                                                                                                    |
|----------------------|--------------------------|------------------------------------------------------------------------------------------------------------------------------------------|
| `GPU_TYPE` / `N_GPU` | `"H100"` / `1`           | H100 (80 GB) is the cheapest BF16 fit. `N_GPU` also sets `--tensor-parallel-size`, so raising it shards the model across that many GPUs. |
| `API_KEY`            | `"qwen3-coder-test-key"` | Bearer token clients must send. **Change it.**                                                                                           |
| `MAX_MODEL_LEN`      | `32768`                  | Lower = more GPU memory for batching; the model supports up to 256K.                                                                     |
| `FAST_BOOT`          | `True`                   | `enforce-eager`: faster cold start, slightly slower decode. Set `False` for max throughput.                                              |
| `MODEL_REVISION`     | `"main"`                 | Pin to a commit hash for reproducible deploys.                                                                                           |

**Smaller/cheaper GPU?** Switch `MODEL_NAME` to the FP8 build
`Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8` (~30 GB), which fits a single
**A100-40GB** or **L40S (48 GB)** — set `GPU_TYPE = "A100-40GB"` or `"L40S"`.

### Launch-time overrides (no code edit)

`serve_vllm.py` reads these in the **server terminal** — either as shell env vars
or from `.env` (it loads `.env` on startup, just like the client) — so you can
change behavior per run without editing the file:

| Env var            | Overrides                                                                            | Example                                         |
|--------------------|--------------------------------------------------------------------------------------|-------------------------------------------------|
| `VLLM_SERVE_MODEL` | `MODEL_NAME`                                                                         | `Qwen/Qwen2.5-Coder-0.5B-Instruct` (smoke test) |
| `VLLM_SERVE_GPU`   | `GPU_TYPE`                                                                           | `L4`, `A100-40GB`, `H200`                       |
| `HF_SECRET_NAME`   | HuggingFace token secret name (default `huggingface-secret`; `""` = unauthenticated) | `huggingface-secret`                            |

**Shell vs `.env` — mind the lifetime:** shell vars are per-PowerShell-session
(close the terminal, or `Remove-Item Env:NAME`, to reset). Values in `.env`
**persist across runs**, so comment out `VLLM_SERVE_MODEL` / `VLLM_SERVE_GPU` in
`.env` before the real 30B run — otherwise you'll keep serving the smoke-test
model. A shell var set in the current session overrides the `.env` value.

## Two different credentials (don't confuse them)

|                              | Endpoint API key                                                              | HuggingFace token                                                 |
|------------------------------|-------------------------------------------------------------------------------|-------------------------------------------------------------------|
| **What it guards**           | Calls to *your* Modal endpoint                                                | *Downloading the model* from huggingface.co                       |
| **Set in**                   | `API_KEY` in `serve_vllm.py` → sent by the client via `VLLM_API_KEY` (`.env`) | `HF_TOKEN`, via a Modal Secret                                    |
| **Symptom if wrong/missing** | `401 Unauthorized` from the client                                            | `Warning: You are sending unauthenticated requests to the HF Hub` |

The warning you saw is the **second** one — it's about HuggingFace, not your
endpoint, and is harmless for this public model. To silence it (and lift HF
download rate limits):

```powershell
# 1. Create a read token at https://huggingface.co/settings/tokens
# 2. Store it as a Modal secret (the key MUST be named HF_TOKEN):
modal secret create huggingface-secret HF_TOKEN=hf_xxxxxxxxxxxx

# 3. Just serve -- serve_vllm.py attaches the "huggingface-secret" secret by default:
modal serve serve_vllm.py
```

`huggingface_hub` reads `HF_TOKEN` from the environment automatically, so nothing
else changes. `serve_vllm.py` defaults `HF_SECRET_NAME` to `"huggingface-secret"`,
so once that secret exists it is attached automatically — no env var to set.

- **Different secret name?** Set `HF_SECRET_NAME` (env var or `.env`) to point at it.
- **Force unauthenticated downloads?** Set `HF_SECRET_NAME=""` (empty). Fine for
  public models — you just get the warning back.
- **Heads-up:** with the default in place, `modal serve` fails if no secret named
  `huggingface-secret` exists. Create it (above) or launch with `$env:HF_SECRET_NAME = ""`.

### Securing the *endpoint* key (recommended over the hard-coded default)

The endpoint's `API_KEY` is currently the hard-coded `qwen3-coder-test-key`. To
move it into a secret instead:

```powershell
modal secret create qwen3-coder-key API_KEY=your-strong-token
```

Then in `serve_vllm.py` add `modal.Secret.from_name("qwen3-coder-key")` to the
`_secrets` list (or the `secrets=[...]`), read `os.environ["API_KEY"]` inside
`serve()`, and set the same value as `VLLM_API_KEY` in your `.env`.

---

## Cost & cleanup

- You are billed **per second only while a container is running.** With
  `scaledown_window = 15 min`, the GPU spins down 15 minutes after the last
  request. `modal serve` also stops everything on `Ctrl-C`.
- Check what's running and stop a deployed app:

  ```powershell
  modal app list
  modal app stop qwen3-coder-vllm     # or qwen3-coder-ollama
  ```

- The downloaded weights live in Modal Volumes (`huggingface-cache`,
  `vllm-cache`, `ollama-cache`). They persist (and are free-to-cheap to store)
  so re-runs are fast. To reclaim the space:

  ```powershell
  modal volume list
  modal volume delete huggingface-cache
  ```

---

## Troubleshooting

- **`modal: command not found`** — activate the venv first, or use
  `python -m modal ...`.
- **`Activate.ps1 cannot be loaded` (execution policy)** — run
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` once, then
  re-activate.
- **Client can't connect / 404** — make sure the server terminal is still
  running, the URL is exactly what Modal printed, and you didn't add `/v1`
  yourself (the client appends it automatically; `curl` examples include it).
- **401 Unauthorized** — the client `--api-key` must match `API_KEY` in
  `serve_vllm.py` (for Ollama, any non-empty key works).
- **CUDA out of memory** — lower `MAX_MODEL_LEN`, reduce `max_inputs` in
  `@modal.concurrent`, or switch to the FP8 model / a bigger GPU.
- **vLLM doesn't recognize the model** — bump `VLLM_VERSION`; Qwen3-Coder needs
  vLLM ≥ 0.21.
- **First request times out** — the cold start downloads ~61 GB. Wait for the
  server log to print that vLLM is ready, then retry.
- **`modal serve` prints the URL but no vLLM logs ever appear (0 containers in
  the dashboard)** — expected: the GPU function is **scale-to-zero**, so the
  container only cold-starts when the *first request* hits the endpoint. Send one
  (`python test_client.py`, or `curl <url>/health`) and the boot logs will stream
  in the server terminal. To boot eagerly instead, add `min_containers=1` to the
  `@app.function(...)` decorator (keeps a GPU warm — and billing on).
- **Startup hangs for ~30 min, then `Runner has been initializing for too long`,
  with `flashinfer ... run_ninja` in the traceback** — vLLM's default `auto` MoE
  backend picks **FlashInfer CUTLASS** on Hopper (H100/H200), which JIT-compiles
  CUDA kernels on first boot and overran the startup timeout. This repo pins
  `MOE_BACKEND = "triton"` (passed as `--moe-backend triton`) to skip that JIT.
  If you switch `MODEL_NAME` to an **FP8** build, Triton may not cover it — try
  `MOE_BACKEND = "flashinfer_cutlass"` and raise `startup_timeout` for the first,
  JIT-heavy boot (it caches afterward).

---

## How it works

`@modal.web_server` tells Modal to run `serve()` on a GPU container and proxy a
public HTTPS URL to the port your process listens on. vLLM's `vllm serve`
subcommand starts an OpenAI-compatible HTTP server, so any OpenAI client works
by pointing `base_url` at `<modal-url>/v1`. `@modal.concurrent` lets one GPU
container batch multiple in-flight requests (vLLM's strength), and the Modal
Volumes cache weights so you pay the multi-GB download only once.
