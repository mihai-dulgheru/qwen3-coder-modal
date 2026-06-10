"""
Serve Qwen3-Coder-30B on Modal with vLLM (OpenAI-compatible API).

This deploys the model on a cloud GPU and exposes an HTTP endpoint that speaks
the OpenAI Chat Completions / Completions protocol, so you can hit it with the
`openai` Python client, `curl`, or any OpenAI-compatible tool.

Run it:
    modal serve serve_vllm.py     # dev: live, auto-reloads, dies on Ctrl-C
    modal deploy serve_vllm.py    # persistent deployment

See README.md for the full walkthrough.
"""

import os

import modal

# Load server-side knobs (VLLM_SERVE_MODEL / VLLM_SERVE_GPU / HF_SECRET_NAME) from
# a local .env, so you can set them once instead of per PowerShell session. This
# only matters locally: Modal mounts just this .py into the container (no .env),
# and the container image has no python-dotenv -- hence the guarded import, which
# no-ops in the container instead of crashing the re-import.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ModuleNotFoundError:
    pass

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

# The HuggingFace repo. "qwen3-coder:30b" is the Ollama tag for this same model;
# its canonical HuggingFace name (what vLLM downloads) is the one below.
#
# Override at launch for a quick smoke test on a tiny model (PowerShell):
#   $env:VLLM_SERVE_MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
MODEL_NAME = os.environ.get("VLLM_SERVE_MODEL", "Qwen/Qwen3-Coder-30B-A3B-Instruct")

# Pin a revision for reproducible, cache-friendly deploys. Use a commit hash
# from https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/commits/main
# or keep "main" to always pull the latest snapshot.
MODEL_REVISION = "main"

# vLLM >= 0.21 has native support for the Qwen3-Coder (MoE) architecture.
VLLM_VERSION = "0.21.0"

# Clients must send this as `Authorization: Bearer <API_KEY>`.
# For anything beyond a throwaway test, load it from a modal.Secret instead of
# hard-coding it (see README -> "Securing the endpoint").
API_KEY = "qwen3-coder-test-key"

# Qwen3-Coder-30B-A3B is a Mixture-of-Experts model: ~30.5B total params,
# only ~3.3B active per token. BF16 weights are ~61 GB, so it needs an 80 GB
# GPU. An H100 (80 GB) is the cheapest fit; H200 / A100-80GB also work.
#
# Override with a cheaper GPU for a smoke test, e.g.  $env:VLLM_SERVE_GPU = "L4"
GPU_TYPE = os.environ.get("VLLM_SERVE_GPU", "H100")
N_GPU = 1  # bump this AND tensor-parallel-size together to shard across GPUs

VLLM_PORT = 8000
MINUTES = 60

# enforce-eager => faster cold start + lower memory, slightly slower decoding.
# Flip to False once you are happy with the setup and want max throughput.
FAST_BOOT = True

# Max context window served. The model supports far more (256K with YaRN), but
# a smaller window leaves more GPU memory for the KV cache / batching.
MAX_MODEL_LEN = 32768

# Fused Mixture-of-Experts kernel backend. With the default "auto", vLLM picks
# FlashInfer CUTLASS on Hopper (H100/H200), which JIT-compiles CUDA kernels via
# ninja on first boot -- that compile overran the startup timeout and the engine
# never bound its port. "triton" needs no heavy JIT and is what worked on the L4
# smoke test. If you switch MODEL_NAME to an FP8 build you may want a different
# backend (e.g. "flashinfer_cutlass") with a persisted JIT cache.
MOE_BACKEND = "triton"

# --------------------------------------------------------------------------- #
# Container image
# --------------------------------------------------------------------------- #

vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12"
    )
    .entrypoint([])  # remove the default CUDA entrypoint
    .uv_pip_install(
        f"vllm=={VLLM_VERSION}",
        "huggingface_hub",
    )
    .env(
        {
            # huggingface_hub 1.x downloads via hf-xet (bundled with vLLM); the
            # old hf_transfer extra was removed, and enabling it without the
            # package installed makes downloads fail. HF_XET_HIGH_PERFORMANCE
            # speeds up the xet transfers instead.
            "HF_XET_HIGH_PERFORMANCE": "1",
            "VLLM_LOG_STATS_INTERVAL": "1",
        }
    )
)

# Persist the downloaded weights (~61 GB) and vLLM's compile cache across runs,
# so the model is fetched once and subsequent cold starts are fast.
hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App("qwen3-coder-vllm")

# Attach a HuggingFace token to silence the "unauthenticated requests to the HF
# Hub" warning and lift download rate limits. Create the secret once:
#   modal secret create huggingface-secret HF_TOKEN=hf_xxx
# Defaults to that secret name; override with HF_SECRET_NAME, or set it to "" to
# run unauthenticated (still works for public models). NOTE: with a non-empty
# name, `modal serve` fails if no secret by that name exists -- clone the repo
# elsewhere? create the secret first, or launch with `$env:HF_SECRET_NAME = ""`.
_hf_secret_name = os.environ.get("HF_SECRET_NAME", "huggingface-secret")
_secrets = [modal.Secret.from_name(_hf_secret_name)] if _hf_secret_name else []

# Modal re-imports this file *inside the container*, where the launching shell's
# env vars (VLLM_SERVE_MODEL etc.) do NOT exist -- so the os.environ.get above
# runs again in the container, misses the override, and falls back to the 30B
# default. (GPU_TYPE escapes this because it's read locally for the @app.function
# decorator.) Forward the locally resolved model name into the container as a
# Secret so serve() reads the value you actually set at launch. Use a key WITHOUT
# the "VLLM_" prefix -- vLLM scans VLLM_*-prefixed env vars and warns on unknown ones.
_secrets.append(modal.Secret.from_dict({"SERVE_MODEL_NAME": MODEL_NAME}))


# --------------------------------------------------------------------------- #
# Server
# --------------------------------------------------------------------------- #


@app.function(
    image=vllm_image,
    gpu=f"{GPU_TYPE}:{N_GPU}",
    scaledown_window=15 * MINUTES,  # stay warm 15 min after the last request
    timeout=30 * MINUTES,  # generous, to cover the first-time weight download
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
    secrets=_secrets,  # HF token, only if HF_SECRET_NAME is set (see above)
)
@modal.concurrent(max_inputs=32)  # vLLM batches concurrent requests on one GPU
@modal.web_server(port=VLLM_PORT, startup_timeout=30 * MINUTES)
def serve():
    import subprocess

    # Read from the injected Secret (set at launch in the local shell). Falls
    # back to the module-level default if the Secret is somehow absent.
    model_name = os.environ.get("SERVE_MODEL_NAME", MODEL_NAME)

    cmd = [
        "vllm",
        "serve",
        model_name,
        "--revision",
        MODEL_REVISION,
        # Expose both the full repo name and a short "qwen3-coder" alias.
        "--served-model-name",
        model_name,
        "qwen3-coder",
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--api-key",
        API_KEY,
        "--tensor-parallel-size",
        str(N_GPU),
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        "0.90",
        "--moe-backend",
        MOE_BACKEND,
        "--uvicorn-log-level",
        "info",
    ]
    cmd += ["--enforce-eager"] if FAST_BOOT else ["--no-enforce-eager"]

    # Pass argv as a list (no shell=True): the command is built from constants,
    # and the list form avoids any shell-metacharacter interpretation.
    print("Launching vLLM:\n  " + " ".join(cmd))
    subprocess.Popen(cmd)
