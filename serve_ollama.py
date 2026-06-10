"""
Alternative backend: serve the exact `qwen3-coder:30b` Ollama tag on Modal.

Use this if you specifically want Ollama's quantized build (~19 GB, Q4_K_M) and
its OpenAI-compatible endpoint. For raw throughput / full-precision serving,
prefer serve_vllm.py instead.

Run it:
    modal serve serve_ollama.py
    modal deploy serve_ollama.py

The model is pulled on first start and cached in a Modal Volume, so later cold
starts skip the download. Ollama exposes an OpenAI-compatible API at `/v1`, so
test_client.py works against it too:

    python test_client.py --url <ollama-url> --model qwen3-coder:30b --api-key ollama
"""

import subprocess
import time
import urllib.request

import modal

MODEL_TAG = "qwen3-coder:30b"  # the Ollama tag from the task
OLLAMA_PORT = 11434
MINUTES = 60

# The quantized build is ~19 GB, so a single 48 GB GPU is comfortable.
# An A10G/L4 (24 GB) also works for short contexts; L40S (48 GB) is the safe pick.
GPU_TYPE = "L40S"

ollama_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl")
    .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
    .env({"OLLAMA_HOST": f"0.0.0.0:{OLLAMA_PORT}"})
)

# Cache pulled models (~19 GB) across runs.
ollama_cache = modal.Volume.from_name("ollama-cache", create_if_missing=True)

app = modal.App("qwen3-coder-ollama")


def _wait_for_ollama(timeout_s: int = 120) -> None:
    """Block until the local Ollama daemon answers, or raise."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(
                f"http://localhost:{OLLAMA_PORT}/api/tags", timeout=2
            )
            return
        except Exception:
            time.sleep(1)
    raise RuntimeError("Ollama daemon did not become ready in time.")


@app.function(
    image=ollama_image,
    gpu=GPU_TYPE,
    volumes={"/root/.ollama": ollama_cache},
    scaledown_window=15 * MINUTES,
    timeout=30 * MINUTES,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=OLLAMA_PORT, startup_timeout=30 * MINUTES)
def serve():
    # Start the daemon in the background (argv list, no shell).
    subprocess.Popen(["ollama", "serve"])
    _wait_for_ollama()
    # Pull on first run; cached in the volume thereafter.
    subprocess.run(["ollama", "pull", MODEL_TAG], check=True)
    print(f"Ollama serving {MODEL_TAG} on port {OLLAMA_PORT}")
