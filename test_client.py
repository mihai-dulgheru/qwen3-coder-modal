"""
Test the deployed Qwen3-Coder endpoint with the OpenAI Python client.

Works against either backend in this project:
  * vLLM  (serve_vllm.py)    -> model defaults to "qwen3-coder"
  * Ollama (serve_ollama.py) -> pass --model qwen3-coder:30b

Usage (PowerShell):
    $env:MODAL_VLLM_URL = "https://<you>--qwen3-coder-vllm-serve.modal.run"
    python test_client.py
    python test_client.py --prompt "Write a binary search in Go."

Or pass everything explicitly:
    python test_client.py --url https://... --api-key ... --model qwen3-coder
"""

import argparse
import os
import sys

from openai import OpenAI

# Load MODAL_VLLM_URL / VLLM_API_KEY / VLLM_MODEL from a local .env if present.
# Degrades gracefully if python-dotenv isn't installed (env vars still work).
try:
    from dotenv import load_dotenv

    load_dotenv()
except ModuleNotFoundError:
    pass

# Must match API_KEY in serve_vllm.py. For Ollama any non-empty string works.
DEFAULT_API_KEY = "qwen3-coder-test-key"

DEMO_PROMPTS = [
    "Write a Python function that returns the n-th Fibonacci number iteratively, "
    "with a docstring and type hints.",
    "In Rust, write a function that reverses a UTF-8 string by characters (not bytes) "
    "and add one sentence explaining why bytes would be wrong.",
    "Refactor this JavaScript for readability and add a comment:\n\n"
    "function f(a){return a.map(x=>x*2).filter(x=>x>5).reduce((s,x)=>s+x,0)}",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default=os.environ.get("MODAL_VLLM_URL"),
        help="Base Modal web URL printed by `modal serve`/`modal deploy`, e.g. "
        "https://you--qwen3-coder-vllm-serve.modal.run  (the '/v1' suffix is added "
        "automatically). Falls back to the MODAL_VLLM_URL env var.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("VLLM_API_KEY", DEFAULT_API_KEY),
        help="Bearer token configured on the server.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("VLLM_MODEL", "qwen3-coder"),
        help="Served model name. Use 'qwen3-coder:30b' for the Ollama backend.",
    )
    parser.add_argument(
        "--prompt",
        help="A single custom prompt. If omitted, a small demo set is run.",
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()

    if not args.url:
        sys.exit(
            "No endpoint URL. Pass --url or set MODAL_VLLM_URL to the URL printed "
            "by `modal serve serve_vllm.py`."
        )

    base_url = args.url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url += "/v1"

    client = OpenAI(base_url=base_url, api_key=args.api_key)

    prompts = [args.prompt] if args.prompt else DEMO_PROMPTS
    for prompt in prompts:
        print("=" * 80)
        print("PROMPT:", prompt)
        print("-" * 80)
        stream = client.chat.completions.create(
            model=args.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are Qwen3-Coder, a precise and helpful coding assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            print(delta, end="", flush=True)
        print("\n")


if __name__ == "__main__":
    main()
