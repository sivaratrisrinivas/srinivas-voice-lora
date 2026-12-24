#!/usr/bin/env python3
"""Small client for the Srinivas voice LoRA.

Two backends:
  --backend space   (default) calls the Gradio Space API. Needs gradio_client.
                    Private Spaces need HF_TOKEN (env var) with read access.
  --backend openai  calls any OpenAI-compatible /v1/chat/completions endpoint
                    (e.g. a Kaggle/Colab inference server behind a tunnel, vLLM, llama.cpp server).

Examples
  python voice_client.py "Write a short follow-up email to someone at Acme. Output ONLY the email."
  python voice_client.py --status
  VOICE_OPENAI_BASE_URL=https://host/v1 VOICE_MODEL=srinivas-voice python voice_client.py --backend openai "..."

Env vars
  VOICE_SPACE          default Srini410/srinivas-voice-api
  HF_TOKEN             token for a private Space (never printed)
  VOICE_OPENAI_BASE_URL, VOICE_OPENAI_API_KEY, VOICE_MODEL
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

DEFAULT_SYSTEM = (
    "You are Srinivas Sivaratri, an AI engineer from Bengaluru who builds LLM tools and the evals that check them. "
    "Write exactly the way he writes: plain, short, specific sentences, concrete numbers, lowercase is fine on X, "
    "no hype, no corporate phrasing, no em dashes."
)


def call_space(prompt: str, system: str, max_new_tokens: int, temperature: float, space: str, status_only=False):
    from gradio_client import Client
    kwargs = {}
    tok = os.environ.get("HF_TOKEN")
    if tok:
        kwargs["hf_token"] = tok
    try:
        c = Client(space, **kwargs)
    except TypeError:  # older gradio_client
        kwargs = {"token": tok} if tok else {}
        c = Client(space, **kwargs)
    if status_only:
        return c.predict(api_name="/status")
    text, status = c.predict(prompt, system, max_new_tokens, temperature, api_name="/generate")
    return {"text": text, "status": status}


def call_openai(prompt: str, system: str, max_new_tokens: int, temperature: float):
    base = os.environ.get("VOICE_OPENAI_BASE_URL", "").rstrip("/")
    if not base:
        raise SystemExit("Set VOICE_OPENAI_BASE_URL for --backend openai")
    body = {
        "model": os.environ.get("VOICE_MODEL", "srinivas-voice"),
        "messages": [{"role": "system", "content": system or DEFAULT_SYSTEM}, {"role": "user", "content": prompt}],
        "max_tokens": max_new_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    key = os.environ.get("VOICE_OPENAI_API_KEY")
    if key:
        req.add_header("Authorization", "Bearer " + key)
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    return {"text": data["choices"][0]["message"]["content"].strip(), "status": "openai-compatible"}


def write_in_voice(prompt: str, system: str = "", max_new_tokens: int = 300, temperature: float = 0.7,
                   backend: str = "space", space: str | None = None) -> dict:
    """Importable helper for outreach and X bots."""
    if backend == "openai":
        return call_openai(prompt, system, max_new_tokens, temperature)
    return call_space(prompt, system, max_new_tokens, temperature, space or os.environ.get("VOICE_SPACE", "Srini410/srinivas-voice-api"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?")
    ap.add_argument("--system", default="")
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--backend", choices=["space", "openai"], default="space")
    ap.add_argument("--space", default=None)
    ap.add_argument("--status", action="store_true", help="ask the Space whether the LoRA adapter is loaded")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.status:
        res = call_space("", "", 0, 0, a.space or os.environ.get("VOICE_SPACE", "Srini410/srinivas-voice-api"), status_only=True)
        print(json.dumps(res, indent=1))
        return
    if not a.prompt:
        a.prompt = sys.stdin.read()
    res = write_in_voice(a.prompt, a.system, a.max_new_tokens, a.temperature, a.backend, a.space)
    print(json.dumps(res, indent=1, ensure_ascii=False) if a.json else res["text"])


if __name__ == "__main__":
    main()
