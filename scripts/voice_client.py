#!/usr/bin/env python3
"""Small client for the Srinivas voice LoRA (v2 fact-preserving style rewriter).

Two backends:
  --backend space   (default) calls the private Gradio Space API. Needs gradio_client + HF_TOKEN.
  --backend openai  calls any OpenAI-compatible /v1/chat/completions endpoint.

Examples
  python voice_client.py --rewrite --task cold_outreach "I hope this email finds you well..."
  python voice_client.py --status
  python voice_client.py "Raw prompt..."
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import urllib.request

DEFAULT_SYSTEM = (
    "You are Srinivas Sivaratri, an AI engineer from Bengaluru who builds LLM tools and the evals that check them. "
    "Rewrite the provided draft into his natural, compressed voice: plain, short, specific sentences, lowercase is fine on X, "
    "no hype, no corporate phrasing, no em dashes. "
    "Preserve 100% of URLs, numbers, dates, names, and @handles from the draft. "
    "Invent 0 new facts, metrics, URLs, or @handles. Stop cleanly when the message is done. "
    "Output ONLY the rewritten message."
)


def format_rewrite_prompt(draft: str, task_type: str = "cold_outreach") -> str:
    """Must stay identical to the prompt in train_unsloth_sft_dpo.py (tests/ checks this)."""
    return (
        f"Task: {task_type}\n"
        "Rewrite the draft below into Srinivas's voice. "
        "Keep every URL, number, date, name, and @handle exactly as written. "
        "If this is an X reply, keep every @handle from the draft, including an @handle at the start. "
        "Do not copy the draft; rewrite it in his own words. Invent nothing new.\n\n"
        f"DRAFT:\n{draft.strip()}"
    )


def call_space(prompt: str, system: str, max_new_tokens: int, temperature: float, space: str, status_only=False):
    from gradio_client import Client
    tok = os.environ.get("HF_TOKEN")
    kwargs = {}
    if tok:
        key = "hf_token" if "hf_token" in inspect.signature(Client.__init__).parameters else "token"
        kwargs[key] = tok
    c = Client(space, **kwargs, verbose=False)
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


def write_in_voice(prompt: str, system: str = "", max_new_tokens: int = 280, temperature: float = 0.7,
                   backend: str = "space", space: str | None = None) -> dict:
    if backend == "openai":
        return call_openai(prompt, system, max_new_tokens, temperature)
    return call_space(prompt, system, max_new_tokens, temperature, space or os.environ.get("VOICE_SPACE", "Srini410/srinivas-voice-api"))


def rewrite_in_voice(draft: str, task_type: str = "cold_outreach", max_new_tokens: int = 280, temperature: float = 0.7,
                     backend: str = "space", space: str | None = None) -> dict:
    """Fact-preserving style rewrite helper for outreach and X bots."""
    return write_in_voice(format_rewrite_prompt(draft, task_type), DEFAULT_SYSTEM, max_new_tokens, temperature, backend, space)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="?", help="Draft to rewrite (with --rewrite) or raw prompt")
    ap.add_argument("--rewrite", action="store_true", help="Wrap input in the v2 fact-preserving style-rewriter prompt")
    ap.add_argument("--task", default="cold_outreach", choices=["cold_outreach", "follow_up", "close_out", "x_post", "x_reply"])
    ap.add_argument("--system", default="")
    ap.add_argument("--max-new-tokens", type=int, default=280)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--backend", choices=["space", "openai"], default="space")
    ap.add_argument("--space", default=None)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.status:
        res = call_space("", "", 0, 0, a.space or os.environ.get("VOICE_SPACE", "Srini410/srinivas-voice-api"), status_only=True)
        print(json.dumps(res, indent=1))
        return
    if not a.text:
        a.text = sys.stdin.read()
    if a.rewrite:
        res = rewrite_in_voice(a.text, a.task, a.max_new_tokens, a.temperature, a.backend, a.space)
    else:
        res = write_in_voice(a.text, a.system, a.max_new_tokens, a.temperature, a.backend, a.space)
    print(json.dumps(res, indent=1, ensure_ascii=False) if a.json else res["text"])


if __name__ == "__main__":
    main()
