#!/usr/bin/env python3
"""Generate outreach/post text with the trained Srinivas-voice LoRA on Tinker.

Usage:
  .venv/bin/python scripts/generate.py --type dm    --prompt "cold DM to the founder of X about ..."
  .venv/bin/python scripts/generate.py --type email --prompt "cold email to Jane at Acme about the eval engineer role ..."
  .venv/bin/python scripts/generate.py --type post  --prompt "X post about my new eval tool ..."
  .venv/bin/python scripts/generate.py --type dm --prompt "..." --compare      # base model vs trained LoRA
  .venv/bin/python scripts/generate.py --batch prompts.json --compare --out out.json

Reads TINKER_API_KEY from the environment only (never from or to a .env file).
Checkpoint: --checkpoint, else $SRINIVAS_VOICE_CHECKPOINT, else the newest runs/latest_checkpoint.json
written after training (fields: base_model, sft_ckpt, final_ckpt).
Prompt wording matches training: dm uses the X-reply format, email the cold-outreach format, post the X-post format.
"""
from __future__ import annotations
import argparse, json, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STARTER = ROOT / "weekend-tinker-starter"
LATEST = STARTER / "runs" / "latest_checkpoint.json"

SYSTEM = ("You are Srinivas Sivaratri, an AI engineer from Bengaluru who builds LLM tools and the evals that check them. "
          "Write exactly the way he writes: plain, short, specific sentences, concrete numbers, lowercase is fine on X, "
          "no hype, no corporate phrasing, no em dashes.")

def build_prompt(kind: str, brief: str) -> str:
    brief = brief.strip()
    if kind == "dm":
        return f"Write a reply on X in your own voice. Topic: {brief}. Output ONLY the reply text."
    if kind == "email":
        return (f"Write a cold outreach email. Subject: \"{brief}\". "
                "Use your own natural voice, keep it short and specific. Output ONLY the email.")
    if kind == "post":
        return f"Write a post on X in your own voice. Topic: {brief}. Output ONLY the post."
    raise ValueError(kind)

def resolve_checkpoint(arg: str | None) -> tuple[str | None, str]:
    if arg:
        return arg, "arg"
    if os.environ.get("SRINIVAS_VOICE_CHECKPOINT"):
        return os.environ["SRINIVAS_VOICE_CHECKPOINT"], "env"
    if LATEST.exists():
        meta = json.loads(LATEST.read_text())
        return meta.get("final_ckpt") or meta.get("sft_ckpt"), str(LATEST)
    return None, "none"

def get_renderer(base_model: str):
    from tml_renderers import renderers
    if "Qwen3.8" in base_model:
        return renderers.Qwen38.disable_thinking()
    if "Inkling-2" in base_model:
        return renderers.Inkling2()
    raise SystemExit(f"Unsupported base model: {base_model}")

def sample(client, renderer, base_model, prompt, temperature, max_tokens, n):
    import tinker
    from tml_renderers import chat, tinker as tml_tinker
    msgs = chat.OpenAIMessage.from_openai_chat_dicts([
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
    ])
    spans, _ = renderer.render_for_completion(msgs)
    toks = tml_tinker.token_spans_to_tinker_model_input(spans).to_ints()
    if "Inkling-2" in base_model and not (len(toks) >= 2 and toks[-2:] == [200001, 200004]):
        toks = toks + [200001, 200004]
    stop = renderer.stop() if callable(getattr(renderer, "stop", None)) else [200010, 200006]
    fut = client.sample(prompt=tinker.types.ModelInput.from_ints(toks), num_samples=n,
                        sampling_params=tinker.types.SamplingParams(max_tokens=max_tokens, temperature=temperature,
                                                                     top_p=0.95, stop=stop))
    out = fut.result(timeout=180)
    return [re.sub(r"<\|[^|]+\|>", "", renderer.tokenizer.decode(s.tokens)).strip() for s in out.sequences]

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--type", choices=["dm", "email", "post"])
    ap.add_argument("--prompt", help="brief: who it's for and what to say")
    ap.add_argument("--batch", help="JSON file: [{\"type\": \"dm\", \"prompt\": \"...\"}, ...]")
    ap.add_argument("--checkpoint", help="tinker:// sampler checkpoint path of the trained LoRA")
    ap.add_argument("--base-model", default=None, help="default: from latest_checkpoint.json, else thinkingmachines/Inkling-2-Small")
    ap.add_argument("--compare", action="store_true", help="also sample the untrained base model")
    ap.add_argument("--base-only", action="store_true", help="only sample the untrained base model")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("-n", type=int, default=1, help="samples per prompt")
    ap.add_argument("--out", help="write JSON results here")
    args = ap.parse_args()

    if not os.environ.get("TINKER_API_KEY", "").strip():
        raise SystemExit("TINKER_API_KEY is not set in the environment.")
    jobs = []
    if args.batch:
        jobs = json.loads(Path(args.batch).read_text())
    elif args.type and args.prompt:
        jobs = [{"type": args.type, "prompt": args.prompt}]
    else:
        ap.error("give --type and --prompt, or --batch")

    ckpt, src = resolve_checkpoint(args.checkpoint)
    base_model = args.base_model
    if not base_model and LATEST.exists():
        base_model = json.loads(LATEST.read_text()).get("base_model")
    base_model = base_model or "thinkingmachines/Inkling-2-Small"
    if not ckpt and not args.base_only:
        raise SystemExit("No trained checkpoint found. Pass --checkpoint tinker://..., set SRINIVAS_VOICE_CHECKPOINT, "
                         "or train first. Use --base-only to sample the base model.")

    import tinker
    sc = tinker.ServiceClient()
    renderer = get_renderer(base_model)
    base_client = sc.create_sampling_client(base_model=base_model) if (args.compare or args.base_only) else None
    tuned_client = None if args.base_only else sc.create_sampling_client(model_path=ckpt)
    for c in (base_client, tuned_client):
        if hasattr(c, "result"):
            c = c.result(timeout=60)

    results = []
    for j in jobs:
        p = build_prompt(j["type"], j["prompt"])
        row = {"type": j["type"], "brief": j["prompt"], "model_prompt": p, "base_model": base_model, "checkpoint": ckpt}
        if base_client is not None:
            row["base"] = sample(base_client, renderer, base_model, p, args.temperature, args.max_tokens, args.n)
        if tuned_client is not None:
            row["trained"] = sample(tuned_client, renderer, base_model, p, args.temperature, args.max_tokens, args.n)
        results.append(row)
        print(f"=== [{j['type']}] {j['prompt']}")
        if "base" in row:
            for t in row["base"]:
                print("--- BASE ---\n" + t)
        if "trained" in row:
            for t in row["trained"]:
                print("--- TRAINED ---\n" + t)
        print()
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"saved -> {args.out}")

if __name__ == "__main__":
    main()
