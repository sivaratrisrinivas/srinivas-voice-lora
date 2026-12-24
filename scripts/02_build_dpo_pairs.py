#!/usr/bin/env python3
"""Stage B prep for the Srinivas-voice LoRA: build DPO preference pairs.

For every SFT training example:
  chosen   = Srinivas's real text (target_human)
  rejected = what the BASE model writes for the same prompt (on-policy), sampled on Tinker
Optionally (--stiff-drafts) also adds pairs whose rejected side is a stiff, formal rewrite of his text,
made with Gemini (needs GEMINI_API_KEY). Off by default.

Default is a DRY RUN: no network, no key needed. It validates the inputs, writes the pair skeleton
(rejected left empty) and prints a rough sampling-cost estimate.
Pass --sample to actually call Tinker (paid sampling, except on the :free base model). That needs
TINKER_API_KEY from the process environment. Never paste the key into chat.

Output: weekend-tinker-starter/datasets/dpo_pairs.json in the schema scripts/02_train_tinker_sft_dpo.py reads:
  {"total_pairs", "by_type", "pairs": [{"id", "pair_type", "system", "prompt", "chosen", "rejected"}]}
"""
from __future__ import annotations
import argparse, json, os, re, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
STARTER = HERE / "weekend-tinker-starter"
DATASETS = STARTER / "datasets"

# USD per 1M tokens, copied from scripts/02_train_tinker_sft_dpo.py PRICING (verify on Tinker)
PRICING = {
    "thinkingmachines/Inkling-2-Small": {"pre": 0.30, "samp": 1.00, "train": 1.50},
    "thinkingmachines/Inkling-2-Mini": {"pre": 0.15, "samp": 0.50, "train": 0.75},
    "thinkingmachines/Inkling-2-Mini:peft:65536:free": {"pre": 0.0, "samp": 0.0, "train": 0.0},
    "Qwen/Qwen3.8-27B": {"pre": 0.50, "samp": 3.50, "train": 4.103},
}


def load_key_env():
    """Key comes only from the process environment (TINKER_API_KEY); no .env file is read or written."""
    return None


def sample_base(records, base_model, cache_path, temperature):
    import tinker
    from tml_renderers import chat, renderers, tinker as tml_tinker
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = [r for r in records if r["id"] not in cache]
    if not todo:
        return cache
    print(f"Sampling {len(todo)} base-model outputs from {base_model} on Tinker...", flush=True)
    renderer = renderers.Qwen38.disable_thinking() if "Qwen3.8" in base_model else renderers.Inkling2()
    samp = tinker.ServiceClient().create_sampling_client(base_model=base_model)
    if hasattr(samp, "result"):
        samp = samp.result(timeout=60)
    stop_toks = renderer.stop() if callable(getattr(renderer, "stop", None)) else [200010, 200006]
    for i in range(0, len(todo), 16):
        futs = []
        for r in todo[i:i + 16]:
            msgs = chat.OpenAIMessage.from_openai_chat_dicts([
                {"role": "system", "content": r["system"]},
                {"role": "user", "content": r["prompt"]},
            ])
            spans, _ = renderer.render_for_completion(msgs)
            toks = tml_tinker.token_spans_to_tinker_model_input(spans).to_ints()
            if "Inkling-2" in base_model and not (len(toks) >= 2 and toks[-2:] == [200001, 200004]):
                toks = toks + [200001, 200004]
            futs.append((r["id"], samp.sample(
                prompt=tinker.types.ModelInput.from_ints(toks), num_samples=1,
                sampling_params=tinker.types.SamplingParams(
                    max_tokens=min(560, max(80, int(r["words"] * 1.6))),
                    temperature=temperature, top_p=0.95, stop=stop_toks))))
        for rid, fut in futs:
            try:
                out = fut.result(timeout=120)
                cache[rid] = re.sub(r"<\|[^|]+\|>", "", renderer.tokenizer.decode(out.sequences[0].tokens)).strip()
            except Exception as e:
                print(f"  [warn {rid}]: {e}", flush=True)
        cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    return cache


def stiff_drafts(records, model):
    from google import genai
    gc = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
    out = {}
    for r in records:
        q = ("Rewrite the text below into a stiff, overly formal, corporate-sounding draft (tidy topic sentences, smooth "
             "analytical transitions, balanced clauses). Keep every concrete fact and number. Return ONLY the rewrite.\n\nTEXT:\n"
             + r["target_human"])
        try:
            out[r["id"]] = (gc.models.generate_content(model=model, contents=q).text or "").strip()
        except Exception as e:
            print(f"  [warn stiff {r['id']}]: {e}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-path", default=str(DATASETS / "sft_train.json"))
    ap.add_argument("--base-model", default="thinkingmachines/Inkling-2-Small")
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--min-rejected-words", type=int, default=8, help="skip base outputs shorter than this")
    ap.add_argument("--sample", action="store_true", help="actually call Tinker to sample base-model rejections (paid)")
    ap.add_argument("--stiff-drafts", action="store_true", help="also add stiff-draft rejected pairs via Gemini (paid, needs GEMINI_API_KEY)")
    ap.add_argument("--gemini-model", default="gemini-3.5-flash-lite")
    args = ap.parse_args()

    if args.base_model not in PRICING:
        raise SystemExit(f"Unsupported --base-model. Supported: {', '.join(PRICING)}")
    recs = json.loads(Path(args.sft_path).read_text(encoding="utf-8"))["examples"]
    for k in ("id", "system", "prompt", "target_human", "words"):
        missing = [r.get("id") for r in recs if k not in r]
        if missing:
            raise SystemExit(f"SFT records missing '{k}': {missing[:5]}")
    ids = [r["id"] for r in recs]
    assert len(ids) == len(set(ids)), "duplicate ids in SFT data"

    words = sum(r["words"] for r in recs)
    est_tokens = int(words * 1.4 * 1.3) + len(recs) * 120  # rough: output ~1.4 tok/word + prompt overhead
    est = est_tokens / 1e6 * PRICING[args.base_model]["samp"]
    print(f"{len(recs)} SFT examples, {words} target words. Rough base-sampling cost on {args.base_model}: ~${est:.3f} "
          f"(~{est_tokens} tokens; verify pricing).")

    cache_dir = HERE / "cache"; cache_dir.mkdir(exist_ok=True)
    base_out, stiff = {}, {}
    if args.sample or args.stiff_drafts:
        load_key_env()
    if args.sample:
        if not os.getenv("TINKER_API_KEY", "").strip():
            raise SystemExit("Missing TINKER_API_KEY in the environment. Nothing was called.")
        base_out = sample_base(recs, args.base_model, cache_dir / f"base_rejections_{args.base_model.replace('/', '_')}.json", args.temperature)
    if args.stiff_drafts:
        if not os.getenv("GEMINI_API_KEY", "").strip():
            raise SystemExit("Missing GEMINI_API_KEY for --stiff-drafts.")
        stiff = stiff_drafts(recs, args.gemini_model)

    pairs, skipped = [], Counter()
    for r in recs:
        rej = base_out.get(r["id"], "")
        if args.sample:
            if len(rej.split()) < args.min_rejected_words:
                skipped["base_output_too_short"] += 1
            elif rej.strip() == r["target_human"].strip():
                skipped["base_output_identical"] += 1
            else:
                pairs.append({"id": f"onpol_{r['id']}", "pair_type": "on_policy_base", "system": r["system"],
                              "prompt": r["prompt"], "chosen": r["target_human"], "rejected": rej})
        else:
            pairs.append({"id": f"onpol_{r['id']}", "pair_type": "on_policy_base", "system": r["system"],
                          "prompt": r["prompt"], "chosen": r["target_human"], "rejected": ""})
        if r["id"] in stiff and len(stiff[r["id"]].split()) >= args.min_rejected_words:
            pairs.append({"id": f"stiff_{r['id']}", "pair_type": "stiff_draft_anticopy", "system": r["system"],
                          "prompt": r["prompt"], "chosen": r["target_human"], "rejected": stiff[r["id"]]})

    out = DATASETS / ("dpo_pairs.json" if args.sample else "dpo_pairs.skeleton.json")
    out.write_text(json.dumps({"total_pairs": len(pairs), "by_type": dict(Counter(p["pair_type"] for p in pairs)),
                               "status": "ready" if args.sample else "skeleton: rejected empty until --sample is run",
                               "pairs": pairs}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{'Sampled' if args.sample else 'DRY RUN'}: wrote {len(pairs)} pairs -> {out}; skipped {dict(skipped)}")


if __name__ == "__main__":
    main()
