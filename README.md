# Srinivas-voice LoRA on Tinker (staged, not trained yet)

Goal: a small LoRA that writes outreach (cold emails, follow-ups, X replies/DMs) and X posts in Srinivas's own voice.
Built on `weekend-tinker-starter/` (Timour Kosters, commit 42d9c24). Nothing paid has been run.

## Tinker facts (from the starter README + Tinker docs)
- Sign up / get a key: https://tinker.thinkingmachines.ai/ (Console -> create API key). Product page: https://thinkingmachines.ai/tinker
- Env var: `TINKER_API_KEY` (put it in `weekend-tinker-starter/.env`; copy from `.env.example`). `GEMINI_API_KEY` is only needed by the starter's own step 1, which we skip.
- Base models the starter supports: `thinkingmachines/Inkling-2-Small` (default, rank-32 LoRA), `thinkingmachines/Inkling-2-Mini`,
  `thinkingmachines/Inkling-2-Mini:peft:65536:free` ($0 rate-limited free tier; prepaid accounts still need a positive balance on file), `Qwen/Qwen3.8-27B`.
- Starter's published cost (for ~1,240 essay examples): SFT ~$4, SFT+DPO ~$7-8 on Inkling-2-Small.
- Our set is much smaller (108 train examples, ~23k tokens). Local estimate from rendered token counts, Inkling-2-Small:
  SFT 2 epochs ~$0.07, DPO 1 epoch ~$0.16, base-model sampling for DPO pairs ~$0.03, so well under $1 total. Qwen3.8-27B ~$0.60. Free Mini: $0.

## Data
- Gmail `in:sent` (srinivassivaratri1122): 471 sent messages listed; 147 readable before this run hit its Gmail call cap.
  Of those, 123 were automatic "unsubscribe" messages and 24 were real emails. Quoted thread history inside those 24
  recovered earlier emails Srinivas wrote, giving 33 email texts; 7 duplicates removed -> 26 unique emails.
  The other 324 older sent messages were not read (cap).
- X @SrinivasSi78619: 124 posts/replies fetched (retweets excluded), 31 long posts restored to full text,
  29 bare-link / under-6-word posts dropped, 1 hackathon form template dropped -> 94.
- Total 120 unique samples: 108 train / 12 validation (stratified by source, seed 42).
- Cleaning: quoted replies from other people removed, forwarded headers removed, t.co links expanded, media links removed,
  one Solana wallet address line removed. Leading @mentions removed from replies unless they are the sentence subject.

## Files
- `data/samples_clean.jsonl` - the 120 cleaned samples with source metadata
- `data/my_writing/*.txt` - one file per sample
- `data/sft_train.jsonl`, `data/sft_val.jsonl` - JSONL copies
- `weekend-tinker-starter/datasets/sft_train.json`, `sft_val.json` - starter schema:
  `{"total_examples", "by_task", "examples": [{"id","chunk_id","task_type","system","prompt","target_human","words",...}]}`
- `weekend-tinker-starter/datasets/heldout_eval.json` - validation prompts (+ `reference_human`) for the blind arena
- `weekend-tinker-starter/datasets/dpo_pairs.skeleton.json` - DPO pairs with `chosen` filled, `rejected` empty until sampling
- `scripts/01_collect_clean.py` - rebuilds all of the above from `raw/` (no network)
- `scripts/02_build_dpo_pairs.py` - DPO pairs: chosen = Srinivas's text, rejected = base model output. Dry run by default.

## Prompts
The starter's step 1 uses Gemini to invent prompts, and it drops anything under 120 words, which would throw away
almost all of these short emails and posts. So prompts here are built locally, with no model:
- email: "Write a cold outreach email to someone at <company>. Subject: "<subject>". ..." (kind = cold outreach / follow-up / close-out / reply)
- X: "Write a post on X in your own voice. Topic: <6 keywords from the post>. ..."
The X topic keywords come from the post itself, so they hint at wording. Fine for learning voice; swap in real briefs later if wanted.

## Run once the key exists
```bash
cd /workspace/srinivas-voice-lora
cp weekend-tinker-starter/.env.example weekend-tinker-starter/.env   # then put TINKER_API_KEY=... in it
# 1) DPO pairs: sample base-model "rejected" outputs
.venv/bin/python scripts/02_build_dpo_pairs.py --sample            # add --base-model thinkingmachines/Inkling-2-Mini:peft:65536:free for $0
# 2) Train SFT (stage A) + DPO (stage B)
cd weekend-tinker-starter
../.venv/bin/python scripts/02_train_tinker_sft_dpo.py --base-model thinkingmachines/Inkling-2-Small \
  --run-tag srinivas_voice_v1 --rank 32 --sft-epochs 2 --dpo-epochs 1 --max-usd 2.0
# 3) Blind A/B arena
../.venv/bin/python scripts/03_blind_arena_server.py   # http://127.0.0.1:4291
```
