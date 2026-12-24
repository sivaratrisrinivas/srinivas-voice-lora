#!/usr/bin/env python3
"""Srinivas-voice LoRA v2: Fact-preserving Style Rewriter (Unsloth QLoRA SFT + DPO on Kaggle 2xT4 / Colab).

Why v2 is a style rewriter instead of an open-ended generator:
  v1 generated from 6-word topic prompts and hallucinated metrics, URLs, and @handles,
  and 99/120 outputs truncated mid-sentence.
  v2 takes a fact-grounded (sloppy/verbose/corporate) draft and rewrites it into Srinivas's
  compressed voice while preserving 100% of URLs, numbers, and @handles, inventing 0 new ones,
  and stopping cleanly at EOS (<|im_end|>).

Stages
  0a Build verified verbose/sloppy input drafts from each real Srinivas sample (chosen).
     Uses the base model + strict deterministic verifier (100% URL/number/@handle preservation,
     0 invented URLs/numbers/@handles), with deterministic verbose wrapper fallback.
     Cached locally and in private HF dataset Srini410/srinivas-voice-dataset under v2/cache/.
  0b Sample base-model rewrites (rejected) on those sloppy drafts for DPO. Also cached.
  1  QLoRA SFT (r=16, fp16, assistant responses only, EOS <|im_end|> explicitly included in loss).
  2  TRL DPOTrainer (beta=0.1, 1 epoch, lr=5e-6) on (sloppy_draft -> chosen vs rejected).
  3  Side-by-side base vs LoRA held-out preview (max_new_tokens=320, EOS stop check),
     then push adapter + tokenizer + model card to private Srini410/srinivas-voice-lora.

Kaggle T4 notes: T4 is Turing (sm_75) with no native bf16, so this always trains in fp16
on GPU 0 only (CUDA_VISIBLE_DEVICES=0).

Usage
  python train_unsloth_sft_dpo.py                 # full v2 run on GPU
  python train_unsloth_sft_dpo.py --dry-run       # data + verifier + EOS chat formatting check, no GPU
  python train_unsloth_sft_dpo.py --skip-dpo      # SFT only
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

# Must happen before torch is imported.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BASE_MODEL = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
DATASET_REPO = "Srini410/srinivas-voice-dataset"
ADAPTER_REPO = "Srini410/srinivas-voice-lora"
DATA_PREFIX = "v2"
DATA_FILES = ["sft_train.json", "sft_val.json", "heldout_eval.json"]
MAX_SEQ_LEN = 1280
SEED = 42

SYSTEM_V2 = (
    "You are Srinivas Sivaratri, an AI engineer from Bengaluru who builds LLM tools and the evals that check them. "
    "Rewrite the provided draft into his natural, compressed voice: plain, short, specific sentences, lowercase is fine on X, "
    "no hype, no corporate phrasing, no em dashes. "
    "Preserve 100% of URLs, numbers, dates, names, and @handles from the draft. "
    "Invent 0 new facts, metrics, URLs, or @handles. Stop cleanly when the message is done. "
    "Output ONLY the rewritten message."
)

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
LOCAL_FALLBACKS = [
    Path.cwd() / "data" / "v2",
    HERE.parent / "data" / "v2",
    Path("/workspace/srinivas-voice-lora/data/v2"),
    Path("/kaggle/input/srinivas-voice-dataset/v2"),
]


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- entity extraction & verifier
URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")
HANDLE_RE = re.compile(r"(?<![\w.%+-])@[A-Za-z0-9_]{2,30}\b")
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _clean_url(u: str) -> str:
    return u.rstrip(".,;:!?)'\"")


def extract_urls(text: str) -> set:
    return {_clean_url(u) for u in URL_RE.findall(text or "")}


def extract_handles(text: str) -> set:
    stripped = URL_RE.sub(" ", text or "")
    return {h.lower() for h in HANDLE_RE.findall(stripped)}


def extract_numbers(text: str) -> set:
    stripped = URL_RE.sub(" ", text or "")
    stripped = HANDLE_RE.sub(" ", stripped)
    return {n.replace(",", "") for n in NUM_RE.findall(stripped)}


def verify_sloppy_draft(chosen: str, draft: str) -> tuple[bool, list[str]]:
    """Strict deterministic check: draft keeps 100% of URLs, numbers, @handles and invents 0 new ones."""
    issues = []
    d = (draft or "").strip()
    if not d or len(d.split()) < 6:
        return False, ["empty_or_too_short"]
    if d.lower() == chosen.strip().lower():
        return False, ["identical_to_chosen"]

    c_urls, d_urls = extract_urls(chosen), extract_urls(d)
    if not c_urls.issubset(d_urls):
        issues.append(f"missing_urls:{sorted(c_urls - d_urls)}")
    if d_urls - c_urls:
        issues.append(f"extra_urls:{sorted(d_urls - c_urls)}")

    c_nums, d_nums = extract_numbers(chosen), extract_numbers(d)
    if not c_nums.issubset(d_nums):
        issues.append(f"missing_nums:{sorted(c_nums - d_nums)}")
    if d_nums - c_nums:
        issues.append(f"extra_nums:{sorted(d_nums - c_nums)}")

    c_h, d_h = extract_handles(chosen), extract_handles(d)
    if not c_h.issubset(d_h):
        issues.append(f"missing_handles:{sorted(c_h - d_h)}")
    if d_h - c_h:
        issues.append(f"extra_handles:{sorted(d_h - c_h)}")

    return len(issues) == 0, issues


def deterministic_sloppy_wrapper(chosen: str, task_type: str) -> str:
    """Guaranteed fact-preserving verbose/corporate wrapper fallback (0 invented URLs/numbers/handles)."""
    body = chosen.strip()
    if task_type in ("cold_outreach", "follow_up", "close_out"):
        return (
            "I hope this email finds you well. I am writing to thoughtfully reach out and share the following update "
            "with your team, as I believe it could create seamless alignment and meaningful value:\n\n"
            f"{body}\n\n"
            "Furthermore, I would be truly thrilled to circle back and touch base at your earliest convenience. "
            "Thank you so much for your valuable time and consideration."
        )
    if task_type == "x_reply":
        return (
            "Great question — I wanted to chime in and share a quick, thoughtful perspective on this ever-evolving topic. "
            f"Specifically: {body} "
            "Truly excited to foster a deeper conversation around this!"
        )
    return (
        "Excited to share a pivotal update on something I have been passionately working on in today's fast-paced landscape — "
        f"{body} "
        "It's a true testament to what's possible when you delve deeply into real-world problems!"
    )


def format_rewrite_prompt(draft: str, task_type: str) -> str:
    return (
        f"Task: {task_type}\n"
        "Rewrite the draft below into Srinivas's voice. "
        "Keep every URL, number, date, name, and @handle exactly as written. Invent nothing new.\n\n"
        f"DRAFT:\n{draft.strip()}"
    )


def messages_for(system: str, prompt: str, answer=None) -> list:
    msgs = [{"role": "system", "content": system or SYSTEM_V2}, {"role": "user", "content": prompt}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def render_sft_text(tok, system: str, prompt: str, answer: str) -> str:
    """Render chat template and guarantee EOS (<|im_end|>) is present at the end of the assistant turn."""
    text = tok.apply_chat_template(messages_for(system, prompt, answer), tokenize=False, add_generation_prompt=False)
    eos = tok.eos_token or "<|im_end|>"
    if not text.rstrip().endswith(eos):
        text = text.rstrip() + eos
    return text


# ---------------------------------------------------------------- token + data
def get_hf_token():
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
        tok = UserSecretsClient().get_secret("HF_TOKEN")
        if tok:
            os.environ["HF_TOKEN"] = tok.strip()
            return tok.strip()
    except Exception:
        pass
    try:
        from google.colab import userdata  # type: ignore
        tok = userdata.get("HF_TOKEN")
        if tok:
            os.environ["HF_TOKEN"] = tok.strip()
            return tok.strip()
    except Exception:
        pass
    return None


def work_dir() -> Path:
    for p in ("/kaggle/working", "/content"):
        if Path(p).is_dir():
            return Path(p) / "srinivas_voice_v2"
    return HERE.parent / "runs" / "unsloth_v2"


def load_datasets(token, local_dir) -> dict:
    found = {}
    if not local_dir and token:
        try:
            from huggingface_hub import hf_hub_download
            for f in DATA_FILES:
                found[f] = Path(hf_hub_download(DATASET_REPO, f"{DATA_PREFIX}/{f}", repo_type="dataset", token=token))
            log(f"Loaded v2 dataset from private HF repo {DATASET_REPO}/{DATA_PREFIX}")
        except Exception as e:
            log(f"[warn] HF dataset download failed ({type(e).__name__}: {str(e)[:160]}). Trying local files.")
            found = {}
    if len(found) < len(DATA_FILES):
        cands = ([Path(local_dir)] if local_dir else []) + LOCAL_FALLBACKS
        for c in cands:
            if all((c / f).exists() for f in DATA_FILES):
                found = {f: c / f for f in DATA_FILES}
                log(f"Loaded v2 dataset from local folder {c}")
                break
    if len(found) < len(DATA_FILES):
        raise SystemExit("v2 dataset not found. Add HF_TOKEN or pass --local-data DIR.")
    return {f: json.loads(p.read_text(encoding="utf-8")) for f, p in found.items()}


def check_data(data: dict):
    train = data["sft_train.json"]["examples"]
    val = data["sft_val.json"]["examples"]
    held = data["heldout_eval.json"]["prompts"]
    for name, rows, keys in [
        ("sft_train", train, ("id", "task_type", "target_human")),
        ("sft_val", val, ("id", "task_type", "target_human")),
        ("heldout", held, ("id", "task_type", "reference_human")),
    ]:
        for k in keys:
            bad = [r.get("id") for r in rows if not str(r.get(k, "")).strip()]
            if bad:
                raise SystemExit(f"{name}: missing '{k}' in {bad[:5]}")
    ids = [r["id"] for r in train]
    assert len(ids) == len(set(ids)), "duplicate ids in sft_train"
    overlap = set(ids) & {r["id"] for r in val}
    assert not overlap, f"train/val overlap: {overlap}"
    return train, val, held


def build_dpo_rows(train: list, sloppy_cache: dict, rej_cache: dict) -> list:
    rows = []
    for r in train:
        rid = r["id"]
        draft = (sloppy_cache.get(rid) or "").strip()
        rej = (rej_cache.get(rid) or "").strip()
        chosen = r["target_human"].strip()
        if not draft or not rej or len(rej.split()) < 3 or rej == chosen:
            continue
        prompt = format_rewrite_prompt(draft, r["task_type"])
        rows.append({
            "prompt": [{"role": "system", "content": r.get("system", SYSTEM_V2)}, {"role": "user", "content": prompt}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rej}],
        })
    return rows


# ---------------------------------------------------------------- dry run
def dry_run(data: dict, out: Path) -> None:
    train, val, held = check_data(data)
    log(f"v2 sft_train={len(train)} sft_val={len(val)} heldout={len(held)} total={len(train) + len(val)}")
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        src = BASE_MODEL
    except Exception:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
        src = "Qwen/Qwen2.5-7B-Instruct"

    # Verify deterministic fallback wrapper passes strict entity verifier on 100% of samples
    ok_wrap = 0
    lens = []
    eos_ok = 0
    eos_id = tok.eos_token_id
    for r in train + val:
        wrap = deterministic_sloppy_wrapper(r["target_human"], r["task_type"])
        ok, issues = verify_sloppy_draft(r["target_human"], wrap)
        assert ok, f"wrapper failed verifier on {r['id']}: {issues}"
        ok_wrap += 1
        prompt = format_rewrite_prompt(wrap, r["task_type"])
        text = render_sft_text(tok, r.get("system", SYSTEM_V2), prompt, r["target_human"])
        ids = tok(text, add_special_tokens=False)["input_ids"]
        lens.append(len(ids))
        # Verify assistant turn ends with EOS token
        assert "<|im_start|>assistant\n" in text
        tail = ids[-3:]
        if eos_id in tail:
            eos_ok += 1

    lens.sort()
    log(f"deterministic wrapper verifier: {ok_wrap}/{len(train)+len(val)} passed (100%)")
    log(f"EOS (<|im_end|>, id={eos_id}) present in assistant tail: {eos_ok}/{len(train)+len(val)}")
    assert eos_ok == len(train) + len(val), "EOS missing from formatted samples"
    log(f"chat template ({src}): tokens min={lens[0]} median={lens[len(lens)//2]} max={lens[-1]} (max_seq_len={MAX_SEQ_LEN})")
    assert lens[-1] <= MAX_SEQ_LEN, f"sample length {lens[-1]} exceeds MAX_SEQ_LEN={MAX_SEQ_LEN}"

    # Verify DPO row construction
    fake_sloppy = {r["id"]: deterministic_sloppy_wrapper(r["target_human"], r["task_type"]) for r in train}
    fake_rej = {r["id"]: "Certainly! Here is a polished version: " + r["target_human"] for r in train}
    dpo_rows = build_dpo_rows(train, fake_sloppy, fake_rej)
    log(f"DPO rows buildable={len(dpo_rows)}/{len(train)}; keys={sorted(dpo_rows[0].keys())}")
    out.mkdir(parents=True, exist_ok=True)
    log("v2 Dry run OK")


# ---------------------------------------------------------------- GPU stages
def load_base():
    from unsloth import FastLanguageModel
    import torch
    model, tok = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LEN,
        dtype=torch.float16,  # T4 sm_75 has no native bf16
        load_in_4bit=True,
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def free_gpu():
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def generate(model, tok, system: str, prompt: str, max_new_tokens=320, temperature=0.7, seed=None) -> tuple[str, bool]:
    """Generate and return (text, stopped_at_eos)."""
    import torch
    if seed is not None:
        torch.manual_seed(seed)
    text = tok.apply_chat_template(messages_for(system, prompt), tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            top_p=0.95,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    stopped_eos = len(gen_ids) < max_new_tokens or (len(gen_ids) > 0 and int(gen_ids[-1]) == tok.eos_token_id)
    return tok.decode(gen_ids, skip_special_tokens=True).strip(), stopped_eos


def _load_or_pull_cache(cache_path: Path, repo_subpath: str, token) -> dict:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    if token:
        try:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(DATASET_REPO, repo_subpath, repo_type="dataset", token=token)
            data = json.loads(Path(p).read_text(encoding="utf-8"))
            cache_path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
            log(f"Recovered cache {repo_subpath} ({len(data)} entries)")
            return data
        except Exception:
            pass
    return {}


def _push_cache(cache_path: Path, repo_subpath: str, token, msg: str):
    if token and cache_path.exists():
        try:
            from huggingface_hub import HfApi
            HfApi(token=token).upload_file(
                path_or_fileobj=str(cache_path), path_in_repo=repo_subpath,
                repo_id=DATASET_REPO, repo_type="dataset", commit_message=msg,
            )
        except Exception as e:
            log(f"[warn] could not upload {repo_subpath}: {type(e).__name__}")


def stage0_build_sloppy_and_rejections(train: list, val: list, out_dir: Path, token, skip_dpo: bool):
    sloppy_path = out_dir / "v2_sloppy_drafts.json"
    rej_path = out_dir / "v2_base_rejections.json"
    sloppy = _load_or_pull_cache(sloppy_path, "v2/cache/sloppy_drafts.json", token)
    rej = _load_or_pull_cache(rej_path, "v2/cache/base_rejections.json", token)

    all_rows = train + val
    todo_sloppy = [r for r in all_rows if r["id"] not in sloppy]
    todo_rej = [] if skip_dpo else [r for r in train if r["id"] not in rej]

    if todo_sloppy or todo_rej:
        from unsloth import FastLanguageModel
        model, tok = load_base()
        FastLanguageModel.for_inference(model)

        expand_sys = (
            "Rewrite the short message below into a stiff, overly formal, wordy corporate/AI-sounding draft "
            "(2x longer, smooth transitions, generic filler). "
            "CRITICAL: Keep EVERY URL, number, date, name, and @handle verbatim. Do NOT add any new URL, number, or @handle. "
            "Output ONLY the expanded draft."
        )
        n_llm_ok, n_fallback = 0, 0
        if todo_sloppy:
            log(f"Stage 0a: generating {len(todo_sloppy)} verified sloppy drafts ({len(sloppy)} cached)")
            for i, r in enumerate(todo_sloppy, 1):
                chosen = r["target_human"]
                accepted = None
                for attempt in range(2):
                    cand, _ = generate(
                        model, tok, expand_sys,
                        f"Task: {r['task_type']}\n\nMESSAGE:\n{chosen}",
                        max_new_tokens=min(420, max(120, int(r.get("words", 50) * 3.0))),
                        temperature=0.75 + 0.1 * attempt,
                        seed=SEED + i * 10 + attempt,
                    )
                    ok, _ = verify_sloppy_draft(chosen, cand)
                    if ok:
                        accepted = cand
                        n_llm_ok += 1
                        break
                if accepted is None:
                    accepted = deterministic_sloppy_wrapper(chosen, r["task_type"])
                    n_fallback += 1
                sloppy[r["id"]] = accepted
                sloppy_path.write_text(json.dumps(sloppy, indent=1, ensure_ascii=False), encoding="utf-8")
                if i % 15 == 0 or i == len(todo_sloppy):
                    log(f"  sloppy drafts {i}/{len(todo_sloppy)} (llm_verified={n_llm_ok}, fallback={n_fallback})")
            _push_cache(sloppy_path, "v2/cache/sloppy_drafts.json", token, "Cache v2 verified sloppy drafts")

        if not skip_dpo:
            todo_rej = [r for r in train if r["id"] not in rej]
            if todo_rej:
                log(f"Stage 0b: sampling {len(todo_rej)} base-model rewrites for DPO ({len(rej)} cached)")
                for i, r in enumerate(todo_rej, 1):
                    prompt = format_rewrite_prompt(sloppy[r["id"]], r["task_type"])
                    cand, _ = generate(
                        model, tok, r.get("system", SYSTEM_V2), prompt,
                        max_new_tokens=min(360, max(100, int(r.get("words", 50) * 2.2))),
                        temperature=0.8, seed=SEED + 1000 + i,
                    )
                    rej[r["id"]] = cand
                    rej_path.write_text(json.dumps(rej, indent=1, ensure_ascii=False), encoding="utf-8")
                    if i % 15 == 0 or i == len(todo_rej):
                        log(f"  base rejections {i}/{len(todo_rej)}")
                _push_cache(rej_path, "v2/cache/base_rejections.json", token, "Cache v2 base-model DPO rejections")

        del model
        free_gpu()
    else:
        log(f"Stage 0: all sloppy drafts ({len(sloppy)}) and rejections ({len(rej)}) cached")

    return sloppy, rej


def stage1_sft(train: list, val: list, sloppy: dict, out_dir: Path, epochs: float, rank: int):
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    model, tok = load_base()
    model = FastLanguageModel.get_peft_model(
        model, r=rank, lora_alpha=rank, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=SEED,
    )

    def fmt(rows):
        items = []
        for r in rows:
            prompt = format_rewrite_prompt(sloppy[r["id"]], r["task_type"])
            items.append({"text": render_sft_text(tok, r.get("system", SYSTEM_V2), prompt, r["target_human"])})
        return Dataset.from_list(items)

    cfg = SFTConfig(
        output_dir=str(out_dir / "sft_ckpt"),
        dataset_text_field="text",
        max_length=MAX_SEQ_LEN,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=epochs,
        learning_rate=2e-4,
        warmup_steps=6,
        lr_scheduler_type="linear",
        optim="adamw_8bit",
        weight_decay=0.01,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",
        fp16=True, bf16=False,
        seed=SEED, report_to="none",
    )
    trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=fmt(train), eval_dataset=fmt(val), args=cfg)
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")

    # Sanity-check that EOS (<|im_end|>) is NOT masked (-100) in the assistant labels
    sample_batch = next(iter(trainer.get_train_dataloader()))
    labels = sample_batch["labels"][0].tolist()
    eos_in_labels = tok.eos_token_id in labels
    log(f"EOS token (id={tok.eos_token_id}) active in SFT assistant loss: {eos_in_labels}")
    if not eos_in_labels:
        raise RuntimeError("EOS token was masked out of SFT labels — aborting to prevent v1 truncation bug.")

    stats = trainer.train()
    ev = trainer.evaluate()
    log(f"Stage 1 SFT done: train_loss={stats.training_loss:.4f} val_loss={ev.get('eval_loss')}")
    model.save_pretrained(str(out_dir / "sft_adapter"))
    tok.save_pretrained(str(out_dir / "sft_adapter"))
    del trainer
    free_gpu()
    return model, tok, {"sft_train_loss": stats.training_loss, "sft_val_loss": ev.get("eval_loss"), "eos_in_loss": eos_in_labels}


def stage2_dpo(model, tok, dpo_rows: list, out_dir: Path):
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer
    from unsloth import FastLanguageModel

    FastLanguageModel.for_training(model)
    kwargs = dict(
        output_dir=str(out_dir / "dpo_ckpt"),
        beta=0.1,
        num_train_epochs=1,
        learning_rate=5e-6,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        max_length=MAX_SEQ_LEN,
        max_prompt_length=640,
        warmup_steps=4,
        lr_scheduler_type="linear",
        optim="adamw_8bit",
        logging_steps=5,
        save_strategy="no",
        fp16=True, bf16=False,
        gradient_checkpointing=True,
        seed=SEED, report_to="none",
    )
    try:
        cfg = DPOConfig(**kwargs)
    except TypeError:
        kwargs.pop("max_prompt_length")
        cfg = DPOConfig(**kwargs)
    trainer = DPOTrainer(model=model, ref_model=None, processing_class=tok, train_dataset=Dataset.from_list(dpo_rows), args=cfg)
    stats = trainer.train()
    log(f"Stage 2 DPO done on {len(dpo_rows)} pairs: train_loss={stats.training_loss:.4f}")
    del trainer
    free_gpu()
    return {"dpo_train_loss": stats.training_loss, "dpo_pairs": len(dpo_rows)}


def stage3_preview_and_push(model, tok, held: list, sloppy: dict, out_dir: Path, metrics: dict, token, push: bool):
    from unsloth import FastLanguageModel
    FastLanguageModel.for_inference(model)
    preview = []
    eos_stops = 0
    for h in held:
        sid = h.get("source_id") or h["id"].removeprefix("heldout_")
        draft = sloppy.get(sid) or deterministic_sloppy_wrapper(h["reference_human"], h["task_type"])
        prompt = format_rewrite_prompt(draft, h["task_type"])
        lora, lora_eos = generate(model, tok, SYSTEM_V2, prompt, max_new_tokens=320, temperature=0.7, seed=SEED)
        if lora_eos:
            eos_stops += 1
        with model.disable_adapter():
            base, base_eos = generate(model, tok, SYSTEM_V2, prompt, max_new_tokens=320, temperature=0.7, seed=SEED)
        preview.append({
            "id": h["id"], "task_type": h["task_type"], "sloppy_draft": draft,
            "reference_human": h["reference_human"],
            "base": base, "base_stopped_eos": base_eos,
            "lora": lora, "lora_stopped_eos": lora_eos,
        })
    metrics["heldout_eos_stop_rate"] = round(eos_stops / max(1, len(held)), 4)
    log(f"Stage 3 held-out EOS stop rate: {eos_stops}/{len(held)} ({metrics['heldout_eos_stop_rate']:.1%})")
    for p in preview[:4]:
        log(f"\n=== {p['id']} ({p['task_type']}, eos={p['lora_stopped_eos']}) ===\n--- HUMAN ---\n{p['reference_human']}\n--- LORA ---\n{p['lora']}")

    (out_dir / "heldout_preview_v2.json").write_text(json.dumps(preview, indent=1, ensure_ascii=False), encoding="utf-8")

    final = out_dir / "final_adapter"
    model.save_pretrained(str(final))
    tok.save_pretrained(str(final))
    card = f"""---
base_model: {BASE_MODEL}
library_name: peft
license: apache-2.0
tags: [unsloth, qlora, sft, dpo, voice, style-rewriter, v2]
---
# Srinivas voice LoRA v2: Fact-preserving Style Rewriter (private)

QLoRA adapter for {BASE_MODEL} that rewrites fact-grounded drafts into Srinivas Sivaratri's compressed voice
while preserving 100% of URLs, numbers, and @handles and stopping cleanly at EOS.

- Data: {metrics.get('n_train')} train + {metrics.get('n_val')} val curated samples (76 Gmail emails + 94 X posts/replies), private dataset {DATASET_REPO}/v2.
- Stage 0: Verified sloppy input drafts + base-model rewrites for DPO.
- Stage 1: SFT, LoRA r={metrics.get('rank')}, fp16, assistant responses only with EOS (<|im_end|>) active in loss.
- Stage 2: DPO, beta 0.1, 1 epoch, lr 5e-6.
- Metrics: {json.dumps(metrics)}
- Use the v2 system prompt (see system_prompt.txt).
"""
    (final / "README.md").write_text(card, encoding="utf-8")
    (final / "system_prompt.txt").write_text(SYSTEM_V2, encoding="utf-8")
    (final / "training_metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")

    if not push:
        log(f"--no-push set; adapter saved at {final}")
        return
    if not token:
        raise SystemExit("No HF_TOKEN found; adapter saved locally at " + str(final))
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(ADAPTER_REPO, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(final), repo_id=ADAPTER_REPO, repo_type="model", commit_message="Srinivas voice LoRA v2: fact-preserving style rewriter (SFT + DPO)")
    api.upload_file(
        path_or_fileobj=str(out_dir / "heldout_preview_v2.json"), path_in_repo="heldout_preview_v2.json",
        repo_id=ADAPTER_REPO, repo_type="model", commit_message="v2 held-out base vs LoRA preview",
    )
    if not api.repo_info(ADAPTER_REPO).private:
        raise SystemExit(f"WARNING: {ADAPTER_REPO} is not private!")
    log(f"Pushed v2 adapter to private repo https://huggingface.co/{ADAPTER_REPO}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="check v2 data loading, verifier, EOS formatting and DPO rows; no GPU")
    ap.add_argument("--local-data", default=None, help="local v2 dataset folder (skip HF download)")
    ap.add_argument("--skip-dpo", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--sft-epochs", type=float, default=3.0)
    ap.add_argument("--rank", type=int, default=16)
    args = ap.parse_args()

    random.seed(SEED)
    token = get_hf_token()
    log("HF token found" if token else "No HF token found (local fallback only, no push)")
    out = work_dir()
    out.mkdir(parents=True, exist_ok=True)
    data = load_datasets(token, args.local_data)

    if args.dry_run:
        dry_run(data, out)
        return

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("No GPU. On Kaggle: Settings > Accelerator > GPU T4 x2, and Internet on.")
    cap = torch.cuda.get_device_capability(0)
    log(f"GPU: {torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]} visible_gpus={torch.cuda.device_count()} (fp16)")

    train, val, held = check_data(data)
    metrics = {"version": "v2-style-rewriter", "base_model": BASE_MODEL, "rank": args.rank,
               "sft_epochs": args.sft_epochs, "n_train": len(train), "n_val": len(val)}

    sloppy, rej = stage0_build_sloppy_and_rejections(train, val, out, token, args.skip_dpo)
    model, tok, m1 = stage1_sft(train, val, sloppy, out, args.sft_epochs, args.rank)
    metrics.update(m1)

    if not args.skip_dpo:
        dpo_rows = build_dpo_rows(train, sloppy, rej)
        if len(dpo_rows) >= 10:
            metrics.update(stage2_dpo(model, tok, dpo_rows, out))
        else:
            log(f"[warn] only {len(dpo_rows)} DPO pairs; skipping DPO")

    stage3_preview_and_push(model, tok, held, sloppy, out, metrics, token, push=not args.no_push)
    log("All done.")


if __name__ == "__main__":
    main()
