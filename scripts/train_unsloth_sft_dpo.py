#!/usr/bin/env python3
"""Srinivas-voice LoRA: Unsloth QLoRA SFT + DPO on Kaggle 2xT4 or Colab, then push to a private HF repo.

Stages
  0  Sample "rejected" answers from the un-finetuned base model on the 100 training prompts.
     chosen = Srinivas's real writing, rejected = generic base-model output. Cached, so retries skip it.
  1  QLoRA SFT on the 100 training samples (assistant responses only).
  2  DPO with TRL DPOTrainer on the real chosen/rejected pairs (beta 0.1, 1 epoch, lr 5e-6).
  3  Side-by-side base vs LoRA generations on heldout_eval.json, then push the adapter + tokenizer
     + model card to the private HF model repo.

Kaggle T4 notes: T4 is Turing (sm_75) with no native bf16, so this always trains in fp16.
Only GPU 0 is used (CUDA_VISIBLE_DEVICES=0), which avoids Unsloth DataParallel issues on 2xT4.

Token: read from HF_TOKEN env var, then Kaggle Secrets (HF_TOKEN), then Colab Secrets (HF_TOKEN).
The token is never printed or written to disk.

Usage
  python train_unsloth_sft_dpo.py                 # full run
  python train_unsloth_sft_dpo.py --dry-run       # data loading + formatting + DPO pair checks, no GPU
  python train_unsloth_sft_dpo.py --skip-dpo      # SFT only
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

# Must happen before torch is imported.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BASE_MODEL = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
DATASET_REPO = "Srini410/srinivas-voice-dataset"
ADAPTER_REPO = "Srini410/srinivas-voice-lora"
DATA_FILES = ["sft_train.json", "sft_val.json", "dpo_pairs.skeleton.json", "heldout_eval.json"]
MAX_SEQ_LEN = 1024
SEED = 42

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
LOCAL_FALLBACKS = [
    Path.cwd() / "datasets",
    HERE.parent / "weekend-tinker-starter" / "datasets",
    Path("/workspace/srinivas-voice-lora/weekend-tinker-starter/datasets"),
    Path("/kaggle/input/srinivas-voice-dataset"),
]


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- token + data
def get_hf_token():
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    try:  # Kaggle
        from kaggle_secrets import UserSecretsClient  # type: ignore
        tok = UserSecretsClient().get_secret("HF_TOKEN")
        if tok:
            os.environ["HF_TOKEN"] = tok.strip()
            return tok.strip()
    except Exception:
        pass
    try:  # Colab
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
            return Path(p) / "srinivas_voice"
    return HERE.parent / "runs" / "unsloth"


def load_datasets(token, local_dir) -> dict:
    """Pull the dataset files from the private HF dataset repo; fall back to local copies."""
    found = {}
    if not local_dir and token:
        try:
            from huggingface_hub import hf_hub_download
            for f in DATA_FILES:
                found[f] = Path(hf_hub_download(DATASET_REPO, f, repo_type="dataset", token=token))
            log(f"Loaded dataset from private HF repo {DATASET_REPO}")
        except Exception as e:
            log(f"[warn] HF dataset download failed ({type(e).__name__}: {str(e)[:160]}). Trying local files.")
            found = {}
    if len(found) < len(DATA_FILES):
        cands = ([Path(local_dir)] if local_dir else []) + LOCAL_FALLBACKS
        for c in cands:
            if all((c / f).exists() for f in DATA_FILES):
                found = {f: c / f for f in DATA_FILES}
                log(f"Loaded dataset from local folder {c}")
                break
    if len(found) < len(DATA_FILES):
        raise SystemExit("Dataset not found. Add HF_TOKEN (read access to the private dataset) or pass --local-data DIR.")
    return {f: json.loads(p.read_text(encoding="utf-8")) for f, p in found.items()}


def messages_for(system: str, prompt: str, answer=None) -> list:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def check_data(data: dict):
    train = data["sft_train.json"]["examples"]
    val = data["sft_val.json"]["examples"]
    skel = data["dpo_pairs.skeleton.json"]["pairs"]
    held = data["heldout_eval.json"]["prompts"]
    for name, rows, keys in [
        ("sft_train", train, ("id", "system", "prompt", "target_human")),
        ("sft_val", val, ("id", "system", "prompt", "target_human")),
        ("dpo_skeleton", skel, ("id", "system", "prompt", "chosen")),
        ("heldout", held, ("id", "prompt")),
    ]:
        for k in keys:
            bad = [r.get("id") for r in rows if not str(r.get(k, "")).strip()]
            if bad:
                raise SystemExit(f"{name}: missing '{k}' in {bad[:5]}")
    ids = [r["id"] for r in train]
    assert len(ids) == len(set(ids)), "duplicate ids in sft_train"
    overlap = set(ids) & {r["id"] for r in val}
    assert not overlap, f"train/val overlap: {overlap}"
    return train, val, skel, held


def build_dpo_rows(skeleton: list, cache: dict) -> list:
    """TRL conversational DPO format: prompt = [system, user], chosen/rejected = [assistant]."""
    rows = []
    for p in skeleton:
        sid = p["id"].removeprefix("onpol_")
        rej = (p.get("rejected") or cache.get(sid) or "").strip()
        chosen = p["chosen"].strip()
        if not rej or len(rej.split()) < 3 or rej == chosen:
            continue
        rows.append({
            "prompt": [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["prompt"]}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rej}],
        })
    return rows


# ---------------------------------------------------------------- dry run
def dry_run(data: dict, out: Path) -> None:
    train, val, skel, held = check_data(data)
    log(f"sft_train={len(train)} sft_val={len(val)} dpo_skeleton={len(skel)} heldout={len(held)} total={len(train) + len(val)}")
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        src = BASE_MODEL
    except Exception as e:
        log(f"[warn] could not load {BASE_MODEL} tokenizer ({type(e).__name__}); using Qwen/Qwen2.5-7B-Instruct")
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
        src = "Qwen/Qwen2.5-7B-Instruct"
    lens = []
    for r in train + val:
        text = tok.apply_chat_template(messages_for(r["system"], r["prompt"], r["target_human"]), tokenize=False)
        lens.append(len(tok(text, add_special_tokens=False)["input_ids"]))
        assert "<|im_start|>assistant" in text and r["target_human"].strip()[:20] in text
    lens.sort()
    log(f"chat template from {src}: tokens per full sample min={lens[0]} median={lens[len(lens)//2]} max={lens[-1]} (max_seq_len={MAX_SEQ_LEN})")
    assert lens[-1] <= MAX_SEQ_LEN, "a sample is longer than MAX_SEQ_LEN"
    sample = tok.apply_chat_template(messages_for(train[0]["system"], train[0]["prompt"], train[0]["target_human"]), tokenize=False)
    log("--- formatted example ---\n" + sample + "\n-------------------------")
    fake_cache = {r["id"]: "Certainly! Here is a polished version of your message." for r in train}
    pairs = build_dpo_rows(skel, fake_cache)
    log(f"DPO rows buildable={len(pairs)} / skeleton={len(skel)}; keys={sorted(pairs[0].keys())}")
    log(f"DPO rows with no sampled rejections={len(build_dpo_rows(skel, {}))} (expected 0)")
    prefilled = sum(1 for p in skel if (p.get("rejected") or "").strip())
    log(f"skeleton pairs with rejected already filled={prefilled}")
    out.mkdir(parents=True, exist_ok=True)
    log("Dry run OK")


# ---------------------------------------------------------------- GPU stages
def load_base():
    from unsloth import FastLanguageModel  # import first so Unsloth patches transformers/trl
    import torch
    model, tok = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LEN,
        dtype=torch.float16,  # T4 has no bf16
        load_in_4bit=True,
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def generate(model, tok, system: str, prompt: str, max_new_tokens=400, temperature=0.8, seed=None) -> str:
    import torch
    if seed is not None:
        torch.manual_seed(seed)
    text = tok.apply_chat_template(messages_for(system, prompt), tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
            temperature=max(temperature, 1e-5), top_p=0.95, pad_token_id=tok.pad_token_id,
        )
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def free_gpu():
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def stage0_sample_rejected(train, skeleton, cache_path: Path, token) -> dict:
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    if not cache and token:  # recover a cache saved to the private dataset repo by an earlier run
        try:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(DATASET_REPO, "cache/" + cache_path.name, repo_type="dataset", token=token)
            cache = json.loads(Path(p).read_text(encoding="utf-8"))
            log(f"Recovered rejection cache from {DATASET_REPO}")
        except Exception:
            pass
    todo = [r for r in train if r["id"] not in cache]
    if todo:
        from unsloth import FastLanguageModel
        log(f"Stage 0: sampling {len(todo)} base-model rejections ({len(cache)} cached)")
        model, tok = load_base()
        FastLanguageModel.for_inference(model)
        for i, r in enumerate(todo, 1):
            budget = min(450, max(60, int(r.get("words", 40) * 2.2)))
            cache[r["id"]] = generate(model, tok, r["system"], r["prompt"], max_new_tokens=budget, temperature=0.8, seed=SEED + i)
            cache_path.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
            if i % 10 == 0 or i == len(todo):
                log(f"  sampled {i}/{len(todo)}")
        del model
        free_gpu()
    else:
        log(f"Stage 0: all {len(cache)} rejections cached, skipping sampling")
    if token:
        try:
            from huggingface_hub import HfApi
            HfApi(token=token).upload_file(
                path_or_fileobj=str(cache_path), path_in_repo="cache/" + cache_path.name,
                repo_id=DATASET_REPO, repo_type="dataset", commit_message="Cache base-model DPO rejections")
        except Exception as e:
            log(f"[warn] could not upload rejection cache: {type(e).__name__}")
    log(f"Stage 0: {len(build_dpo_rows(skeleton, cache))} usable DPO pairs")
    return cache


def stage1_sft(train, val, out_dir: Path, epochs: float, rank: int):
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
        return Dataset.from_list([
            {"text": tok.apply_chat_template(messages_for(r["system"], r["prompt"], r["target_human"]), tokenize=False)}
            for r in rows
        ])

    cfg = SFTConfig(
        output_dir=str(out_dir / "sft_ckpt"),
        dataset_text_field="text",
        max_length=MAX_SEQ_LEN,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=epochs,
        learning_rate=2e-4,
        warmup_steps=5,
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
    stats = trainer.train()
    ev = trainer.evaluate()
    log(f"Stage 1 SFT done: train_loss={stats.training_loss:.4f} val_loss={ev.get('eval_loss')}")
    model.save_pretrained(str(out_dir / "sft_adapter"))
    tok.save_pretrained(str(out_dir / "sft_adapter"))
    del trainer
    free_gpu()
    return model, tok, {"sft_train_loss": stats.training_loss, "sft_val_loss": ev.get("eval_loss")}


def stage2_dpo(model, tok, dpo_rows, out_dir: Path):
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
        max_prompt_length=512,
        warmup_steps=3,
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
    except TypeError:  # newer TRL versions dropped max_prompt_length
        kwargs.pop("max_prompt_length")
        cfg = DPOConfig(**kwargs)
    trainer = DPOTrainer(model=model, ref_model=None, processing_class=tok, train_dataset=Dataset.from_list(dpo_rows), args=cfg)
    stats = trainer.train()
    log(f"Stage 2 DPO done on {len(dpo_rows)} pairs: train_loss={stats.training_loss:.4f}")
    del trainer
    free_gpu()
    return {"dpo_train_loss": stats.training_loss, "dpo_pairs": len(dpo_rows)}


def stage3_preview_and_push(model, tok, held, train, out_dir: Path, metrics: dict, token, push: bool):
    from unsloth import FastLanguageModel
    FastLanguageModel.for_inference(model)
    system = train[0]["system"]
    preview = []
    for h in held:
        lora = generate(model, tok, system, h["prompt"], temperature=0.7, seed=SEED)
        with model.disable_adapter():
            base = generate(model, tok, system, h["prompt"], temperature=0.7, seed=SEED)
        preview.append({"id": h["id"], "prompt": h["prompt"], "reference_human": h.get("reference_human", ""), "base": base, "lora": lora})
        log(f"\n=== {h['id']} ===\nPROMPT: {h['prompt']}\n--- HUMAN ---\n{h.get('reference_human', '')}\n--- BASE ---\n{base}\n--- LORA ---\n{lora}")
    (out_dir / "heldout_preview.json").write_text(json.dumps(preview, indent=1, ensure_ascii=False), encoding="utf-8")

    final = out_dir / "final_adapter"
    model.save_pretrained(str(final))
    tok.save_pretrained(str(final))
    card = f"""---
base_model: {BASE_MODEL}
library_name: peft
license: apache-2.0
tags: [unsloth, qlora, sft, dpo, voice]
---
# Srinivas voice LoRA (private)

QLoRA adapter for {BASE_MODEL} that writes outreach emails and X posts/replies in Srinivas Sivaratri's voice.

- Data: 100 training + 11 validation samples of his real writing (17 sent emails, 94 X posts/replies), private dataset {DATASET_REPO}.
- Stage 1: SFT, LoRA r={metrics.get('rank')}, fp16, assistant responses only.
- Stage 2: DPO, beta 0.1, 1 epoch, lr 5e-6. chosen = his real text, rejected = un-finetuned base model output on the same prompt.
- Metrics: {json.dumps(metrics)}
- Use the same system prompt as training (see system_prompt.txt).
"""
    (final / "README.md").write_text(card, encoding="utf-8")
    (final / "system_prompt.txt").write_text(system, encoding="utf-8")
    (final / "training_metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    if not push:
        log(f"--no-push set; adapter saved at {final}")
        return
    if not token:
        raise SystemExit("No HF_TOKEN found; adapter saved locally at " + str(final))
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(ADAPTER_REPO, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(final), repo_id=ADAPTER_REPO, repo_type="model", commit_message="Srinivas voice LoRA: SFT + DPO")
    api.upload_file(path_or_fileobj=str(out_dir / "heldout_preview.json"), path_in_repo="heldout_preview.json",
                    repo_id=ADAPTER_REPO, repo_type="model", commit_message="Held-out base vs LoRA preview")
    if not api.repo_info(ADAPTER_REPO).private:
        raise SystemExit(f"WARNING: {ADAPTER_REPO} is not private. Make it private in repo settings.")
    log(f"Pushed adapter to private repo https://huggingface.co/{ADAPTER_REPO}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="check data loading, chat formatting and DPO rows; no GPU, no training")
    ap.add_argument("--local-data", default=None, help="folder with the dataset JSON files (skip HF download)")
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
    log(f"GPU: {torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]} visible_gpus={torch.cuda.device_count()} (training in fp16)")

    train, val, skel, held = check_data(data)
    metrics = {"base_model": BASE_MODEL, "rank": args.rank, "sft_epochs": args.sft_epochs, "n_train": len(train), "n_val": len(val)}

    cache = {}
    if not args.skip_dpo:
        cache = stage0_sample_rejected(train, skel, out / f"base_rejections_{BASE_MODEL.split('/')[-1]}.json", token)

    model, tok, m1 = stage1_sft(train, val, out, args.sft_epochs, args.rank)
    metrics.update(m1)

    if not args.skip_dpo:
        rows = build_dpo_rows(skel, cache)
        if len(rows) >= 10:
            metrics.update(stage2_dpo(model, tok, rows, out))
        else:
            log(f"[warn] only {len(rows)} DPO pairs; skipping DPO")

    stage3_preview_and_push(model, tok, held, train, out, metrics, token, push=not args.no_push)
    log("All done.")


if __name__ == "__main__":
    main()
