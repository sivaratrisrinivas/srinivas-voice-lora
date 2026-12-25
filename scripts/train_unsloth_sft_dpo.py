#!/usr/bin/env python3
"""Srinivas-voice LoRA v2.1: Fact-preserving Style Rewriter (Unsloth QLoRA SFT + DPO on Kaggle 2xT4 / Colab).

v2.1 fixes three v2 failures while keeping the v2 wins (120/120 no_truncation, 98-100% zero-invention):
  1. Copying: 99/170 v2 Stage 0 drafts were the gold text wrapped verbatim, and 27/120 v2 eval outputs
     copied the sloppy draft. v2.1 uses 170 audited English rewrites (no wrapper fallback) and DPO
     rejections that are the sloppy draft itself (or a handle-dropped copy of it).
  2. Chinese / "Task:" leakage in Stage 0 drafts and DPO rejections: strict Latin-script and prefix checks.
  3. X-reply @handle drops (13/30 in v2): drafts keep handles, the prompt says to keep every @handle,
     and DPO rejections for replies with handles are the sloppy draft with those handles removed.

All data is read from v2.1/ in private Srini410/srinivas-voice-dataset. v2/cache/ is never read.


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
     Cached locally and in private HF dataset Srini410/srinivas-voice-dataset under v2.1/cache/.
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
DATA_PREFIX = "v2.1"
VERSION = "v2.1-style-rewriter"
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

SLOP_VOCAB = [
    "delve", "tapestry", "testament to", "ever-evolving", "fast-paced", "leverage", "seamless", "seamlessly",
    "cutting-edge", "cutting edge", "game-changer", "game changer", "game-changing", "elevate", "embark",
    "thrilled", "passionate", "i hope this email finds you", "hope this finds you", "hope you're doing well",
    "hope you are doing well", "furthermore", "moreover", "in conclusion", "revolutionary", "revolutionize",
    "empower", "synergy", "synergies", "deep dive", "dive into", "pivotal", "foster", "underscore",
    "realm", "i am writing to", "i'm writing to", "i wanted to reach out", "circle back",
    "touch base", "it's worth noting", "it is worth noting", "in today's", "landscape", "robust",
    "world-class", "visionary", "esteemed", "kindly", "resonated", "aligns with",
    "warm regards", "best regards", "kind regards", "dear hiring", "dear sir",
]

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
LOCAL_FALLBACKS = [
    Path.cwd() / "data" / "v2.1",
    HERE.parent / "data" / "v2.1",
    Path("/workspace/srinivas-voice-lora/data/v2.1"),
    Path("/kaggle/input/srinivas-voice-dataset/v2.1"),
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



# ---------------------------------------------------------------- v2.1 language, prefix and anti-copy checks
import difflib
import unicodedata

NON_LATIN_PUNCT_RE = re.compile(
    "[\\u2E80-\\u9FFF\\u3000-\\u303F\\uFF00-\\uFFEF\\uAC00-\\uD7AF\\u0400-\\u04FF\\u0600-\\u06FF]"
)
PREFIX_RE = re.compile(
    r"^\s*(task\s*:|draft\s*:|message\s*:|rewritten|rewrite\s*:|here(?:'s| is)\b|sure[,!]|certainly\b|subject\s*:|output\s*:)",
    re.I,
)
PLACEHOLDER_RE = re.compile(r"\[(?:your|name|title|company|insert|recipient|date)[^\]]*\]|\{\{|\}\}", re.I)
WRAPPER_MARKERS = (
    "i hope this email finds you well. i am writing to thoughtfully reach out",
    "great question — i wanted to chime in",
    "excited to share a pivotal update on something i have been passionately working on",
)
MAX_GOLD_SIMILARITY = 0.62


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def _words(s: str) -> list:
    # URLs are copied verbatim by design, so they do not count as lexical overlap.
    s = re.sub(r"https?://\S+", " ", s or "")
    return re.findall(r"[a-z0-9@']+", _norm(s))


def non_latin_chars(text: str, allowed: str = "") -> list:
    bad = []
    for ch in text or "":
        if ch.isalpha() and "LATIN" not in unicodedata.name(ch, "") and ch not in (allowed or ""):
            bad.append(ch)
    bad.extend(ch for ch in NON_LATIN_PUNCT_RE.findall(text or "") if ch not in (allowed or ""))
    return bad


def gold_similarity(gold: str, draft: str) -> float:
    return difflib.SequenceMatcher(None, _words(gold), _words(draft), autojunk=False).ratio()


def longest_shared_run(gold: str, draft: str) -> int:
    a, b = _words(gold), _words(draft)
    if not a or not b:
        return 0
    m = difflib.SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
    return m.size


def is_wrapper_or_copy(gold: str, draft: str) -> bool:
    """True if the draft contains the gold text verbatim (the v2 wrapper fallback) or a known wrapper."""
    g, d = _norm(gold), _norm(draft)
    if g and g in d:
        return True
    return any(m in d for m in WRAPPER_MARKERS)


def audit_sloppy_draft(gold: str, draft: str, task_type: str) -> tuple[bool, list[str]]:
    """v2.1 Stage 0 audit: entities preserved, English only, no prompt prefix, genuine rewrite."""
    issues = []
    d = (draft or "").strip()
    ok, ent = verify_sloppy_draft(gold, d)
    if not ok:
        issues.extend(ent)
    if non_latin_chars(d, gold):
        issues.append("non_latin_script")
    if re.search(r"task\s*:", d, re.I):
        issues.append("task_prefix")
    if PREFIX_RE.search(d):
        issues.append("prompt_prefix")
    if PLACEHOLDER_RE.search(d):
        issues.append("placeholder")
    if is_wrapper_or_copy(gold, d):
        issues.append("wrapper_or_verbatim_copy")
    gw = _words(gold)
    run = longest_shared_run(gold, d)
    if len(gw) >= 6 and run >= max(8, int(0.6 * len(gw))):
        issues.append("long_verbatim_run")
    if gold_similarity(gold, d) > MAX_GOLD_SIMILARITY:
        issues.append("too_similar_to_gold")
    if len(_words(d)) < max(8, int(1.15 * len(gw))):
        issues.append("not_verbose")
    if task_type == "x_reply":
        hs = extract_handles(gold)
        if hs and not hs.issubset(extract_handles(d)):
            issues.append("reply_handle_dropped")
    return len(issues) == 0, issues


def clean_english(text: str, allowed: str = "") -> bool:
    """English/Latin check. Non-Latin characters already present in the gold sample are allowed."""
    d = (text or "").strip()
    if not d or non_latin_chars(d, allowed):
        return False
    if re.search(r"task\s*:", d, re.I) or PREFIX_RE.search(d):
        return False
    return True


def drop_handles(text: str) -> str:
    """Remove @handles so a DPO rejection explicitly shows the handle-drop failure."""
    out = HANDLE_RE.sub("", URL_RE.sub(lambda m: m.group(0), text or ""))
    # URL_RE substitution above is identity; handles inside URLs are rare. Clean leftover spaces.
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r" +([,.;:!?])", r"\1", out)
    return out.strip()


def choose_rejection(row: dict, sloppy: str, base_out: str | None) -> tuple[str, str]:
    """Pick a clean English DPO rejection that penalizes copying and handle drops.

    Returns (rejected, reason).
    """
    chosen = row["target_human"].strip()
    kind = row["task_type"]
    draft = sloppy.strip()
    handles = extract_handles(draft) | extract_handles(chosen)

    if kind == "x_reply" and handles:
        dropped = drop_handles(draft)
        if dropped and dropped != chosen and clean_english(dropped) and not (extract_handles(dropped) & handles):
            return dropped, "handle_dropped_sloppy"

    # Emails, especially follow-ups and close-outs, and any bad base output: reject the sloppy draft itself.
    base = (base_out or "").strip()
    base_bad = (
        not base
        or not clean_english(base)
        or base == chosen
        or gold_similarity(chosen, base) > 0.85
        or gold_similarity(draft, base) > 0.80
        or is_wrapper_or_copy(draft, base)
    )
    if kind in ("follow_up", "close_out", "cold_outreach") or base_bad or not base:
        return draft, "sloppy_draft_as_rejected"
    return base, "base_model_rewrite"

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
        "Keep every URL, number, date, name, and @handle exactly as written. "
        "If this is an X reply, keep every @handle from the draft, including an @handle at the start. "
        "Do not copy the draft; rewrite it in his own words. Invent nothing new.\n\n"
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
            return Path(p) / "srinivas_voice_v2_1"
    return HERE.parent / "runs" / "unsloth_v2_1"


def load_datasets(token, local_dir) -> dict:
    found = {}
    if not local_dir and token:
        try:
            from huggingface_hub import hf_hub_download
            for f in DATA_FILES:
                found[f] = Path(hf_hub_download(DATASET_REPO, f"{DATA_PREFIX}/{f}", repo_type="dataset", token=token))
            log(f"Loaded v2.1 dataset from private HF repo {DATASET_REPO}/{DATA_PREFIX}")
        except Exception as e:
            log(f"[warn] HF dataset download failed ({type(e).__name__}: {str(e)[:160]}). Trying local files.")
            found = {}
    if len(found) < len(DATA_FILES):
        cands = ([Path(local_dir)] if local_dir else []) + LOCAL_FALLBACKS
        for c in cands:
            if all((c / f).exists() for f in DATA_FILES):
                found = {f: c / f for f in DATA_FILES}
                log(f"Loaded v2.1 dataset from local folder {c}")
                break
    if len(found) < len(DATA_FILES):
        raise SystemExit("v2.1 dataset not found. Add HF_TOKEN or pass --local-data DIR.")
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
            "prompt": [{"role": "system", "content": SYSTEM_V2}, {"role": "user", "content": prompt}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rej}],
        })
    return rows


# ---------------------------------------------------------------- dry run
def dry_run(data: dict, out: Path, local_dir=None) -> None:
    train, val, held = check_data(data)
    log(f"v2.1 sft_train={len(train)} sft_val={len(val)} heldout={len(held)} total={len(train) + len(val)}")
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        src = BASE_MODEL
    except Exception:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
        src = "Qwen/Qwen2.5-7B-Instruct"

    cache_dirs = []
    if local_dir:
        cache_dirs.append(Path(local_dir))
    cache_dirs += [HERE.parent / "data" / "v2.1", Path.cwd() / "data" / "v2.1"]
    sloppy = {}
    rej = {}
    for c in cache_dirs:
        sp = c / "cache" / "sloppy_drafts.json"
        rp = c / "cache" / "dpo_rejections.json"
        if not sloppy and sp.exists():
            sloppy = json.loads(sp.read_text(encoding="utf-8"))
        if not rej and rp.exists():
            rej = json.loads(rp.read_text(encoding="utf-8"))
    if not sloppy:
        token = get_hf_token()
        if token:
            try:
                from huggingface_hub import hf_hub_download
                sloppy = json.loads(Path(hf_hub_download(DATASET_REPO, f"{DATA_PREFIX}/cache/sloppy_drafts.json", repo_type="dataset", token=token)).read_text(encoding="utf-8"))
                try:
                    rej = json.loads(Path(hf_hub_download(DATASET_REPO, f"{DATA_PREFIX}/cache/dpo_rejections.json", repo_type="dataset", token=token)).read_text(encoding="utf-8"))
                except Exception:
                    rej = {}
                log(f"Dry run loaded v2.1 caches from {DATASET_REPO}/{DATA_PREFIX}/cache")
            except Exception as e:
                log(f"[warn] could not load v2.1 cache: {type(e).__name__}")

    rows = train + val
    if sloppy:
        passed = 0
        sims = []
        wrappers = 0
        cjk = 0
        task = 0
        ent_ok = 0
        for r in rows:
            draft = sloppy.get(r["id"], "")
            ok, issues = audit_sloppy_draft(r["target_human"], draft, r["task_type"])
            passed += int(ok)
            if not ok:
                log(f"  audit fail {r['id']}: {issues}")
            sims.append(gold_similarity(r["target_human"], draft))
            wrappers += int(is_wrapper_or_copy(r["target_human"], draft))
            cjk += int(bool(non_latin_chars(draft, r["target_human"])))
            task += int(bool(re.search(r"task\s*:", draft or "", re.I)))
            ent_ok += int(verify_sloppy_draft(r["target_human"], draft)[0])
        sims_sorted = sorted(sims)
        log(
            f"v2.1 sloppy audit: pass={passed}/{len(rows)} entities={ent_ok}/{len(rows)} "
            f"non_latin={cjk} task_prefix={task} wrapper_or_copy={wrappers} "
            f"similarity median={sims_sorted[len(sims_sorted)//2]:.3f} max={sims_sorted[-1]:.3f}"
        )
        assert passed == len(rows) == 170, "v2.1 sloppy draft audit failed"
        # The old wrapper must be rejected by the anti-copy audit.
        wrap_rejected = 0
        for r in rows:
            wrap = deterministic_sloppy_wrapper(r["target_human"], r["task_type"])
            ok, _ = audit_sloppy_draft(r["target_human"], wrap, r["task_type"])
            wrap_rejected += int(not ok)
        log(f"v2 wrapper fallback rejected by v2.1 audit: {wrap_rejected}/{len(rows)}")
        assert wrap_rejected == len(rows)
    else:
        log("[warn] no v2.1 sloppy cache available for dry-run audit")

    eos_ok = 0
    lens = []
    eos_id = tok.eos_token_id
    for r in rows:
        draft = sloppy.get(r["id"]) or r["target_human"]
        prompt = format_rewrite_prompt(draft, r["task_type"])
        text = render_sft_text(tok, SYSTEM_V2, prompt, r["target_human"])
        ids = tok(text, add_special_tokens=False)["input_ids"]
        lens.append(len(ids))
        assert "<|im_start|>assistant\n" in text
        if eos_id in ids[-3:]:
            eos_ok += 1
    lens.sort()
    log(f"EOS (<|im_end|>, id={eos_id}) present in assistant tail: {eos_ok}/{len(rows)}")
    assert eos_ok == len(rows), "EOS missing from formatted samples"
    assert eos_id == 151645, f"unexpected eos id {eos_id}"
    log(f"chat template ({src}): tokens min={lens[0]} median={lens[len(lens)//2]} max={lens[-1]} (max_seq_len={MAX_SEQ_LEN})")
    assert lens[-1] <= MAX_SEQ_LEN, f"sample length {lens[-1]} exceeds MAX_SEQ_LEN={MAX_SEQ_LEN}"

    if sloppy:
        if not rej:
            rej = {r["id"]: choose_rejection(r, sloppy[r["id"]], None)[0] for r in train}
        dpo_rows = build_dpo_rows(train, sloppy, rej)
        clean = sum(1 for r in train if clean_english(rej.get(r["id"], ""), r["target_human"]))
        log(f"DPO rows buildable={len(dpo_rows)}/{len(train)}; clean English rejections={clean}/{len(train)}")
        assert len(dpo_rows) == len(train)
        assert clean == len(train)
    out.mkdir(parents=True, exist_ok=True)
    log("v2.1 Dry run OK")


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
    """Load audited v2.1 caches. Never reads v2/cache/. Never falls back to a verbatim wrapper."""
    sloppy_path = out_dir / "v2_1_sloppy_drafts.json"
    rej_path = out_dir / "v2_1_dpo_rejections.json"
    sloppy = _load_or_pull_cache(sloppy_path, f"{DATA_PREFIX}/cache/sloppy_drafts.json", token)
    rej = _load_or_pull_cache(rej_path, f"{DATA_PREFIX}/cache/dpo_rejections.json", token)

    all_rows = train + val
    by_id = {r["id"]: r for r in all_rows}

    bad = []
    for r in all_rows:
        draft = sloppy.get(r["id"], "")
        ok, issues = audit_sloppy_draft(r["target_human"], draft, r["task_type"])
        if not ok:
            bad.append((r["id"], issues))
    if bad:
        log(f"Stage 0a: {len(bad)} sloppy drafts missing or failing the v2.1 audit; regenerating those with strict retries")
        from unsloth import FastLanguageModel
        model, tok = load_base()
        FastLanguageModel.for_inference(model)
        expand_sys = (
            "Rewrite the message below into a verbose, stiff, corporate, AI-sounding draft in English only. "
            "Paraphrase every sentence in different words. Do not copy sentences verbatim. "
            "Keep every URL, number, date, name, and @handle exactly as written. Do not add new ones. "
            "If the message starts with an @handle, start the draft with that same @handle. "
            "Use Latin script only. Do not write Chinese. Do not write 'Task:'. Do not add placeholders. "
            "Output ONLY the rewritten draft."
        )
        failed = []
        for i, (rid, _) in enumerate(bad, 1):
            r = by_id[rid]
            chosen = r["target_human"]
            accepted = None
            for attempt in range(6):
                cand, _ = generate(
                    model, tok, expand_sys,
                    f"MESSAGE:\n{chosen}",
                    max_new_tokens=min(520, max(140, int(r.get("words", 50) * 3.2))),
                    temperature=0.7 + 0.05 * attempt,
                    seed=SEED + i * 10 + attempt,
                )
                ok, issues = audit_sloppy_draft(chosen, cand, r["task_type"])
                if ok:
                    accepted = cand
                    break
            if accepted is None:
                failed.append(rid)
            else:
                sloppy[rid] = accepted
                sloppy_path.write_text(json.dumps(sloppy, indent=1, ensure_ascii=False), encoding="utf-8")
        del model
        free_gpu()
        if failed:
            raise SystemExit(
                "Stage 0a could not build a genuine English rewrite for: " + ", ".join(failed)
                + ". Refusing the v2 verbatim wrapper fallback."
            )
        _push_cache(sloppy_path, f"{DATA_PREFIX}/cache/sloppy_drafts.json", token, "Cache v2.1 audited sloppy drafts")
    else:
        log(f"Stage 0a: {len(all_rows)}/{len(all_rows)} cached sloppy drafts passed the v2.1 audit")

    if not skip_dpo:
        rebuilt = 0
        reasons = {}
        for r in train:
            rid = r["id"]
            draft = sloppy[rid]
            current = (rej.get(rid) or "").strip()
            chosen_rej, reason = choose_rejection(r, draft, current or None)
            # Keep a cached rejection only if it is already the policy output and clean.
            if current and clean_english(current, r["target_human"]) and current == chosen_rej:
                reasons[reason] = reasons.get(reason, 0) + 1
                continue
            if current and clean_english(current, r["target_human"]) and reason == "base_model_rewrite" and current != r["target_human"].strip():
                reasons[reason] = reasons.get(reason, 0) + 1
                continue
            rej[rid] = chosen_rej
            reasons[reason] = reasons.get(reason, 0) + 1
            rebuilt += 1
        rej_path.write_text(json.dumps(rej, indent=1, ensure_ascii=False), encoding="utf-8")
        bad_rej = [r["id"] for r in train if not clean_english(rej.get(r["id"], ""), r["target_human"]) or rej.get(r["id"], "").strip() == r["target_human"].strip()]
        if bad_rej:
            raise SystemExit(f"DPO rejections failed clean-English check: {bad_rej[:8]}")
        log(f"Stage 0b: DPO rejections ready for {len(train)} train rows; rebuilt={rebuilt}; reasons={reasons}")
        if rebuilt:
            _push_cache(rej_path, f"{DATA_PREFIX}/cache/dpo_rejections.json", token, "Cache v2.1 DPO rejections")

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
            items.append({"text": render_sft_text(tok, SYSTEM_V2, prompt, r["target_human"])})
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
        draft = sloppy.get(sid)
        if not draft:
            raise SystemExit(f"No v2.1 sloppy draft for held-out {h['id']} ({sid}); refusing wrapper fallback")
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
    n = max(1, len(preview))
    exact_copy = 0
    no_slop = 0
    no_dash = 0
    ent_keep = 0
    ent_invent = 0
    handle_keep_reply = 0
    reply_with_handles = 0
    non_latin_out = 0
    for p in preview:
        out_text = p["lora"] or ""
        draft = p["sloppy_draft"]
        copied = _norm(out_text) == _norm(draft) or gold_similarity(draft, out_text) >= 0.95
        p["exact_copy_of_draft"] = copied
        exact_copy += int(copied)
        low = out_text.lower()
        slop_hits = [w for w in SLOP_VOCAB if re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", low)]
        p["no_slop_vocab"] = not slop_hits
        no_slop += int(not slop_hits)
        p["no_em_dash"] = not re.search("[\u2014\u2013]", out_text)
        no_dash += int(p["no_em_dash"])
        kept = (
            extract_urls(draft).issubset(extract_urls(out_text))
            and extract_numbers(draft).issubset(extract_numbers(out_text))
            and extract_handles(draft).issubset(extract_handles(out_text))
        )
        invented = bool(
            (extract_urls(out_text) - extract_urls(draft))
            or (extract_numbers(out_text) - extract_numbers(draft))
            or (extract_handles(out_text) - extract_handles(draft))
        )
        p["entities_preserved"] = kept
        p["no_invented_entities"] = not invented
        ent_keep += int(kept)
        ent_invent += int(not invented)
        non_latin_out += int(bool(non_latin_chars(out_text)))
        if p["task_type"] == "x_reply" and extract_handles(draft):
            reply_with_handles += 1
            handle_keep_reply += int(extract_handles(draft).issubset(extract_handles(out_text)))
    metrics["heldout_exact_copy_rate"] = round(exact_copy / n, 4)
    metrics["heldout_exact_copy_count"] = exact_copy
    metrics["heldout_no_slop_vocab_rate"] = round(no_slop / n, 4)
    metrics["heldout_no_em_dash_rate"] = round(no_dash / n, 4)
    metrics["heldout_entity_preservation_rate"] = round(ent_keep / n, 4)
    metrics["heldout_zero_invention_rate"] = round(ent_invent / n, 4)
    metrics["heldout_non_latin_outputs"] = non_latin_out
    metrics["heldout_x_reply_handle_preservation"] = (
        round(handle_keep_reply / reply_with_handles, 4) if reply_with_handles else None
    )
    metrics["heldout_x_reply_with_handles"] = reply_with_handles
    metrics["heldout_n"] = len(preview)
    log(f"Stage 3 held-out EOS stop rate: {eos_stops}/{len(held)} ({metrics['heldout_eos_stop_rate']:.1%})")
    log(
        f"Stage 3 held-out exact-copy {exact_copy}/{len(preview)}; "
        f"no_slop_vocab {no_slop}/{len(preview)}; no_em_dash {no_dash}/{len(preview)}; "
        f"entities preserved {ent_keep}/{len(preview)}; zero invention {ent_invent}/{len(preview)}; "
        f"non-Latin {non_latin_out}/{len(preview)}"
    )
    for p in preview[:4]:
        log(f"\n=== {p['id']} ({p['task_type']}, eos={p['lora_stopped_eos']}) ===\n--- HUMAN ---\n{p['reference_human']}\n--- LORA ---\n{p['lora']}")

    (out_dir / "heldout_preview_v2_1.json").write_text(json.dumps(preview, indent=1, ensure_ascii=False), encoding="utf-8")

    final = out_dir / "final_adapter"
    model.save_pretrained(str(final))
    tok.save_pretrained(str(final))
    card = f"""---
base_model: {BASE_MODEL}
library_name: peft
license: apache-2.0
tags: [unsloth, qlora, sft, dpo, voice, style-rewriter, v2.1]
---
# Srinivas voice LoRA v2.1: Fact-preserving Style Rewriter (private)

QLoRA adapter for {BASE_MODEL} that rewrites fact-grounded drafts into Srinivas Sivaratri's compressed voice
while preserving 100% of URLs, numbers, and @handles and stopping cleanly at EOS.

- Data: {metrics.get('n_train')} train + {metrics.get('n_val')} val curated samples (76 Gmail emails + 94 X posts/replies), private dataset {DATASET_REPO}/v2.1.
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
    api.upload_folder(folder_path=str(final), repo_id=ADAPTER_REPO, repo_type="model", commit_message="Srinivas voice LoRA v2.1: fact-preserving style rewriter (SFT + DPO)")
    api.upload_file(
        path_or_fileobj=str(out_dir / "heldout_preview_v2_1.json"), path_in_repo="heldout_preview_v2_1.json",
        repo_id=ADAPTER_REPO, repo_type="model", commit_message="v2.1 held-out base vs LoRA preview",
    )
    if not api.repo_info(ADAPTER_REPO).private:
        raise SystemExit(f"WARNING: {ADAPTER_REPO} is not private!")
    log(f"Pushed v2.1 adapter to private repo https://huggingface.co/{ADAPTER_REPO}")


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
        dry_run(data, out, args.local_data)
        return

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("No GPU. On Kaggle: Settings > Accelerator > GPU T4 x2, and Internet on.")
    cap = torch.cuda.get_device_capability(0)
    log(f"GPU: {torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]} visible_gpus={torch.cuda.device_count()} (fp16)")

    train, val, held = check_data(data)
    metrics = {"version": VERSION, "base_model": BASE_MODEL, "rank": args.rank,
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
