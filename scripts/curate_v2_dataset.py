#!/usr/bin/env python3
"""Curate v2 dataset: 111 existing clean samples + 118 newly pulled Gmail sent emails.

Applies Srinivas's three curation checks:
  1. Drop the Oct 27, 2026 Townie email (gmx_69a76106d0, bot-drafted).
  2. Drop pre-2025 emails (2021-2024 early/stiff cover letters, HR/support/fiction)
     and 2025-2026 administrative/support/HR logistics emails that dilute his current voice.
  3. Drop any 2025-2026 emails with em/en dashes, AI slop vocabulary, or bot-drafted patterns.

Writes local artifacts under data/v2/ (gitignored) and uploads v2/* to private HF dataset
Srini410/srinivas-voice-dataset when --upload is passed. Existing v1 files are untouched.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORIG_PATH = ROOT / "data" / "samples_clean.jsonl"
EXP_PATH = ROOT / "data" / "gmail_sent_expanded.jsonl"
OUT_DIR = ROOT / "data" / "v2"
DATASET_REPO = "Srini410/srinivas-voice-dataset"
SEED = 42

SYSTEM_V2 = (
    "You are Srinivas Sivaratri, an AI engineer from Bengaluru who builds LLM tools and the evals that check them. "
    "Rewrite the provided draft into his natural, compressed voice: plain, short, specific sentences, lowercase is fine on X, "
    "no hype, no corporate phrasing, no em dashes. "
    "Preserve 100% of URLs, numbers, dates, names, and @handles from the draft. "
    "Invent 0 new facts, metrics, URLs, or @handles. Stop cleanly when the message is done. "
    "Output ONLY the rewritten message."
)

# Explicit IDs for specific curation checks
TOWNIE_IDS = {"gmx_69a76106d0"}

# Non-outreach support / HR logistics / apology / admin emails in 2025-2026
SUPPORT_OR_ADMIN_IDS = {
    "gmx_5547fb1c1a",  # GitHub 2FA lockout
    "gmx_bb2fac05dd",  # OpenZeppelin commit apology
    "gmx_4ac85517e4",  # InterviewCoder Windows bug
    "gmx_ce9b27bd9c",  # go-ethereum Cursor apology
    "gmx_e58806d379",  # CoW DAO HR scheduling
    "gmx_f57fffea17",  # CoW DAO formal HR thank-you
    "gmx_fcf7ae8d84",  # CoW DAO HR next steps
    "gmx_c0a6c966a3",  # CoW DAO HR interview timing
    "gmx_8fdc142565",  # CoW DAO HR live coding timing
    "gmx_3ca2d43258",  # CoW DAO rejection feedback
    "gmx_aaf742d756",  # Dolby API sorry for bothering
    "gmx_42f093317e",  # Resu.build resume review
    "gmx_3fea677db7",  # Resu.build wrong resume
    "gmx_58e87bdec4",  # Payment issue
    "gmx_8d91e00d0a",  # Payment issue reply
    "gmx_9f473dbcee",  # Payment issue cache cleared
    "gmx_97dbc66862",  # Emergent credits redeem
    "gmx_c33597b0a6",  # Northflank refund
    "gmx_d11474c358",  # SigNoz Cloud support access request
    "gmx_72e6532420",  # Hackathon card details support
}

SLOP_PATTERNS = [
    r"[\u2014\u2013]",  # em/en dash
    r"\b(delve|tapestry|testament|leverage|seamless|seamlessly|cutting-edge|game-changer|elevate|embark|thrilled|passionate|furthermore|moreover|revolutionary|empower|synergy|pivotal|foster|underscore|realm|world-class|visionary|esteemed|kindly)\b",
    r"hope this (email )?finds you|hope you(?:'re| are) doing well",
    r"proven expertise|hands-on engineer|excited to apply|i am writing to (express|inquire)",
    r"less about .{3,60} more about|less like .{3,60} more like",
    r"\bdear (sir|madam|hiring|customer service)\b|to whom it may concern|please find attached|yours sincerely|yours faithfully",
]


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def classify_email(subject: str, body: str) -> str:
    low = body.lower()
    if any(k in low for k in ("close this out", "closing this", "close this issue", "one last time")):
        return "close_out"
    if any(k in low for k in ("bumping", "follow up", "follow-up", "following up", "checking in", "status of my application", "worth a quick look")):
        return "follow_up"
    if subject.lower().startswith("re:") and len(body.split()) <= 45:
        return "follow_up"
    return "cold_outreach"


def curate_expanded(orig: list[dict], exp: list[dict]):
    orig_texts = {norm(r["text"]) for r in orig}
    orig_mids = {r.get("source_id") for r in orig if r.get("source") == "gmail"}

    seen_texts = set(orig_texts)
    kept = []
    dropped = []
    drop_counts = Counter()

    for e in exp:
        eid = e["id"]
        body = (e.get("body") or "").strip()
        subj = (e.get("subject") or "").strip()
        dt = (e.get("date") or "")[:10]
        year = int(dt[:4]) if dt[:4].isdigit() else 0
        wc = len(body.split())
        reason = None

        if eid in TOWNIE_IDS or "townie" in body.lower():
            reason = "bot_drafted_townie"
        elif norm(body) in seen_texts or e.get("gmail_message_id") in orig_mids:
            reason = "duplicate"
        elif year < 2025:
            reason = "pre_2025_stiff_or_non_voice"
        elif eid in SUPPORT_OR_ADMIN_IDS:
            reason = "support_or_hr_admin"
        elif any(re.search(p, body, re.I | re.S) for p in SLOP_PATTERNS):
            reason = "ai_slop_emdash_or_bot_pattern"
        elif wc < 10:
            reason = "too_short_lt_10w"
        elif wc > 260:
            reason = "too_long_gt_260w"

        if reason:
            drop_counts[reason] += 1
            dropped.append({"id": eid, "date": dt, "subject": subj[:60], "words": wc, "reason": reason})
            continue

        seen_texts.add(norm(body))
        kind = classify_email(subj, body)
        kept.append({
            "id": eid,
            "source": "gmail_expanded",
            "source_id": e.get("gmail_message_id", eid),
            "date": e.get("date", ""),
            "subject": subj,
            "kind": kind,
            "text": body,
            "words": wc,
        })

    return kept, dropped, dict(drop_counts)


def build_splits(all_samples: list[dict], val_frac: float = 0.15):
    rng = random.Random(SEED)
    by_kind = defaultdict(list)
    for s in all_samples:
        by_kind[s["kind"]].append(s)

    train, val = [], []
    for kind, items in sorted(by_kind.items()):
        items = list(items)
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_frac)) if len(items) >= 4 else 0
        val.extend(items[:n_val])
        train.extend(items[n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def to_record(s: dict) -> dict:
    return {
        "id": s["id"],
        "task_type": s["kind"],
        "source": s["source"],
        "date": s.get("date", ""),
        "subject": s.get("subject", ""),
        "system": SYSTEM_V2,
        "target_human": s["text"],
        "words": s.get("words", len(s["text"].split())),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true", help="Upload v2/* to private HF dataset repo")
    args = ap.parse_args()

    orig_raw = [json.loads(l) for l in ORIG_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    exp_raw = [json.loads(l) for l in EXP_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    orig = [{
        "id": r.get("id") or f"{r['source']}_{r['source_id']}",
        "source": r["source"],
        "source_id": r.get("source_id", ""),
        "date": r.get("date", ""),
        "subject": r.get("subject", ""),
        "kind": r["kind"],
        "text": r["text"].strip(),
        "words": r.get("words", len(r["text"].split())),
    } for r in orig_raw]

    kept_exp, dropped_exp, drop_counts = curate_expanded(orig, exp_raw)
    combined = orig + kept_exp

    # Sanity check uniqueness
    assert len({s["id"] for s in combined}) == len(combined), "duplicate IDs"
    train_s, val_s = build_splits(combined, val_frac=0.15)
    assert not ({s["id"] for s in train_s} & {s["id"] for s in val_s}), "train/val overlap"

    train_recs = [to_record(s) for s in train_s]
    val_recs = [to_record(s) for s in val_s]
    heldout_recs = [
        {
            "id": f"heldout_{r['id']}",
            "source_id": r["id"],
            "task_type": r["task_type"],
            "source": r["source"],
            "subject": r["subject"],
            "system": SYSTEM_V2,
            "reference_human": r["target_human"],
            "words": r["words"],
        }
        for r in val_recs
    ]

    report = {
        "existing_clean_count": len(orig),
        "expanded_gmail_input_count": len(exp_raw),
        "expanded_gmail_kept": len(kept_exp),
        "expanded_gmail_dropped": len(dropped_exp),
        "dropped_by_reason": drop_counts,
        "final_curated_total": len(combined),
        "train_count": len(train_recs),
        "val_count": len(val_recs),
        "heldout_count": len(heldout_recs),
        "by_source": dict(Counter(s["source"] for s in combined)),
        "by_task_type": dict(Counter(s["kind"] for s in combined)),
        "train_by_task": dict(Counter(r["task_type"] for r in train_recs)),
        "val_by_task": dict(Counter(r["task_type"] for r in val_recs)),
        "dropped_details": dropped_exp,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "curated_samples.json").write_text(json.dumps({"total": len(combined), "samples": combined}, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "sft_train.json").write_text(json.dumps({"total_examples": len(train_recs), "by_task": report["train_by_task"], "examples": train_recs}, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "sft_val.json").write_text(json.dumps({"total_examples": len(val_recs), "by_task": report["val_by_task"], "examples": val_recs}, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "heldout_eval.json").write_text(json.dumps({"total_prompts": len(heldout_recs), "prompts": heldout_recs}, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "curation_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    summary = {k: v for k, v in report.items() if k != "dropped_details"}
    print(json.dumps(summary, indent=1, ensure_ascii=False))

    if args.upload:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise SystemExit("HF_TOKEN missing for --upload")
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        assert api.repo_info(DATASET_REPO, repo_type="dataset").private, f"{DATASET_REPO} is not private!"
        for fname in ("curated_samples.json", "sft_train.json", "sft_val.json", "heldout_eval.json", "curation_report.json"):
            api.upload_file(
                path_or_fileobj=str(OUT_DIR / fname),
                path_in_repo=f"v2/{fname}",
                repo_id=DATASET_REPO,
                repo_type="dataset",
                commit_message=f"Add v2/{fname}",
            )
        print("Uploaded v2/* to private dataset", DATASET_REPO)


if __name__ == "__main__":
    main()
