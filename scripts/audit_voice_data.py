#!/usr/bin/env python3
"""Check a voice dataset for problems that teach the model the wrong thing, and write a cleaned copy.

Standard library only. It never prints message text, only sample ids and counts, so its output is safe to share.

  python scripts/audit_voice_data.py --samples curated_samples.json \\
      --drafts cache/sloppy_drafts.json --rejections cache/dpo_rejections.json \\
      --val-ids val_ids.json --known-ai known_ai.json --clean-out cleaned.json

--samples   JSON list, {"samples": [...]}, or JSONL. Each row needs id and text (or target_human), and may have
            source and subject.
--known-ai  JSON list of texts an AI is known to have written, such as Claude's drafts from a data export.
--val-ids   JSON list of held-out ids.

Keep every input and output of this script out of git: they hold private messages.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

WRAP_MIN, WRAP_MAX = 70, 80  # mail clients hard-wrap plain text near these widths
LIST_ITEM = re.compile(r"\s*(?:[-*•>]|\d+[.)])\s")
GREETING = re.compile(r"\s*(?:hi+|hey+|hello|dear)[ ,]+([^\n,!.:]{2,40})", re.I)
NOT_NAMES = {"team", "the", "and", "there", "all", "everyone", "sir", "madam", "folks"}
URL = re.compile(r"https?://[^\s<>()\"']+")
GENERATOR_JUNK = re.compile(
    r"missing (?:number|url|handle)|previous(?:ly,)? (?:an )?attempt|attempt failed|\b(?:cold_outreach|x_reply|x_post|close_out|follow_up)\b",
    re.I)


def text_of(row: dict) -> str:
    return (row.get("text") or row.get("target_human") or "").strip()


def is_wrapped_break(line: str, nxt: str) -> bool:
    """True when the next line's first word would not have fitted, so the break came from the mail client."""
    if not line.strip() or not nxt.strip() or LIST_ITEM.match(nxt) or len(line) > WRAP_MAX:
        return False
    return len(line.rstrip()) + 1 + len(nxt.split()[0]) > WRAP_MIN and len(line.split()) > 3


def unwrap(text: str) -> str:
    """Join hard-wrapped lines and leave real line breaks, blank lines and lists alone."""
    lines = text.split("\n")
    out = lines[0]
    for prev, line in zip(lines, lines[1:]):
        out = out.rstrip() + " " + line.lstrip() if is_wrapped_break(prev, line) else out + "\n" + line
    return out


def dedupe_urls(text: str) -> str:
    """'https://a.co https://a.co' or 'https://a.co <https://a.co>' becomes one link."""
    return re.sub(r"(https?://[^\s<>()]+)(?:\s*[<(]?\1/?[>)]?)+(?=[\s.,;!?]|$)", r"\1", text)


def missing_greeting_name(gold: str, draft: str) -> list[str]:
    """Names greeted in the real message that the draft lost, so the model would have to guess them."""
    m = GREETING.match(gold)
    if not m:
        return []
    names = [w for w in re.findall(r"[^\W\d_]{3,}", m.group(1)) if w.lower() not in NOT_NAMES]
    return [] if any(re.search(rf"\b{re.escape(n)}\b", draft, re.I) for n in names) else names


def shingles(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = re.findall(r"[^\W_]+(?:'[^\W_]+)?", text.lower().replace("’", "'"))
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def ai_overlap(text: str, known_ai: list[set]) -> float:
    """Largest share of the message's 8-word runs found in one known AI text."""
    own = shingles(text)
    return max((len(own & other) / len(own) for other in known_ai), default=0.0) if own else 0.0


def thread_key(row: dict) -> str:
    subject = re.sub(r"^(?:(?:re|fwd?)\s*:\s*)+", "", (row.get("subject") or "").strip(), flags=re.I).strip().lower()
    return f"thread:{subject}" if subject else f"id:{row['id']}"


def split_by_thread(rows: list[dict], val_fraction: float = 0.15, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Hold out whole threads, so a held-out message never has a sibling in training."""
    groups = defaultdict(list)
    for row in rows:
        groups[thread_key(row)].append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    val: list[dict] = []
    while keys and len(val) < val_fraction * len(rows):
        val += groups[keys.pop()]
    return [r for k in sorted(keys) for r in groups[k]], val


def audit(rows, drafts=None, rejections=None, val_ids=None, known_ai=None, ai_threshold: float = 0.5) -> dict[str, list[str]]:
    drafts, rejections, val_ids = drafts or {}, rejections or {}, set(val_ids or [])
    ai = [shingles(t) for t in known_ai or []]
    train_threads = {thread_key(r) for r in rows if r["id"] not in val_ids}
    found: dict[str, list[str]] = {k: [] for k in (
        "matches_known_ai_text", "hard_wrapped_lines", "repeated_links", "draft_lost_greeting_name",
        "draft_has_generator_junk", "rejected_answer_is_just_the_input", "heldout_shares_thread_with_training")}
    for row in rows:
        rid, text, draft = row["id"], text_of(row), drafts.get(row["id"], "")
        lines = text.split("\n")
        if ai and ai_overlap(text, ai) >= ai_threshold:
            found["matches_known_ai_text"].append(rid)
        if any(is_wrapped_break(a, b) for a, b in zip(lines, lines[1:])):
            found["hard_wrapped_lines"].append(rid)
        if dedupe_urls(text) != text:
            found["repeated_links"].append(rid)
        if draft and missing_greeting_name(text, draft):
            found["draft_lost_greeting_name"].append(rid)
        if draft and GENERATOR_JUNK.search(draft):
            found["draft_has_generator_junk"].append(rid)
        if draft and rejections.get(rid, "").strip() == draft.strip():
            found["rejected_answer_is_just_the_input"].append(rid)
        if rid in val_ids and thread_key(row) in train_threads:
            found["heldout_shares_thread_with_training"].append(rid)
    return found


def clean(rows, known_ai=None, ai_threshold: float = 0.5) -> list[dict]:
    """Drop known AI text, then fix line breaks and repeated links."""
    ai, out = [shingles(t) for t in known_ai or []], []
    for row in rows:
        if ai and ai_overlap(text_of(row), ai) >= ai_threshold:
            continue
        key = "text" if row.get("text") else "target_human"
        out.append({**row, key: dedupe_urls(unwrap(text_of(row)))})
    return out


def load(path):
    if not path:
        return None
    raw = Path(path).read_text(encoding="utf-8")
    if str(path).endswith(".jsonl"):
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    data = json.loads(raw)
    return data["samples"] if isinstance(data, dict) and "samples" in data else data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True)
    for name in ("--drafts", "--rejections", "--val-ids", "--known-ai", "--clean-out"):
        ap.add_argument(name)
    a = ap.parse_args()
    rows, known = load(a.samples), load(a.known_ai)
    found = audit(rows, load(a.drafts), load(a.rejections), load(a.val_ids), known)
    print(f"{len(rows)} samples")
    for check, ids in found.items():
        print(f"{len(ids):4d}  {check}" + (f"  e.g. {', '.join(ids[:3])}" if ids else ""))
    if a.clean_out:
        cleaned = clean(rows, known)
        Path(a.clean_out).write_text(json.dumps(cleaned, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {len(cleaned)} cleaned samples")


if __name__ == "__main__":
    main()
