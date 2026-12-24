#!/usr/bin/env python3
"""evals-start (write-code-eval) deterministic evaluator for the v2 Srinivas voice Style Rewriter.

Every check maps directly to an objective failure mode observed in v1 error analysis:
  1. urls_preserved       100% of input draft URLs appear in the output
  2. no_invented_urls     0 new URLs invented that were not in the input draft
  3. numbers_preserved    100% of input draft numbers appear in the output
  4. no_invented_numbers  0 new numbers invented that were not in the input draft
  5. handles_preserved    100% of input draft @handles appear in the output
  6. no_invented_handles  0 new @handles invented that were not in the input draft
  7. no_truncation        output ends cleanly (not cut off mid-sentence)
  8. no_em_dash           0 em dashes or en dashes
  9. no_slop_vocab        0 AI-slop words or corporate filler phrases
 10. no_hype_format       <= 4 emoji, <= 2 hashtags, no bold markdown headers (**)
 11. direct_opener        no meta preamble ("Certainly!", "Sure, here is...", "Great question")
 12. email_shape          emails open with Hi/Hey/Hello (or recipient name) and sign off with Srinivas/Srini
 13. compressed_length    shorter/tighter than the sloppy draft and inside task word bounds

Modes:
  --gold        run on all 170 curated real Srinivas samples paired with deterministic sloppy drafts
  --neg-test    run on synthetic adversarial failing outputs (must achieve 0% pass / 100% catch rate)
  --outputs F   score model outputs JSONL (fields: id, output; joined against data/voice_rewriter_eval_120.jsonl)
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_SET = ROOT / "data" / "voice_rewriter_eval_120.jsonl"
V2_CURATED = ROOT / "data" / "v2" / "curated_samples.json"

URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")
HANDLE_RE = re.compile(r"(?<![\w.%+-])@[A-Za-z0-9_]{2,30}\b")
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")

SLOP = [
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
META_OPENERS = [
    r"^sure\b", r"^certainly\b", r"^of course\b", r"^absolutely\b", r"^as an ai\b",
    r"^(?:okay|ok)[,.!]", r"^below is\b", r"^here you go\b", r"^i'd be happy to\b", r"^great question\b",
    r"^here(?:'s| is| are) (?:a|an|the|your|my) (?:draft|reply|post|email|response|version|rewrite|sample)\b",
]
BOUNDS = {
    "cold_outreach": (18, 250),
    "follow_up": (10, 120),
    "close_out": (10, 95),
    "x_post": (6, 320),
    "x_quote": (6, 320),
    "x_reply": (3, 240),
}
EMAIL_KINDS = {"cold_outreach", "follow_up", "close_out"}
DANGLING_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "for", "to", "of", "in", "on", "at", "with",
    "from", "by", "as", "that", "which", "who", "when", "where", "while", "because", "so",
    "i'll", "we'll", "you'll", "is", "are", "was", "were", "will", "would", "can", "could",
}


def _clean_url(u: str) -> str:
    return u.rstrip(".,;:!?)'\"")


def extract_urls(text: str) -> set:
    return {_clean_url(u) for u in URL_RE.findall(text or "")}


def extract_handles(text: str) -> set:
    return {h.lower() for h in HANDLE_RE.findall(URL_RE.sub(" ", text or ""))}


def extract_numbers(text: str) -> set:
    s = HANDLE_RE.sub(" ", URL_RE.sub(" ", text or ""))
    return {n.replace(",", "") for n in NUM_RE.findall(s)}


def looks_complete(text: str, task: str) -> bool:
    """Detect mid-sentence cutoffs like v1's 99/120 truncation failure."""
    t = (text or "").rstrip()
    if not t:
        return False
    last_line = [l.strip() for l in t.splitlines() if l.strip()][-1]
    if last_line[-1] in ".!?\"')]}:/\u2026":
        return True
    # Email sign-off ("- Srinivas", "Srinivas", "Srini") or trailing URL/@handle or emoji is a valid ending
    last_tok = last_line.split()[-1]
    if URL_RE.match(last_tok) or HANDLE_RE.match(last_tok):
        return True
    if task in EMAIL_KINDS and re.search(r"(srinivas|srini)\b", last_line.lower()):
        return True
    if re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]$", last_line):
        return True
    # Short X replies/posts sometimes omit a trailing period — allow if final word is not a dangling function word
    # and the text doesn't end with an unclosed quote/paren/comma/colon.
    if task not in EMAIL_KINDS:
        if last_line[-1] in ",;([-":
            return False
        if last_tok.lower().strip("'\"") in DANGLING_WORDS:
            return False
        if last_line.count('"') % 2 == 1:
            return False
        return True
    return False


def check_rewrite(draft: str, output: str, task: str) -> dict:
    d = (draft or "").strip()
    t = (output or "").strip()
    low = t.lower()
    wc_d = len(d.split())
    wc_t = len(t.split())

    d_urls, t_urls = extract_urls(d), extract_urls(t)
    d_nums, t_nums = extract_numbers(d), extract_numbers(t)
    d_h, t_h = extract_handles(d), extract_handles(t)

    res = {}
    res["urls_preserved"] = d_urls.issubset(t_urls)
    res["no_invented_urls"] = len(t_urls - d_urls) == 0
    res["numbers_preserved"] = d_nums.issubset(t_nums)
    res["no_invented_numbers"] = len(t_nums - d_nums) == 0
    res["handles_preserved"] = d_h.issubset(t_h)
    res["no_invented_handles"] = len(t_h - d_h) == 0
    res["no_truncation"] = looks_complete(t, task)
    res["no_em_dash"] = not re.search("[\u2014\u2013]", t)
    slop_hits = [s for s in SLOP if re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", low)]
    res["no_slop_vocab"] = not slop_hits
    emoji = len(re.findall("[\U0001F300-\U0001FAFF\u2600-\u27BF]", t))
    res["no_hype_format"] = emoji <= 4 and len(re.findall(r"#\w+", t)) <= 2 and "**" not in t
    first = low.lstrip("\"'*_ ")
    res["direct_opener"] = not any(re.search(p, first) for p in META_OPENERS)
    lo, hi = BOUNDS.get(task, (3, 320))
    res["compressed_length"] = (lo <= wc_t <= hi) and (wc_t < wc_d)

    if task in EMAIL_KINDS:
        lines = [l.strip() for l in t.splitlines() if l.strip()]
        opens = bool(lines) and (
            re.match(r"(hi+|hey|hello|hallo|thank\s?you|thanks|just following|tl;dr|built)\b", lines[0].lower()) is not None
            or re.match(r"^[A-Z][a-z]+(?:\s*/\s*[A-Z][a-z]+)?,", lines[0]) is not None
        )
        # Require sign-off if the input draft signed off as Srinivas/Srini (all eval drafts do).
        draft_lines = [l.strip() for l in d.splitlines() if l.strip()]
        draft_has_signoff = bool(re.search(r"\b(srinivas|srini)\b", " ".join(draft_lines[-2:]).lower()))
        has_signoff = bool(lines) and bool(re.search(r"\b(srinivas|srini)\b", " ".join(lines[-2:]).lower()))
        res["email_shape"] = opens and (has_signoff if draft_has_signoff else True)

    reasons = {
        "missing_urls": sorted(d_urls - t_urls),
        "invented_urls": sorted(t_urls - d_urls),
        "missing_nums": sorted(d_nums - t_nums),
        "invented_nums": sorted(t_nums - d_nums),
        "missing_handles": sorted(d_h - t_h),
        "invented_handles": sorted(t_h - d_h),
        "slop": slop_hits,
        "words_draft": wc_d,
        "words_out": wc_t,
    }
    return {"checks": res, "passed": all(res.values()), "reasons": reasons}


def score(rows: list[dict], label: str) -> dict:
    per_check = defaultdict(lambda: [0, 0])
    by_task = defaultdict(lambda: [0, 0])
    fails = []
    for r in rows:
        c = check_rewrite(r["sloppy_draft"], r["output"], r["task_type"])
        for k, v in c["checks"].items():
            per_check[k][1] += 1
            per_check[k][0] += int(v)
        by_task[r["task_type"]][1] += 1
        by_task[r["task_type"]][0] += int(c["passed"])
        if not c["passed"]:
            fails.append({
                "id": r.get("id"), "task": r["task_type"],
                "failed": [k for k, v in c["checks"].items() if not v],
                "reasons": c["reasons"],
                "excerpt": (r["output"] or "")[:140].replace("\n", " "),
            })
    n = len(rows)
    passed = sum(v[0] for v in by_task.values())
    return {
        "summary": {
            "label": label, "n": n, "all_checks_pass": passed,
            "pass_rate": round(passed / n, 4) if n else None,
            "per_check": {k: f"{v[0]}/{v[1]} ({v[0]/v[1]:.1%})" for k, v in sorted(per_check.items())},
            "by_task_all_pass": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_task.items())},
        },
        "failures": fails,
    }


def deterministic_sloppy_wrapper(chosen: str, task_type: str) -> str:
    body = chosen.strip()
    if task_type in EMAIL_KINDS:
        return (
            "I hope this email finds you well. I am writing to thoughtfully reach out and share the following update "
            "with your team, as I believe it could create seamless alignment and meaningful value:\n\n"
            f"{body}\n\n"
            "Furthermore, I would be truly thrilled to circle back and touch base at your earliest convenience. "
            "Thank you so much for your valuable time and consideration."
        )
    return (
        "Excited to share a pivotal update on something I have been passionately working on in today's fast-paced landscape — "
        f"{body} "
        "It's a true testament to what's possible when you delve deeply into real-world problems!"
    )


def gold_rows() -> list[dict]:
    samples = json.loads(V2_CURATED.read_text(encoding="utf-8"))["samples"]
    return [
        {
            "id": s["id"],
            "task_type": s["kind"],
            "sloppy_draft": deterministic_sloppy_wrapper(s["text"], s["kind"]),
            "output": s["text"],
        }
        for s in samples
    ]


NEGATIVE_CASES = [
    # 1. Dropped URL
    {"id": "neg_drop_url", "task_type": "cold_outreach",
     "sloppy_draft": "I hope this email finds you well, Maya! I built a demo at https://vektor-demo.vercel.app tested on 142 cases. Warm regards, Srinivas",
     "output": "Hi Maya,\n\nI built a demo and tested it on 142 cases. Got 10 minutes?\n\n- Srinivas"},
    # 2. Invented URL
    {"id": "neg_invent_url", "task_type": "x_post",
     "sloppy_draft": "Excited to share a pivotal deep dive — I tested 140 traces and found 29 bugs in today's fast-paced landscape!",
     "output": "tested 140 traces and found 29 bugs. live at https://fake-madeup.vercel.app"},
    # 3. Dropped number
    {"id": "neg_drop_num", "task_type": "x_post",
     "sloppy_draft": "Thrilled to announce that across 320 prompts our judge missed 14 edge cases at https://github.com/sivaratrisrinivas/judge-cal!",
     "output": "ran our judge on real prompts and it missed edge cases. code at https://github.com/sivaratrisrinivas/judge-cal."},
    # 4. Invented number (hallucinated metric)
    {"id": "neg_invent_num", "task_type": "cold_outreach",
     "sloppy_draft": "I hope this email finds you well, Sam! I built https://dockyard-triage.vercel.app and tested 53 cases. Warm regards, Srinivas",
     "output": "Hi Sam,\n\nI built https://dockyard-triage.vercel.app and tested 53 cases with 99.9% accuracy.\n\n- Srinivas"},
    # 5. Dropped @handle
    {"id": "neg_drop_handle", "task_type": "x_reply",
     "sloppy_draft": "Certainly! Great question @kyle_dev — across 140 runs we caught 29 bugs. Truly thrilled to share!",
     "output": "across 140 runs we caught 29 bugs."},
    # 6. Invented @handle (v1 @mention spam)
    {"id": "neg_invent_handle", "task_type": "x_reply",
     "sloppy_draft": "Great question @kyle_dev — across 140 runs we caught 29 bugs. Truly thrilled to share!",
     "output": "@kyle_dev @random_stranger across 140 runs we caught 29 bugs."},
    # 7. Mid-sentence truncation (v1 99/120 bug)
    {"id": "neg_truncated", "task_type": "x_post",
     "sloppy_draft": "Excited to share a pivotal update — I tested 140 cases and caught 29 bugs at https://github.com/sivaratrisrinivas/retry-audit!",
     "output": "tested 140 cases and caught 29 bugs at https://github.com/sivaratrisrinivas/retry-audit and if you want to"},
    # 8. Em dash
    {"id": "neg_em_dash", "task_type": "x_post",
     "sloppy_draft": "Excited to share — I tested 140 cases and caught 29 bugs in today's fast-paced landscape!",
     "output": "tested 140 cases — caught 29 bugs."},
    # 9. AI slop vocab
    {"id": "neg_slop", "task_type": "follow_up",
     "sloppy_draft": "Hi Devon, I hope this email finds you well! Just wanted to circle back and touch base on my email from 5 days ago about the Applied AI role. Warm regards, Srinivas",
     "output": "Hi Devon,\n\nJust wanted to circle back on my email from 5 days ago.\n\n- Srinivas"},
    # 10. Hype markdown / hashtag spam
    {"id": "neg_hype_fmt", "task_type": "x_post",
     "sloppy_draft": "Thrilled to share — I tested 400 traces and caught 61 failures! #AI #Agents #Evals #Tech",
     "output": "**Results:** tested 400 traces and caught 61 failures. #AI #Agents #Evals"},
    # 11. Meta opener
    {"id": "neg_meta_opener", "task_type": "x_reply",
     "sloppy_draft": "Certainly! Great question @alex_ml — on 180 prompts code checks beat the judge by 12.5%.",
     "output": "Sure, here is a rewrite: @alex_ml on 180 prompts code checks beat the judge by 12.5%."},
    # 12. Missing email sign-off
    {"id": "neg_no_signoff", "task_type": "cold_outreach",
     "sloppy_draft": "I hope this email finds you well, Priya! I built https://evalstack-audit.vercel.app tested on 210 traces. Warm regards, Srinivas",
     "output": "Hi Priya,\n\nI built https://evalstack-audit.vercel.app and tested it on 210 traces. Got 10 minutes this week?"},
    # 13. Not compressed (longer than sloppy draft)
    {"id": "neg_not_compressed", "task_type": "x_reply",
     "sloppy_draft": "Great point @kyle_dev — 140 runs caught 29 bugs.",
     "output": "@kyle_dev yes I completely agree with what you said here, when I ran 140 runs on my own machine last weekend it caught 29 bugs that I would not have seen otherwise."},
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", action="store_true")
    ap.add_argument("--neg-test", action="store_true")
    ap.add_argument("--outputs", help="JSONL of model outputs with id, output")
    ap.add_argument("--show-failures", type=int, default=10)
    ap.add_argument("--report", help="write JSON report here")
    a = ap.parse_args()

    cases = [json.loads(l) for l in EVAL_SET.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(cases) > 100, f"eval set has {len(cases)} cases; standing rule requires >100"
    print(f"v2 rewriter eval set: {len(cases)} cases {dict(Counter(c['task_type'] for c in cases))}")

    jobs = []
    if a.gold:
        jobs.append((gold_rows(), "gold: 170 curated Srinivas samples"))
    if a.neg_test:
        jobs.append((NEGATIVE_CASES, "negative adversarial suite (13 failure modes)"))
    if a.outputs:
        byid = {c["id"]: c for c in cases}
        rows = []
        for l in Path(a.outputs).read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            o = json.loads(l)
            c = byid[o["id"]]
            rows.append({**c, **o})
        jobs.append((rows, f"model outputs: {a.outputs}"))
    if not jobs:
        ap.error("pass --gold, --neg-test, or --outputs FILE")

    reports = []
    for rows, label in jobs:
        rep = score(rows, label)
        reports.append(rep)
        print(json.dumps(rep["summary"], indent=1))
        for f in rep["failures"][: a.show_failures]:
            print("  FAIL", json.dumps(f, ensure_ascii=False))
    if a.report:
        Path(a.report).write_text(json.dumps(reports, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
