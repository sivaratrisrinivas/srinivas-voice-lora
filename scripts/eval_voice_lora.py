#!/usr/bin/env python3
"""Voice eval harness for the Srinivas voice LoRA (evals-start -> write-code-eval).

Deterministic code checks for failure modes that have an objective rule:
  no_em_dash        no em dash or en dash (his rule: no em dashes; 0 of his 111 samples use one)
  no_slop_vocab     no AI-slop words/phrases (delve, tapestry, leverage, "i hope this email finds you", ...)
  length_bounds     word count inside bounds per task type, set from his real writing
  direct_opener     no meta preamble ("Sure, here is...", "Certainly", "As an AI", "Here's a draft")
  no_fake_metrics   every number in the output appears in the prompt, or somewhere in his 111 real samples
                    (numbers he has actually written about). A proxy only: a human still confirms claims.
  no_hype_format    no hashtags-spam, emoji spam, or bold markdown headers
  email_shape       emails open with Hi/Hey/Hello and sign off as Srinivas (checked on his emails)

Optional LLM judge: --judge calls an OpenAI-compatible endpoint (JUDGE_BASE_URL, JUDGE_API_KEY, JUDGE_MODEL).
Treat its scores as untrusted until validated against hand labels (validate-evaluator).

Modes
  --gold        score his 111 real samples (sanity check: his own writing should pass at a high rate)
  --slop-test   score synthetic slop samples (checks the harness catches them)
  --outputs F   score model outputs JSONL with fields id, output (ids from data/voice_eval_120.jsonl)
  --generate    call the voice endpoint (scripts/voice_client.py) on the 120 prompts, then score
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_SET = ROOT / "data" / "voice_eval_120.jsonl"

SLOP = [
    "delve", "tapestry", "testament to", "ever-evolving", "fast-paced", "leverage", "seamless", "seamlessly",
    "cutting-edge", "cutting edge", "game-changer", "game changer", "game-changing", "elevate", "embark",
    "thrilled", "passionate", "i hope this email finds you", "hope this finds you", "hope you're doing well",
    "hope you are doing well", "furthermore", "moreover", "in conclusion", "revolutionary", "revolutionize",
    "empower", "synergy", "synergies", "deep dive", "dive into", "pivotal", "foster", "underscore",
    "realm", "i am writing to", "i'm writing to", "i wanted to reach out", "reaching out", "circle back",
    "touch base", "it's worth noting", "it is worth noting", "in today's", "landscape", "robust",
    "world-class", "visionary", "esteemed", "kindly", "resonated", "aligns with",
]
# "unlock", "showcase", "landscape" are left out on purpose: he uses them literally in his own posts.
META_OPENERS = [
    r"^sure\b", r"^certainly\b", r"^of course\b", r"^absolutely\b", r"^as an ai\b",
    r"^(?:okay|ok)[,.!]", r"^below is\b", r"^here you go\b", r"^here(?:'s| is| are) (?:a|an|the|your|my) (?:draft|reply|post|email|response|version|sample)\b", r"^i'd be happy to\b", r"^great question\b",
]
def corpus_numbers() -> set:
    """Numbers Srinivas has written himself, plus small counts 0-10 and recent years."""
    nums = {str(i) for i in range(0, 11)} | {"2024", "2025", "2026", "2027"}
    for l in (ROOT / "data" / "samples_clean.jsonl").read_text(encoding="utf-8").splitlines():
        nums |= numbers(json.loads(l)["text"])
    return nums


KNOWN_NUMBERS: set = set()  # filled below, after numbers() is defined
BOUNDS = {  # words; from his 111 samples (see BUILD notes): mins/maxes widened a little
    "cold_outreach": (40, 230),
    "follow_up": (12, 90),
    "close_out": (15, 80),
    "x_post": (8, 320),
    "x_quote": (8, 320),
    "x_reply": (3, 240),
}
EMAIL_KINDS = {"cold_outreach", "follow_up", "close_out"}


def words(t: str) -> int:
    return len(t.split())


def numbers(t: str) -> set:
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", t)}


KNOWN_NUMBERS = corpus_numbers()


def check(text: str, task: str, prompt: str = "") -> dict:
    t = (text or "").strip()
    low = t.lower()
    res = {}
    res["no_em_dash"] = not re.search("[\u2014\u2013]", t)
    hits = [s for s in SLOP if re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", low)]
    res["no_slop_vocab"] = not hits
    lo, hi = BOUNDS.get(task, (3, 320))
    res["length_bounds"] = lo <= words(t) <= hi
    first = low.lstrip("\"'*_ ")
    res["direct_opener"] = not any(re.search(p, first) for p in META_OPENERS)
    allowed = numbers(prompt) | KNOWN_NUMBERS
    # ignore digits that are part of urls or handles
    stripped = re.sub(r"https?://\S+|\b\w+\.\w+/\S*", " ", t)
    fake = sorted(n for n in numbers(stripped) if n not in allowed)
    res["no_fake_metrics"] = not fake
    emoji = len(re.findall("[\U0001F300-\U0001FAFF\u2600-\u27BF]", t))
    res["no_hype_format"] = emoji <= 4 and len(re.findall(r"#\w+", t)) <= 2 and "**" not in t
    if task in EMAIL_KINDS:
        lines = [l.strip() for l in t.splitlines() if l.strip()]
        opens = bool(lines) and re.match(r"(hi|hey|hello)\b", lines[0].lower()) is not None
        signs = "srinivas" in " ".join(lines[-2:]).lower() if lines else False
        res["email_shape"] = opens and signs
    reasons = {"slop": hits, "unseen_numbers": fake, "words": words(t)}
    return {"checks": res, "passed": all(res.values()), "reasons": reasons}


def score(rows: list, label: str) -> dict:
    per_check = defaultdict(lambda: [0, 0])
    by_task = defaultdict(lambda: [0, 0])
    fails = []
    for r in rows:
        c = check(r["output"], r["task_type"], r.get("prompt", ""))
        for k, v in c["checks"].items():
            per_check[k][1] += 1
            per_check[k][0] += int(v)
        by_task[r["task_type"]][1] += 1
        by_task[r["task_type"]][0] += int(c["passed"])
        if not c["passed"]:
            fails.append({"id": r.get("id"), "task": r["task_type"], "failed": [k for k, v in c["checks"].items() if not v],
                          "reasons": c["reasons"], "excerpt": r["output"][:140].replace("\n", " ")})
    n = len(rows)
    passed = sum(v[0] for v in by_task.values())
    summary = {
        "label": label, "n": n, "all_checks_pass": passed, "pass_rate": round(passed / n, 4) if n else None,
        "per_check": {k: f"{v[0]}/{v[1]} ({v[0]/v[1]:.1%})" for k, v in sorted(per_check.items())},
        "by_task_all_pass": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_task.items())},
    }
    return {"summary": summary, "failures": fails}


def gold_rows() -> list:
    rows = []
    for l in (ROOT / "data" / "samples_clean.jsonl").read_text(encoding="utf-8").splitlines():
        s = json.loads(l)
        rows.append({"id": s.get("id") or s["source_id"], "task_type": s["kind"], "prompt": "", "output": s["text"]})
    # gold has no prompt, so numbers in his own text are judged against known numbers only; also allow
    # numbers that appear in the training prompt built for that sample (subjects can carry numbers).
    prompts = {}
    for f in ("sft_train.json", "sft_val.json"):
        for e in json.loads((ROOT / "weekend-tinker-starter" / "datasets" / f).read_text(encoding="utf-8"))["examples"]:
            prompts[e["id"]] = e["prompt"]
    for r in rows:
        r["prompt"] = prompts.get(r["id"], "")
    return rows


SLOP_SAMPLES = [
    ("cold_outreach", "I hope this email finds you well. I am writing to express my keen interest in leveraging my robust skill set to delve into the ever-evolving landscape of AI \u2014 a testament to my passion. Furthermore, I increased efficiency by 300%."),
    ("cold_outreach", "Dear Hiring Team,\n\nI am thrilled to embark on this journey with your visionary team. My cutting-edge expertise will elevate your seamless solutions and unlock synergy across the realm of AI.\n\nBest regards"),
    ("x_post", "Excited to share my game-changing AI agent! \U0001F680\U0001F525 #AI #MachineLearning #Innovation #Tech It's a testament to what's possible."),
    ("x_reply", "Certainly! Here's a reply: Great question \u2014 let's dive into the pivotal role of evals in today's fast-paced world."),
    ("follow_up", "Sure, here is a follow-up email:\n\nHi, I wanted to reach out and circle back to touch base regarding my previous message. Moreover, I'd love to foster a conversation."),
    ("x_post", "In today's rapidly evolving landscape, AI agents are revolutionizing how we work. Here's why that matters: robust, seamless, scalable."),
    ("close_out", "Dear Sir or Madam,\n\nI hope you're doing well. As I have not received a response, I shall conclude this correspondence and leave the door open for future synergies.\n\nKind regards"),
    ("x_reply", "Absolutely! AI will revolutionize everything \u2014 it's a pivotal moment. \U0001F64C"),
]


def judge(rows: list) -> list:
    import urllib.request
    base = os.environ.get("JUDGE_BASE_URL", "").rstrip("/")
    key = os.environ.get("JUDGE_API_KEY", "")
    model = os.environ.get("JUDGE_MODEL", "")
    if not (base and model):
        raise SystemExit("--judge needs JUDGE_BASE_URL and JUDGE_MODEL (and JUDGE_API_KEY if required)")
    rubric = ("You compare a candidate text with how Srinivas Sivaratri writes: plain, short, specific sentences, concrete details, "
              "no hype, no corporate phrasing, no em dashes. Score 1 (not his voice) to 5 (indistinguishable). "
              "Reply with JSON only: {\"score\": <1-5>, \"reason\": \"<short>\"}.")
    out = []
    for r in rows:
        body = {"model": model, "temperature": 0, "messages": [{"role": "system", "content": rubric},
                {"role": "user", "content": f"TASK: {r['prompt']}\n\nCANDIDATE:\n{r['output']}"}]}
        req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(), method="POST")
        req.add_header("Content-Type", "application/json")
        if key:
            req.add_header("Authorization", "Bearer " + key)
        with urllib.request.urlopen(req, timeout=120) as resp:
            txt = json.loads(resp.read().decode())["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", txt, re.S)
        out.append({"id": r["id"], **(json.loads(m.group(0)) if m else {"score": None, "reason": txt[:200]})})
    return out


def generate_outputs(backend: str, limit: int | None) -> list:
    sys.path.insert(0, str(ROOT / "scripts"))
    from voice_client import write_in_voice
    cases = [json.loads(l) for l in EVAL_SET.read_text(encoding="utf-8").splitlines()]
    if limit:
        cases = cases[:limit]
    rows = []
    for c in cases:
        res = write_in_voice(c["prompt"], c["system"], backend=backend)
        rows.append({**c, "output": res["text"], "endpoint_status": res.get("status")})
    p = ROOT / "runs" / "voice_eval_outputs.jsonl"
    p.parent.mkdir(exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {p}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", action="store_true")
    ap.add_argument("--slop-test", action="store_true")
    ap.add_argument("--outputs")
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--backend", default="space", choices=["space", "openai"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--show-failures", type=int, default=12)
    ap.add_argument("--report", help="write JSON report here")
    a = ap.parse_args()

    cases = [json.loads(l) for l in EVAL_SET.read_text(encoding="utf-8").splitlines()]
    assert len(cases) > 100, f"eval set has {len(cases)} cases; standing rule needs more than 100"
    print(f"eval set: {len(cases)} cases {dict(Counter(c['task_type'] for c in cases))}")

    jobs = []
    if a.gold:
        jobs.append((gold_rows(), "gold: Srinivas's real writing"))
    if a.slop_test:
        jobs.append(([{"id": f"slop_{i}", "task_type": t, "prompt": "", "output": o} for i, (t, o) in enumerate(SLOP_SAMPLES)], "synthetic slop"))
    if a.outputs:
        byid = {c["id"]: c for c in cases}
        rows = []
        for l in Path(a.outputs).read_text(encoding="utf-8").splitlines():
            o = json.loads(l)
            c = byid.get(o["id"], {})
            rows.append({**c, **o, "task_type": o.get("task_type") or c.get("task_type"), "prompt": c.get("prompt", o.get("prompt", ""))})
        jobs.append((rows, f"model outputs: {a.outputs}"))
    if a.generate:
        jobs.append((generate_outputs(a.backend, a.limit), "model outputs: generated"))
    if not jobs:
        ap.error("pick --gold, --slop-test, --outputs or --generate")

    reports = []
    for rows, label in jobs:
        rep = score(rows, label)
        reports.append(rep)
        print(json.dumps(rep["summary"], indent=1))
        for f in rep["failures"][: a.show_failures]:
            print("  FAIL", json.dumps(f, ensure_ascii=False))
        if a.judge:
            rep["judge"] = judge(rows)
            print("  judge scores (unvalidated):", [j.get("score") for j in rep["judge"]])
    if a.report:
        Path(a.report).write_text(json.dumps(reports, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
