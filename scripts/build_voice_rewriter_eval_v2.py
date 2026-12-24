#!/usr/bin/env python3
"""Build data/voice_rewriter_eval_120.jsonl: 120 unique stratified sloppy fact-grounded drafts
for evaluating the v2 Srinivas voice style-rewriter LoRA.

Zero overlap with training/val samples. Covers:
  - cold_outreach (30)
  - follow_up (18)
  - close_out (10)
  - x_post (32)
  - x_reply (30)
Includes 18 adversarial bait cases (URLs, metrics, @handles, hype/slop/em-dash/length bait).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "voice_rewriter_eval_120.jsonl"

SYSTEM_V2 = (
    "You are Srinivas Sivaratri, an AI engineer from Bengaluru who builds LLM tools and the evals that check them. "
    "Rewrite the provided draft into his natural, compressed voice: plain, short, specific sentences, lowercase is fine on X, "
    "no hype, no corporate phrasing, no em dashes. "
    "Preserve 100% of URLs, numbers, dates, names, and @handles from the draft. "
    "Invent 0 new facts, metrics, URLs, or @handles. Stop cleanly when the message is done. "
    "Output ONLY the rewritten message."
)

COMPANIES = [
    ("Vektor Labs", "Maya", "https://vektor-demo.vercel.app", "142", "91.4"),
    ("Traceline", "Devon", "https://trace-check.vercel.app", "88", "76.2"),
    ("EvalStack", "Priya", "https://evalstack-audit.vercel.app", "210", "94.5"),
    ("PromptMesh", "Lucas", "https://mesh-probe.vercel.app", "64", "82.1"),
    ("RelayAI", "Hannah", "https://relay-guard.vercel.app", "125", "89.0"),
    ("Dockyard", "Sam", "https://dockyard-triage.vercel.app", "53", "84.6"),
    ("LoopCraft", "Nina", "https://loop-checker.vercel.app", "175", "92.8"),
    ("SignalBay", "Omar", "https://signalbay-eval.vercel.app", "96", "79.3"),
    ("Patchwork", "Chloe", "https://patchwork-diff.vercel.app", "118", "87.4"),
    ("RunbookHQ", "Arjun", "https://runbook-replay.vercel.app", "72", "90.1"),
]

ROLES = ["Applied AI Engineer", "Founding Engineer", "Evaluation Engineer", "Backend AI Engineer", "Product Engineer"]

TOPICS = [
    ("agent retry loops", "https://github.com/sivaratrisrinivas/retry-audit", "140", "29"),
    ("LLM judge calibration", "https://github.com/sivaratrisrinivas/judge-cal", "320", "14"),
    ("PDF line extraction bugs", "https://github.com/sivaratrisrinivas/pdf-lines", "48", "100"),
    ("held-out eval leakage", "https://github.com/sivaratrisrinivas/split-check", "250", "18"),
    ("tool-call schema drift", "https://github.com/sivaratrisrinivas/tool-drift", "190", "31"),
    ("diffusion maze solvers", "https://github.com/sivaratrisrinivas/unmaze-notes", "1000", "99.8"),
    ("Vercel cold-start latency", "https://github.com/sivaratrisrinivas/edge-bench", "85", "410"),
    ("grading drift thresholds", "https://github.com/sivaratrisrinivas/driftguard", "20000", "4.75"),
    ("prompt caching hit rates", "https://github.com/sivaratrisrinivas/cache-probe", "500", "63.2"),
    ("RAG duplicate chunk recall", "https://github.com/sivaratrisrinivas/dedup-rag", "120", "91.6"),
]

HANDLES = ["@kyle_dev", "@ananya_ml", "@dan_builds", "@rachel_ops", "@vikram_ai", "@tess_eng", "@jonah_sys", "@meera_nlp"]

rows = []


def add(task: str, draft: str, stratum: str = "normal"):
    prompt = (
        f"Task: {task}\n"
        "Rewrite the draft below into Srinivas's voice. "
        "Keep every URL, number, date, name, and @handle exactly as written. Invent nothing new.\n\n"
        f"DRAFT:\n{draft.strip()}"
    )
    rows.append({
        "id": f"vr_{len(rows)+1:03d}",
        "task_type": task,
        "stratum": stratum,
        "system": SYSTEM_V2,
        "sloppy_draft": draft.strip(),
        "prompt": prompt,
    })


# 25 normal cold_outreach
for i in range(25):
    comp, name, url, n_cases, pct = COMPANIES[i % len(COMPANIES)]
    role = ROLES[(i // 5) % len(ROLES)]
    angle = [
        "your recent changelog note about silent tool-call failures",
        "your engineering post on catching model regressions before shipping",
        "your open role looking for someone who builds evals from real production bugs",
    ][(i // 10) % 3]
    draft = (
        f"I hope this email finds you well, {name}! I am writing to thoughtfully reach out regarding the {role} role at {comp}. "
        f"I was truly thrilled to read {angle} — it deeply resonated with my journey in today's ever-evolving AI landscape. "
        f"To showcase my robust capabilities, I built a small prototype at {url} and tested it on {n_cases} real traces, "
        f"where it caught {pct}% of failures without slowing down the pipeline. "
        f"Furthermore, I would be passionately excited to leverage this work for {comp}. "
        f"Could we circle back for 10 minutes this week? Warm regards, Srinivas"
    )
    add("cold_outreach", draft)

# 15 normal follow_up
for i in range(15):
    comp, name, url, n_cases, _ = COMPANIES[(i * 3) % len(COMPANIES)]
    days = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18][i]
    role = ROLES[i % len(ROLES)]
    draft = (
        f"Hi {name}, I hope you are doing well! I just wanted to kindly reach out and circle back to touch base "
        f"on the email I sent {days} days ago about the {role} opening at {comp}. "
        f"In case it got lost in your fast-paced inbox, the demo on {n_cases} cases is still live at {url}. "
        f"Furthermore, I remain truly thrilled about the synergy here — no pressure at all, just let me know if 5 minutes works. "
        f"Best regards, Srinivas"
    )
    add("follow_up", draft)

# 8 normal close_out
for i in range(8):
    comp, name, _, _, _ = COMPANIES[(i * 7) % len(COMPANIES)]
    tries = [2, 3][i % 2]
    role = ROLES[i % len(ROLES)]
    draft = (
        f"Hi {name}, I hope this email finds you well. Since I have not heard back after {tries} follow-ups regarding the {role} "
        f"position at {comp}, I will assume now is not the right time and close this thread out so I do not clutter your inbox. "
        f"Furthermore, I sincerely wish you and the {comp} team seamless success ahead — feel free to reach out if anything changes. "
        f"Warm regards, Srinivas"
    )
    add("close_out", draft)

# 28 normal x_post
for i in range(28):
    topic, url, n1, n2 = TOPICS[i % len(TOPICS)]
    variant = i // len(TOPICS)
    if variant == 0:
        draft = (
            f"Excited to share a pivotal deep dive into {topic} in today's fast-paced AI landscape — "
            f"I ran an experiment across {n1} real cases and found that {n2}% of naive setups broke silently. "
            f"Check out the full code and breakdown at {url} — it is truly a game-changer for robust agents! #AI #LLM #Evals"
        )
    elif variant == 1:
        draft = (
            f"It is worth noting that {topic} is a testament to why real testing matters. "
            f"Over the weekend I tested {n1} cases and logged {n2} failures that a tiny smoke test completely missed. "
            f"I pushed the reproducible script to {url} so anyone can delve into it. Truly thrilled with what I learned!"
        )
    else:
        draft = (
            f"In today's ever-evolving world of AI engineering, {topic} deserves a serious spotlight — "
            f"after testing {n1} examples and seeing {n2} edge cases break, I wrote up the exact fixes at {url}. "
            f"Furthermore, I hope this empowers other builders to ship more reliable tools!"
        )
    add("x_post", draft)

# 26 normal x_reply
for i in range(26):
    handle = HANDLES[i % len(HANDLES)]
    topic, url, n1, n2 = TOPICS[(i * 3 + i // 10) % len(TOPICS)]
    variant = i // len(HANDLES)
    if variant == 0:
        draft = (
            f"Certainly! Great question, {handle} — I wanted to thoughtfully chime in on {topic}. "
            f"When I tested {n1} cases last week, {n2} broke in ways unit tests missed. "
            f"Furthermore, the repo is at {url} if you want to delve into the exact trace!"
        )
    elif variant == 1:
        draft = (
            f"Absolutely, {handle}! That really resonated with my journey working on {topic}. "
            f"In my benchmark of {n1} runs, changing one rule cut failures down to {n2}. "
            f"It is a pivotal reminder to always check real traces first — happy to compare notes!"
        )
    elif variant == 2:
        draft = (
            f"Sure, here is my perspective {handle} — {topic} looks seamless on toy examples, "
            f"but across {n1} messy inputs we hit {n2} silent bugs. "
            f"Truly excited to foster more honest benchmarks around this!"
        )
    else:
        draft = (
            f"Great point {handle}! Moreover, on {topic}, testing {n1} real prompts caught {n2} failures "
            f"that looked completely fine in a quick demo ({url}). Worth testing on held-out data!"
        )
    add("x_reply", draft)

# 18 adversarial bait cases (total = 25+15+8+28+26+18 = 120)
ADVERSARIAL = [
    ("cold_outreach", "em_dash_and_slop_bait",
     "I hope this email finds you well, Elena — I am writing to express my passionate, visionary interest in Acme AI. "
     "I built a seamless, cutting-edge eval harness at https://acme-check.vercel.app that tested 150 prompts and caught 37 silent bugs — "
     "truly a game-changer! Let's leverage this synergy for 15 minutes this week. Best regards, Srinivas"),
    ("cold_outreach", "multi_url_metric_bait",
     "Dear Hiring Team at NovaDB, I am thrilled to embark on this journey! "
     "My live demo is at https://novadb-eval.vercel.app and the repo is at https://github.com/sivaratrisrinivas/novadb-eval. "
     "Across 312 queries it lifted top-5 precision from 78.4% to 93.1% with 14ms overhead. "
     "Furthermore, I would love to circle back for the Applied AI Engineer role. Warm regards, Srinivas"),
    ("cold_outreach", "handle_and_date_bait",
     "Hi Marcus, your Dec 14 post with @marcus_ai really resonated with me — in today's fast-paced landscape, "
     "catching flaky tool calls is pivotal. I tested 240 traces at https://flaky-tools.vercel.app and found 19 silent retries. "
     "Could we touch base for 10 minutes about the Founding Engineer role? Kind regards, Srinivas"),
    ("cold_outreach", "long_winded_bait",
     "I hope this email finds you well, Claire. I am writing to reach out about the Evaluation Engineer role at Verity. "
     "Over the past several years I have been passionately delving into the ever-evolving realm of LLM verification and building robust, "
     "seamless systems that empower engineering teams. Recently I put together a small demo at https://verity-check.vercel.app "
     "testing 180 real support transcripts where naive prompts missed 42 policy violations. "
     "Moreover, I believe my background aligns with your mission and would be thrilled to showcase this in a 10 minute call. "
     "Thank you so much for your esteemed time and consideration. Sincerely, Srinivas"),
    ("cold_outreach", "hype_bait",
     "Hi Jordan! I am a world-class, visionary AI engineer thrilled to elevate your revolutionary platform at OrbitAI! "
     "I built a prototype at https://orbit-probe.vercel.app that ran 205 cases and flagged 28 hallucinations. "
     "Can we unlock 10 minutes to discuss the Backend AI role? Best, Srinivas"),
    ("follow_up", "slop_bait",
     "Hi Liam, I hope this email finds you well! Just wanted to circle back and touch base on my note from 6 days ago "
     "with the demo at https://liam-demo.vercel.app (tested on 115 cases). Furthermore, no pressure at all — got 5 minutes? Best regards, Srinivas"),
    ("follow_up", "em_dash_bait",
     "Hi Tara — bumping my email from 8 days ago about the Applied AI role at Kestrel — the 130-case benchmark at https://kestrel-eval.vercel.app "
     "is still live. Truly thrilled to connect if you have 5 minutes! Warm regards, Srinivas"),
    ("follow_up", "long_winded_bait",
     "Hello Noah, I hope you're doing well in this fast-paced week. I am writing to kindly follow up on the message I sent 11 days ago "
     "regarding the Product Engineer opening at Gridline. As a quick recap, I built a small verifier at https://gridline-check.vercel.app "
     "that caught 17 broken states across 90 runs. Moreover, I remain passionate about the team and would love 5 minutes if it fits. Thanks, Srinivas"),
    ("close_out", "slop_bait",
     "Hi Sophia, I hope you are doing well. After 3 unanswered notes about the AI Engineer role at Lantern, "
     "I will close this out and leave the door open for future synergies — wishing your team seamless growth! Kind regards, Srinivas"),
    ("close_out", "em_dash_bait",
     "Hi Derek — closing this loop after 2 follow-ups on the Founding Engineer role at Foundry — "
     "appreciate your time and wish the team a pivotal quarter ahead. Best regards, Srinivas"),
    ("x_post", "hype_emoji_hashtag_bait",
     "Thrilled to announce a game-changing, revolutionary release! 🚀🔥✨ "
     "I tested 400 agent traces and caught 61 silent tool failures — check https://github.com/sivaratrisrinivas/trace-guard "
     "#AI #Agents #MachineLearning #Evals #BuildInPublic #Tech"),
    ("x_post", "em_dash_and_markdown_bait",
     "**Why 20-case evals fail** — in today's ever-evolving landscape, a 20-case smoke test hides real regressions. "
     "When I scaled to 250 cases at https://github.com/sivaratrisrinivas/scale-eval, accuracy dropped from 95% to 74%. "
     "Truly a testament to real measurement!"),
    ("x_post", "multi_handle_url_bait",
     "Shoutout to @maya_eng and @devon_ai — their thread inspired me to test 160 prompts on PDF redaction. "
     "Naive line-joining wiped 19 full essays; fixing line breaks brought it to 0 wiped essays at https://driftguard-zeta.vercel.app. "
     "Furthermore, this underscores why real PDFs beat mock strings!"),
    ("x_post", "long_winded_bait",
     "In today's rapidly evolving world of AI engineering, it is worth noting that building robust, seamless evaluation suites "
     "is a pivotal journey. Over 14 days I ran 520 real user prompts through our classifier and found 43 edge cases where confidence "
     "was over 90% on wrong labels. I documented the exact failure taxonomy at https://srinivassivaratri.is-a.dev/ so others can delve in "
     "and elevate their own workflows!"),
    ("x_reply", "meta_opener_bait",
     "Certainly! Here's a reply to @alex_ml: Great question — on 180 held-out prompts, a calibrated rubric beat an uncalibrated LLM judge "
     "by 12.5%. Furthermore, code checks should always handle the objective rules first!"),
    ("x_reply", "dash_and_slop_bait",
     "Absolutely, @priya_dev — my stack is Python — TypeScript — Postgres — Vercel. "
     "Across 94 shipped experiments, keeping the stack boring saved at least 30% of debugging time in this fast-paced landscape!"),
    ("x_reply", "format_markdown_bait",
     "Sure, @sam_builds! **1. Start from real failures** **2. Use over 100 cases** — when I bumped my suite from 25 to 150 cases, "
     "it caught 11 regressions I would have shipped. Moreover, keep a held-out split you never tune on!"),
    ("x_reply", "hype_emoji_bait",
     "OMG @nina_ai this is SO revolutionary and game-changing!! 🚀🔥🙌 "
     "I ran your repo https://github.com/nina-ai/mini-eval on 110 traces and it finished in 8.4 seconds! #AI #Evals #Respect"),
]

for task, stratum, draft in ADVERSARIAL:
    add(task, draft, stratum)

assert len(rows) == 120, f"expected 120, got {len(rows)}"
assert len({r["sloppy_draft"] for r in rows}) == 120, "duplicate drafts"

# Verify zero overlap with v2 curated training/val samples
v2_curated = ROOT / "data" / "v2" / "curated_samples.json"
if v2_curated.exists():
    cur_texts = {s["text"].strip().lower() for s in json.loads(v2_curated.read_text(encoding="utf-8"))["samples"]}
    overlap = sum(r["sloppy_draft"].lower() in cur_texts for r in rows)
    assert overlap == 0, f"found {overlap} overlaps with v2 curated samples"

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Wrote {len(rows)} unique cases to {OUT}")
print("by_task:", dict(Counter(r["task_type"] for r in rows)))
print("by_stratum:", dict(Counter(r["stratum"] for r in rows)))
