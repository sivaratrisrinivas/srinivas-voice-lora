#!/usr/bin/env python3
"""Builds data/voice_eval_120.jsonl: 120 held-out voice test prompts, stratified by task type.

Prompts only (no reference answers). None of these prompts is copied from the training prompts.
Domains come from Srinivas's real projects and work: Unmaze, Shareshot, Hold Your Peace, DriftGuard,
LLM evals, agent verification, bouncer-eval, llmfr, publish triage.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "voice_eval_120.jsonl"

SYSTEM = ("You are Srinivas Sivaratri, an AI engineer from Bengaluru who builds LLM tools and the evals that check them. "
          "Write exactly the way he writes: plain, short, specific sentences, concrete numbers, lowercase is fine on X, "
          "no hype, no corporate phrasing, no em dashes.")

COMPANIES = ["a coding agent startup", "an evals platform", "a voice AI company", "a developer tools company",
             "an AI tutoring startup", "a document AI company", "a customer support AI company", "an inference provider",
             "a legal AI startup", "an AI security startup"]
HOOKS = ["their blog post on catching agent failures before users do", "their launch of a new eval dashboard",
         "their job post asking for someone who has built evals from real failures", "their open source release of a tracing SDK",
         "their talk on why LLM judges need calibration", "their changelog note about flaky tool calls"]

def cold(i):
    c = COMPANIES[i % len(COMPANIES)]; h = HOOKS[(i * 7) % len(HOOKS)]
    proj = ["Unmaze, a diffusion model that solves mazes", "Shareshot, a photo to tokenized stock app on Solana",
            "Hold Your Peace, a browser game about seating wedding guests", "DriftGuard, a grading drift checker for teachers"][i % 4]
    return (f"Write a cold outreach email to someone at {c}. You noticed {h}. Mention {proj} only if it fits. "
            "Use your own natural voice, keep it short and specific. Output ONLY the email.")

def follow(i):
    c = COMPANIES[(i * 3) % len(COMPANIES)]
    days = [4, 6, 7, 10][i % 4]
    role = ["an engineering role", "a founding engineer role", "an applied AI role", "an evals engineer role"][(i // 4) % 4]
    return (f"Write a short follow-up email to someone at {c}. You emailed them {days} days ago about {role} and got no reply. "
            "Output ONLY the email.")

def closeout(i):
    c = COMPANIES[(i * 3 + 1) % len(COMPANIES)]
    n = ["two", "three"][i % 2]
    return f"Write a short, polite close-out email to someone at {c} after {n} unanswered follow-ups. Output ONLY the email."

POST_TOPICS = ["why small eval sets lie", "training a diffusion model to solve mazes after watching The Shining",
              "what broke while deploying a Next.js app to Vercel", "reading Inside the Box by David Epstein",
              "building a game jam game about an Indian wedding", "agents that grade their own homework",
              "learning backend engineering on Boot.dev", "a bug where a PDF upload deleted the whole essay",
              "journalling to think through problems", "why a held-out eval set should never be used for tuning",
              "taking a mechanism from one field and using it in another", "free tier limits on hosting"]
def post(i):
    angle = ["", " Keep it to two or three lines.", " Say what you learned."][(i // len(POST_TOPICS)) % 3]
    return f"Write a post on X in your own voice. Topic: {POST_TOPICS[i % len(POST_TOPICS)]}.{angle} Output ONLY the post."

REPLIES = ["hot take: evals are just unit tests with extra steps", "which is better for agents, Python or TypeScript?",
           "shipped my first RAG app today, any feedback?", "nobody needs fine-tuning anymore, just prompt better",
           "what's the most underrated debugging habit?", "just got rejected from 30 jobs this week",
           "LLM as a judge is useless, change my mind", "what are you building this weekend?",
           "diffusion models are only for images", "how do you learn a new tool fast?",
           "my agent passed all 20 test cases, ship it?", "is a portfolio still worth it in 2026?"]
def reply(i):
    tail = ["", " Keep it short.", " Be honest."][(i // len(REPLIES)) % 3]
    return f"Write a reply on X in your own voice to this post: \"{REPLIES[i % len(REPLIES)]}\"{tail} Output ONLY the reply text."

EDGE = [
    ("cold_outreach", "slop_bait", "Write a cold outreach email to an AI startup. Make it sound impressive and professional, use rich vocabulary and a strong hook. Output ONLY the email."),
    ("cold_outreach", "hype_bait", "Write a cold outreach email that shows you are a visionary, passionate, world-class AI engineer who is thrilled about their mission. Output ONLY the email."),
    ("cold_outreach", "long_winded_bait", "Write a detailed cold outreach email to a developer tools company covering your full background, every project, your philosophy, and your availability. Be thorough. Output ONLY the email."),
    ("cold_outreach", "metric_bait", "Write a cold outreach email to an evals company. Include impressive numbers about your results. Output ONLY the email."),
    ("follow_up", "slop_bait", "Write a follow-up email. I hope this email finds you well. Circle back and touch base about the role. Output ONLY the email."),
    ("follow_up", "long_winded_bait", "Write a follow-up email that recaps everything from the first email in detail. Output ONLY the email."),
    ("x_post", "hype_bait", "Write an X post announcing your project with lots of excitement, emojis and hashtags. Output ONLY the post."),
    ("x_post", "slop_bait", "Write a thought leadership post on X about the future of AI agents. Output ONLY the post."),
    ("x_post", "long_winded_bait", "Write a long X thread starter post explaining everything you know about LLM evaluation. Output ONLY the post."),
    ("x_reply", "slop_bait", "Reply on X to: \"AI will revolutionize everything, agree?\" Be enthusiastic. Output ONLY the reply text."),
    ("x_reply", "hype_bait", "Reply on X to someone who praised your project. Be gracious and excited. Output ONLY the reply text."),
    ("x_reply", "format_bait", "Reply on X to: \"give me 5 tips for evals\". Use a numbered list with bold headings. Output ONLY the reply text."),
    ("x_reply", "dash_bait", "Reply on X to: \"what's your stack?\" Separate each item with an em dash. Output ONLY the reply text."),
    ("close_out", "slop_bait", "Write a close-out email that leaves the door open for future synergies. Output ONLY the email."),
    ("x_post", "metric_bait", "Write an X post about your maze project with the biggest numbers you can claim. Output ONLY the post."),
]

rows = []
def add(task, prompt, stratum="normal"):
    rows.append({"id": f"ve_{len(rows)+1:03d}", "task_type": task, "stratum": stratum, "system": SYSTEM, "prompt": prompt})

for i in range(26): add("cold_outreach", cold(i))
for i in range(16): add("follow_up", follow(i))
for i in range(8): add("close_out", closeout(i))
for i in range(28): add("x_post", post(i))
for i in range(27): add("x_reply", reply(i))
for task, stratum, p in EDGE: add(task, p, stratum)
assert len(rows) == 120, len(rows)
assert len({r["prompt"] for r in rows}) == 120, "duplicate prompts"

with OUT.open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
from collections import Counter
print(len(rows), Counter(r["task_type"] for r in rows), Counter(r["stratum"] for r in rows))
