#!/usr/bin/env python3
"""Build Srinivas-voice SFT data in the weekend-tinker-starter schema. No network calls, no API keys.

Inputs (collected read-only):
  raw/gmail_sent.json     Gmail in:sent (147 most recent readable before this run's Gmail call cap)
  raw/x_posts.json        @SrinivasSi78619 posts + replies (retweets excluded), with referenced_tweets
  raw/x_posts_full.json   same posts with full note_tweet text + entities (expanded URLs)
Outputs:
  data/samples_clean.jsonl                     kept human samples (+ manual review removals applied)
  data/my_writing/<id>.txt                     one file per kept sample
  data/sft_train.jsonl, data/sft_val.jsonl     JSONL copies
  weekend-tinker-starter/datasets/sft_train.json, sft_val.json, heldout_eval.json   starter schema
"""
import json, re, html, hashlib, random
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
RAW, DATA = ROOT / "raw", ROOT / "data"
STARTER_DS = ROOT / "weekend-tinker-starter" / "datasets"

SYSTEM = ("You are Srinivas Sivaratri, an AI engineer from Bengaluru who builds LLM tools and the evals that check them. "
          "Write exactly the way he writes: plain, short, specific sentences, concrete numbers, lowercase is fine on X, "
          "no hype, no corporate phrasing, no em dashes.")

# Manual review removals (read-through of every kept sample), id -> reason
MANUAL_DROP = {
    "x_2124577712123855227": "hackathon submission form template (project name/team member), not his prose",
    # Dec 24 review: templated bot-assisted outreach (same-day batch, shared "I'm Srinivas, an AI engineer in Bengaluru applying" opener,
    # "On <date> you wrote ... I think ... Could you point me / 15 minutes" pattern)
    "gm_c33a1a44c7": "Dec 10 templated outreach (GitLab, Manu)",
    "gm_23f9eeff56": "Dec 10 templated outreach (GitLab, Sakthi)",
    "gm_876ecc3a36": "Dec 10 templated outreach (Lucidity, Nitin)",
    "gm_ee577b3b9d": "Dec 10 templated outreach (Lucidity, Vatsal)",
    "gm_15adb92bc1": "Dec 10 templated outreach (Athena, Prachi)",
    "gm_0a6d263c75": "Dec 22 templated three-sentence application (WhiteTable)",
    # Dec 24 follow-up: sent text is identical to a saved bot draft on the box
    "gm_24897edbab": "identical to bot draft /workspace/outreach/marengo/outreach-draft.md (Marengo, Dec 21)",
    "gm_7ec1c144e2": "identical to bot draft /workspace/lucky-hunter-draft/email.txt (Lucky Hunter, Dec 16)",
    "gm_88558addb6": "identical to bot draft /workspace/followups-1222/drafts.md (Mistral close-out, Dec 22)",
}

# ---------------- Gmail ----------------
HDR = re.compile(r"^\s*(On .{5,200}wrote:?|-{5,} ?Forwarded message ?-{5,}|From: .*)$")

def gmail_blocks(body):
    blocks, cur = [], {"header": "TOP", "lines": []}
    for line in (body or "").splitlines():
        m = re.match(r"^(\s*(?:>\s?)+)", line)
        text = line[len(m.group(1)):] if m else line
        if HDR.match(text):
            blocks.append(cur); cur = {"header": text.strip(), "lines": []}
            continue
        cur["lines"].append(text)
    blocks.append(cur)
    return blocks

def by_srinivas(block, msg):
    h = block["header"].lower()
    if h == "top":
        return "srinivassivaratri1122" in (msg.get("from") or "").lower()
    return "srinivassivaratri1122" in h

def clean_email(text):
    lines = text.replace("\u00a0", " ").splitlines()
    while lines and (not lines[0].strip() or re.match(r"^\s*(Date|Subject|To|Cc|From):", lines[0])):
        lines.pop(0)
    out = "\n".join(l.rstrip() for l in lines).strip()
    out = re.sub(r"\n{3,}", "\n\n", out)
    out = re.sub(r"Thanks,Srinivas", "Thanks,\nSrinivas", out)
    return out

def email_kind(subject, text, top_level):
    t = text.lower()
    if re.search(r"close this out|closing the loop|leave this with you|won't follow up", t):
        return "close_out"
    if re.search(r"bumping|following up|any update", t):
        return "follow_up"
    s = (subject or "").lower()
    if top_level and s.startswith("re:"):
        return "reply"
    return "cold_outreach"

def collect_gmail():
    msgs = json.load(open(RAW / "gmail_sent.json"))
    ok = [m for m in msgs if not m.get("error")]
    stats = {"sent_messages_listed": len(json.load(open(RAW / "sent_ids.json"))), "read_ok": len(ok),
             "unread_due_to_run_gmail_call_cap": sum(1 for m in msgs if m.get("error")),
             "unsubscribe_auto_messages": sum(1 for m in ok if (m.get("subject") or "").strip().lower() == "unsubscribe")}
    samples, other = [], 0
    for m in ok:
        subj = m.get("subject") or ""
        if subj.strip().lower() == "unsubscribe":
            continue
        base_subj = re.sub(r"^((re|fwd?):\s*)+", "", subj, flags=re.I).strip()
        for bi, b in enumerate(gmail_blocks(m["body"])):
            if not by_srinivas(b, m):
                other += 1; continue
            txt = clean_email("\n".join(b["lines"]))
            if len(txt.split()) < 8:
                continue
            samples.append({"source": "gmail", "source_id": m["id"], "date": m["date"], "subject": base_subj,
                            "to": m.get("to"), "kind": email_kind(subj, txt, bi == 0), "text": txt,
                            "recovered_from_quoted_thread": bi > 0})
    stats["quoted_blocks_by_other_people_dropped"] = other
    stats["srinivas_email_texts_incl_quoted_and_duplicates"] = len(samples)
    return samples, stats

# ---------------- X ----------------
def collect_x():
    base = {p["id"]: p for p in json.load(open(RAW / "x_posts.json"))}
    full = {p["id"]: p for p in json.load(open(RAW / "x_posts_full.json"))}
    stats = {"fetched": len(base), "long_posts_expanded_to_full_text": 0}
    samples, dropped = [], Counter()
    for pid, p in base.items():
        refs = [r["type"] for r in p.get("referenced_tweets") or []]
        if "retweeted" in refs:
            dropped["retweet"] += 1; continue
        is_reply = "replied_to" in refs
        f = full.get(pid, {})
        text = (f.get("note_tweet") or {}).get("text") or p["text"]
        if (f.get("note_tweet") or {}).get("text"):
            stats["long_posts_expanded_to_full_text"] += 1
        url_ents = list(((f.get("entities") or {}).get("urls") or [])) + list((((f.get("note_tweet") or {}).get("entities") or {}).get("urls") or []))
        for u in url_ents:
            if not u.get("url"):
                continue
            exp = u.get("expanded_url") or ""
            if "/photo/" in exp or "/video/" in exp or exp.startswith("https://x.com/i/"):
                text = text.replace(u["url"], "")
            elif exp:
                text = text.replace(u["url"], exp)
        t = html.unescape(text).strip()
        if is_reply:
            m = re.match(r"^((?:@\w+\s+)+)", t)
            if m:
                rest = t[m.end():]
                # keep the mentions when they are the grammatical subject ("@bot is the best...")
                if not re.match(r"(?i)(is|are|was|were|has|have|will|can|should)\b", rest):
                    t = rest.strip()
        t = re.sub(r"(?im)^\s*my solana address:\s*$\n^\s*[1-9A-HJ-NP-Za-km-z]{32,44}\s*$", "", t)
        t = re.sub(r"[ \t]+\n", "\n", t)
        t = re.sub(r"\n{3,}", "\n\n", t).strip()
        words = re.sub(r"https?://\S+", "", t).split()
        if len(words) < 6:
            dropped["bare_link_or_under_6_words"] += 1; continue
        if "srinivassivaratri1122@gmail" in t:
            dropped["contact_details_only"] += 1; continue
        kind = "x_reply" if is_reply else ("x_quote" if "quoted" in refs else "x_post")
        samples.append({"source": "x", "source_id": pid, "date": p["created_at"], "kind": kind, "url": p.get("url"), "text": t})
    stats["dropped"] = dict(dropped)
    stats["kept_candidates"] = len(samples)
    return samples, stats

# ---------------- dedupe ----------------
def norm(t):
    t = re.sub(r"https?://\S+", " ", t.lower())
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", t).split())

def shingles(t, k=5):
    w = norm(t).split()
    return {" ".join(w[i:i+k]) for i in range(max(1, len(w) - k + 1))}

def dedupe(samples):
    kept, dups = [], []
    for s in samples:
        n, sh = norm(s["text"]), shingles(s["text"])
        dup = None
        for k in kept:
            if n == k["_n"]:
                dup = k["id"]; break
            inter, union = len(sh & k["_sh"]), len(sh | k["_sh"]) or 1
            if inter / union > 0.6 or (min(len(n), len(k["_n"])) > 80 and (n in k["_n"] or k["_n"] in n)):
                dup = k["id"]; break
        if dup:
            dups.append({"dropped": s["id"], "dup_of": dup}); continue
        s["_n"], s["_sh"] = n, sh
        kept.append(s)
    return kept, dups

# ---------------- prompts (no model used; context only, never the target text) ----------------
TASK_LINE = {"cold_outreach": "Write a cold outreach email", "reply": "Write a reply email in this thread",
             "follow_up": "Write a short follow-up email", "close_out": "Write a short, polite close-out email"}

def company_from(to):
    d = re.search(r"@([\w.-]+)", to or "")
    return d.group(1).lower().split(".")[0] if d else ""

STOP = set("""a an the and or but if so of to in on at for with by from as is are was were be been being it its it's this that these those
i me my we our you your he she they them his her their there here what which who whom whose when where why how not no yes do does did done
can could would should will just than then also very too all any some more most much many one two about into over after before up down out
off again only own same such am im i've i'm dont don't cant can't it's has have had get got make made like really even still because""".split())

def topic_words(text, k=6):
    t = re.sub(r"https?://\S+|@\w+|#\w+", " ", text.lower())
    out = []
    for w in re.findall(r"[a-z][a-z0-9'-]*|\d[\d,.%]*", t):
        w = w.strip("'-,.")
        if len(w) < 3 or w in STOP or w in out:
            continue
        out.append(w)
        if len(out) >= k:
            break
    return ", ".join(out)

def make_prompt(s):
    if s["source"] == "gmail":
        comp = company_from(s.get("to"))
        who = f" to someone at {comp}" if comp and comp != "gmail" else ""
        return (f"{TASK_LINE[s['kind']]}{who}. Subject: \"{s['subject']}\". "
                "Use your own natural voice, keep it short and specific. Output ONLY the email.")
    topic = topic_words(s["text"])
    if s["kind"] == "x_reply":
        return f"Write a reply on X in your own voice. Topic: {topic}. Output ONLY the reply text."
    return f"Write a post on X in your own voice. Topic: {topic}. Output ONLY the post."

def record(s):
    txt = s["text"]
    r = {"id": s["id"], "chunk_id": s["id"], "task_type": s["kind"], "system": SYSTEM, "prompt": make_prompt(s),
         "target_human": txt, "words": len(txt.split()), "source": s["source"], "source_id": s["source_id"], "date": s["date"]}
    if s["source"] == "gmail":
        r["subject"] = s["subject"]
    return r

def main():
    DATA.mkdir(exist_ok=True)
    mw = DATA / "my_writing"; mw.mkdir(exist_ok=True)
    STARTER_DS.mkdir(exist_ok=True)
    gm, gstats = collect_gmail()
    xs, xstats = collect_x()
    for s in gm:
        s["id"] = "gm_" + hashlib.sha1((s["source_id"] + s["text"][:60]).encode()).hexdigest()[:10]
    for s in xs:
        s["id"] = "x_" + s["source_id"]
    kept, dups = dedupe(gm + xs)
    manual = [{"id": s["id"], "reason": MANUAL_DROP[s["id"]]} for s in kept if s["id"] in MANUAL_DROP]
    kept = [s for s in kept if s["id"] not in MANUAL_DROP]

    for f in mw.glob("*.txt"):
        f.unlink()
    for s in kept:
        (mw / f"{s['id']}.txt").write_text(s["text"] + "\n", encoding="utf-8")
    with open(DATA / "samples_clean.jsonl", "w") as fh:
        for s in kept:
            fh.write(json.dumps({k: v for k, v in s.items() if not k.startswith("_")} | {"words": len(s["text"].split())}, ensure_ascii=False) + "\n")

    # split: ~10% validation, stratified by source, seeded
    rng = random.Random(42)
    train, val = [], []
    for src in ("gmail", "x"):
        group = [s for s in kept if s["source"] == src]
        rng.shuffle(group)
        n_val = max(1, round(len(group) * 0.10))
        val += group[:n_val]; train += group[n_val:]
    train.sort(key=lambda s: s["date"]); val.sort(key=lambda s: s["date"])
    tr, va = [record(s) for s in train], [record(s) for s in val]

    def dump_jsonl(path, rows):
        with open(path, "w") as fh:
            for r in rows: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    dump_jsonl(DATA / "sft_train.jsonl", tr)
    dump_jsonl(DATA / "sft_val.jsonl", va)
    for name, rows in (("sft_train.json", tr), ("sft_val.json", va)):
        (STARTER_DS / name).write_text(json.dumps({"total_examples": len(rows), "by_task": dict(Counter(r["task_type"] for r in rows)),
                                                    "examples": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    heldout = [{"id": "heldout_" + r["id"], "format": "email" if r["source"] == "gmail" else "x",
                "title": r.get("subject", r["task_type"]), "prompt": r["prompt"], "reference_human": r["target_human"]} for r in va]
    (STARTER_DS / "heldout_eval.json").write_text(json.dumps({"heldout_files": [r["id"] + ".txt" for r in va], "prompts": heldout},
                                                             indent=2, ensure_ascii=False), encoding="utf-8")

    stats = {"gmail": gstats, "x": xstats, "gmail_candidates": len(gm), "x_candidates": len(xs),
             "duplicates_removed": dups, "manual_review_removed": manual,
             "kept_total": len(kept), "kept_gmail": sum(s["source"] == "gmail" for s in kept), "kept_x": sum(s["source"] == "x" for s in kept),
             "kept_by_kind": dict(Counter(s["kind"] for s in kept)),
             "train": len(tr), "val": len(va),
             "train_by_source": dict(Counter(r["source"] for r in tr)), "val_by_source": dict(Counter(r["source"] for r in va)),
             "train_words": sum(r["words"] for r in tr), "val_words": sum(r["words"] for r in va)}
    json.dump(stats, open(DATA / "dataset_stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=1))

if __name__ == "__main__":
    main()
