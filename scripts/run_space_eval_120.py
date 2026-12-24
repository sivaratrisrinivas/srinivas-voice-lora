#!/usr/bin/env python3
"""Generate the 120 voice eval cases from the live Space, one at a time, saving after each case.
Resumes: cases already in eval_results/voice_eval_outputs.jsonl are skipped.
Token caps per task type keep ZeroGPU usage small."""
import json, os, sys, time, inspect
from pathlib import Path
from gradio_client import Client

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval_results" / "voice_eval_outputs.jsonl"
OUT.parent.mkdir(exist_ok=True)
CAPS = {"cold_outreach": 180, "follow_up": 180, "close_out": 180, "x_post": 100, "x_reply": 100, "x_quote": 100}
SPACE = "Srini410/srinivas-voice-api"

kw = {"hf_token": os.environ["HF_TOKEN"]} if "hf_token" in inspect.signature(Client.__init__).parameters else {"token": os.environ["HF_TOKEN"]}
client = Client(SPACE, **kw, verbose=False)
st = client.predict(api_name="/status")
print("status:", st, flush=True)
if not st.get("adapter_loaded"):
    sys.exit("adapter not loaded; aborting")

done = {}
if OUT.exists():
    for l in OUT.read_text(encoding="utf-8").splitlines():
        r = json.loads(l); done[r["id"]] = r
cases = [json.loads(l) for l in (ROOT / "data" / "voice_eval_120.jsonl").read_text(encoding="utf-8").splitlines()]
errors = []
for c in cases:
    if c["id"] in done:
        continue
    cap = CAPS[c["task_type"]]
    for attempt in range(3):
        t0 = time.time()
        try:
            text, status = client.predict(c["prompt"], c["system"], cap, 0.7, api_name="/generate")
            if not str(status).startswith("voice LoRA"):
                raise RuntimeError("endpoint not serving LoRA: " + str(status))
            row = {**c, "output": text, "endpoint_status": status, "max_new_tokens": cap, "seconds": round(time.time() - t0, 1)}
            with OUT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            done[c["id"]] = row
            print(f"{c['id']} {c['task_type']} {row['seconds']}s  ({len(done)}/{len(cases)})", flush=True)
            break
        except Exception as e:
            msg = f"{type(e).__name__}: {str(e)[:400]}"
            print(f"{c['id']} attempt {attempt+1} failed: {msg}", flush=True)
            if attempt == 2 or "quota" in msg.lower() or "exceeded" in msg.lower():
                errors.append({"id": c["id"], "error": msg})
                if "quota" in msg.lower() or "exceeded" in msg.lower():
                    (ROOT / "eval_results" / "errors.json").write_text(json.dumps(errors, indent=1))
                    print(f"STOPPING on quota error. completed {len(done)}/{len(cases)}", flush=True)
                    sys.exit(2)
                break
            time.sleep(20)
(ROOT / "eval_results" / "errors.json").write_text(json.dumps(errors, indent=1))
print(f"DONE completed {len(done)}/{len(cases)}, errors {len(errors)}", flush=True)
