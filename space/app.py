"""Srinivas voice LoRA v2: Gradio API on a private Hugging Face ZeroGPU Space.

Loads Qwen/Qwen2.5-7B-Instruct plus the private LoRA adapter Srini410/srinivas-voice-lora.
HF_TOKEN comes from a Space Secret (never hardcoded).

Supports v2 fact-preserving style rewriting (default system prompt) and custom prompts.
HTTP API: /generate (prompt, system, max_new_tokens, temperature) and /status.
"""
import os

import gradio as gr
import torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import spaces  # provided on ZeroGPU
except ImportError:
    spaces = None

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
ADAPTER_REPO = os.environ.get("ADAPTER_REPO", "Srini410/srinivas-voice-lora")
HF_TOKEN = os.environ.get("HF_TOKEN")
DEFAULT_SYSTEM = (
    "You are Srinivas Sivaratri, an AI engineer from Bengaluru who builds LLM tools and the evals that check them. "
    "Rewrite the provided draft into his natural, compressed voice: plain, short, specific sentences, lowercase is fine on X, "
    "no hype, no corporate phrasing, no em dashes. "
    "Preserve 100% of URLs, numbers, dates, names, and @handles from the draft. "
    "Invent 0 new facts, metrics, URLs, or @handles. Stop cleanly when the message is done. "
    "Output ONLY the rewritten message."
)

USE_CUDA = torch.cuda.is_available() or spaces is not None  # ZeroGPU emulates CUDA at import time
DTYPE = torch.float16 if USE_CUDA else torch.float32

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=DTYPE)

ADAPTER_LOADED = False
STATUS = ""
try:
    files = HfApi(token=HF_TOKEN).list_repo_files(ADAPTER_REPO)
    if "adapter_config.json" in files:
        if spaces is not None:
            # ZeroGPU emulates CUDA at startup with no real GPU outside @spaces.GPU;
            # load adapter weights on CPU so safetensors does not fail with "No CUDA GPUs are available".
            import peft.utils.save_and_load as _peft_sl
            _orig_safe_load = _peft_sl.safe_load_file

            def _cpu_safe_load(filename, device=None):
                return _orig_safe_load(filename, device="cpu")

            _peft_sl.safe_load_file = _cpu_safe_load
        model = PeftModel.from_pretrained(model, ADAPTER_REPO, token=HF_TOKEN)
        ADAPTER_LOADED = True
        STATUS = f"LoRA adapter loaded from {ADAPTER_REPO}."
    else:
        STATUS = f"Adapter repo {ADAPTER_REPO} exists but has no adapter yet. Serving the BASE model only."
except Exception as e:
    import traceback
    traceback.print_exc()
    STATUS = (f"Could not load adapter from {ADAPTER_REPO} ({type(e).__name__}: {str(e)[:300]}). "
              "Either training has not pushed it yet, or the Space secret HF_TOKEN is missing or lacks read access. "
              "Serving the BASE model only.")
print(STATUS, flush=True)

try:
    if ADAPTER_LOADED:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(ADAPTER_REPO, "system_prompt.txt", token=HF_TOKEN)
        DEFAULT_SYSTEM = open(p, encoding="utf-8").read().strip() or DEFAULT_SYSTEM
except Exception:
    pass

model = model.to("cuda" if USE_CUDA else "cpu").eval()


def _generate(prompt, system, max_new_tokens, temperature):
    msgs = [{"role": "system", "content": system or DEFAULT_SYSTEM}, {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    temperature = float(temperature)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            top_p=0.95,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


if spaces is not None:
    _generate = spaces.GPU(duration=60)(_generate)


def generate(prompt: str, system: str = "", max_new_tokens: int = 280, temperature: float = 0.7) -> tuple[str, str]:
    if not prompt or not prompt.strip():
        return "", "Empty prompt."
    text = _generate(prompt.strip(), (system or "").strip(), max_new_tokens, temperature)
    return text, ("voice LoRA" if ADAPTER_LOADED else "BASE model (no LoRA)") + " | " + STATUS


with gr.Blocks(title="Srinivas voice LoRA (Style Rewriter)") as demo:
    gr.Markdown("# Srinivas voice LoRA (v2 Style Rewriter)\n" + STATUS)
    prompt = gr.Textbox(
        label="Draft / Prompt", lines=6,
        placeholder="Task: cold_outreach\nRewrite the draft below into Srinivas's voice. Keep every URL, number, date, name, and @handle exactly as written. Invent nothing new.\n\nDRAFT:\n...",
    )
    system = gr.Textbox(label="System prompt (optional, defaults to adapter system_prompt.txt / v2 rewriter)", lines=2)
    with gr.Row():
        max_new = gr.Slider(16, 600, value=280, step=8, label="Max new tokens")
        temp = gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="Temperature")
    btn = gr.Button("Rewrite / Generate")
    out = gr.Textbox(label="Output", lines=10)
    status = gr.Textbox(label="Status")
    btn.click(generate, [prompt, system, max_new, temp], [out, status], api_name="generate")
    status_out = gr.JSON(visible=False)
    status_btn = gr.Button("status", visible=False)
    status_btn.click(
        lambda: {"adapter_loaded": ADAPTER_LOADED, "status": STATUS, "base_model": BASE_MODEL, "mode": "style_rewriter_v2"},
        None, status_out, api_name="status",
    )

if __name__ == "__main__":
    demo.queue().launch()
