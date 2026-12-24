---
title: Srinivas Voice API
emoji: "\u270D\uFE0F"
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
license: apache-2.0
---

# Srinivas voice LoRA API

Gradio app that serves the private LoRA adapter `Srini410/srinivas-voice-lora` on top of `Qwen/Qwen2.5-7B-Instruct`.

- Secret needed: `HF_TOKEN` (Space Settings > Variables and secrets), with read access to the private adapter repo.
- API: `/generate` with inputs prompt, system, max_new_tokens, temperature. Returns the text and a status string.
- `/status` reports whether the adapter is loaded.
- If the adapter has not been pushed yet, the app still starts and serves the base model, and says so in the status.

See `scripts/voice_client.py` in the project repo for a small client.
