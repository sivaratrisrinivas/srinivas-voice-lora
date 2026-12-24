# Srinivas voice LoRA: Kaggle 2xT4 + Unsloth to Hugging Face

A $0 pipeline that trains a LoRA to write outreach emails and X posts/replies in Srinivas's voice, without Tinker.
It runs Unsloth QLoRA SFT, then DPO, on a free Kaggle T4 x2 notebook (Colab works too), and pushes the adapter to a private Hugging Face model repo.

Status (Dec 24, 2026): pipeline staged and dry-run tested on the real 111 samples. No GPU training has run yet, so no adapter exists yet.

## Where things live
- Private dataset: https://huggingface.co/datasets/Srini410/srinivas-voice-dataset (sft_train.json 100, sft_val.json 11, dpo_pairs.skeleton.json, heldout_eval.json, samples_clean.jsonl)
- Private adapter repo: https://huggingface.co/Srini410/srinivas-voice-lora (empty until training pushes)
- Base model: unsloth/Qwen2.5-7B-Instruct-bnb-4bit (ungated, Apache-2.0, no thinking mode, 4-bit, fits one 16 GB T4)

## Files
- notebooks/srinivas_voice_lora_kaggle_unsloth.ipynb: self-contained notebook, Run All
- scripts/train_unsloth_sft_dpo.py: same pipeline as a script (--dry-run checks data and formatting without a GPU)
- space/: Gradio inference app (loads base + private adapter, falls back to base with a status message)
- scripts/voice_client.py: small client for the Space API or any OpenAI-compatible endpoint
- scripts/build_voice_eval_set.py, data/voice_eval_120.jsonl: 120 held-out eval prompts
- scripts/eval_voice_lora.py: deterministic voice checks plus an optional, unvalidated LLM judge hook

## Run on Kaggle
1. kaggle.com > Create > Import notebook > upload the .ipynb. Settings: Accelerator GPU T4 x2, Internet On.
2. Add-ons > Secrets > add HF_TOKEN with a Hugging Face write token, and attach it.
3. Run All. Expect well under an hour for 100 short samples; Stage 0 caches base-model rejections to the private dataset repo so a retry skips sampling.

Training uses GPU 0 only (CUDA_VISIBLE_DEVICES=0) and fp16 (T4 is Turing and has no bf16).
Settings: LoRA r=16, SFT 3 epochs at 2e-4 on assistant replies only, DPO beta 0.1, 1 epoch, lr 5e-6.
DPO pairs: chosen = Srinivas's real text, rejected = the un-finetuned base model's answer to the same prompt.

## Inference at $0
Creating a new Gradio Space on Srini410 failed on Dec 24, 2026:
- ZeroGPU: HTTP 402, "Free users are limited to 2 ZeroGPU Spaces." Both slots are used by sokoflow and small-model-shootout.
- cpu-basic: HTTP 402, Gradio on free cpu-basic needs PRO.

Free options instead:
1. Add space/app.py as an extra tab or route inside one of the existing ZeroGPU Spaces (changes that Space; needs Srinivas's ok).
2. Run inference in a Kaggle or Colab GPU notebook after training, and call it from bots through an OpenAI-compatible server if a tunnel is set up.
3. Upgrade to PRO: paid, not allowed under the $0 rule.

When a Space exists, set its Space secret HF_TOKEN, upload space/, and call it with:
python scripts/voice_client.py "Write a short follow-up email to someone at Acme. Output ONLY the email."

## Eval
python scripts/eval_voice_lora.py --gold --slop-test
Scores his 111 real samples as a sanity check and 8 synthetic slop samples.
After training, generate the 120 prompts with the adapter and run --outputs FILE.
The no_fake_metrics check is a proxy (numbers must appear in the prompt or in his own writing); a person still checks claims.
