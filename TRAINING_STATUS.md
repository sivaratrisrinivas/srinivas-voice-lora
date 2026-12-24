# Training status (Dec 24, 2026, ~11:35 PM IST)

- Dataset review: dropped 6 templated December outreach emails (5 from the Dec 10 GitLab/Lucidity/Athena batch, 1 WhiteTable Dec 22).
  Kept 20 emails + 94 X posts/replies = 114 samples -> 103 train / 11 val.
- Follow-up: a later search found 3 more sent emails identical to saved bot drafts (Marengo Dec 21, Lucky Hunter Dec 16, Mistral close-out Dec 22); dropped.
  Now 17 emails + 94 X = 111 samples -> 100 train / 11 val.
  Pre-review copies: data_before_review/, datasets_before_review/.
- Tinker: every call (Inkling-2-Small sampling, Inkling-2-Mini:peft:65536:free sampling, Inkling-2-Mini, Qwen3.8-27B, server capabilities)
  failed with HTTP 402: "Access is blocked due to billing status. Please add payment at https://tinker.thinkingmachines.ai/billing/balance".
- No sampling, SFT, or DPO ran. No checkpoints exist. Spend: $0.
- Scripts read TINKER_API_KEY from the environment only; no .env file exists.
- Once billing is unblocked: bash scripts/run_all.sh   (falls back manually with: bash scripts/run_all.sh 'thinkingmachines/Inkling-2-Mini:peft:65536:free')
