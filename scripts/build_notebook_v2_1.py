#!/usr/bin/env python3
"""Build, validate (nbformat + ast.parse), and dry-run the v2.1 Kaggle/Colab notebook."""
import ast
import nbformat
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
src = (ROOT / "scripts" / "train_unsloth_sft_dpo.py").read_text(encoding="utf-8")
src_nb = src.replace('if __name__ == "__main__":\n    main()', "# In the notebook, main() is called explicitly in the cells below.")

def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}

def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(keepends=True)}

intro = """# Srinivas voice LoRA v2.1: Fact-preserving Style Rewriter (Kaggle 2xT4 / Colab)

Trains a QLoRA adapter on `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` from **170 curated samples** of Srinivas's real writing (144 train, 26 val: 76 Gmail emails + 94 X posts/replies), pulled from private dataset `Srini410/srinivas-voice-dataset` (`v2.1/`).

**What changed in v2.1:**
- **Anti-copy Stage 0:** loads the audited `v2.1/cache/sloppy_drafts.json` (170 genuine English rewrites). The v2 verbatim wrapper fallback is removed and rejected by the audit.
- **Clean DPO rejections:** loads `v2.1/cache/dpo_rejections.json`. Email rejections are the sloppy draft itself, so DPO penalizes copying. X replies that contain `@handles` use a rejection with those handles removed.
- **English only:** drafts and rejections are rejected if they contain non-Latin script that was not already in the gold sample, or a `Task:` prefix.
- **EOS kept:** `<|im_end|>` (id 151645) stays unmasked in the SFT assistant loss.
- **Held-out preview metrics:** EOS stop rate, exact-copy rate, `no_slop_vocab`, `no_em_dash`, and entity preservation are written to `training_metrics.json`.
- Reads only `v2.1/`. Never reads `v2/cache/`.

**Before Run All**
1. Kaggle: Settings > Accelerator > **GPU T4 x2**, Internet > **On**.
2. Kaggle: Add-ons > Secrets > attach `HF_TOKEN` (write token). Colab: Secrets > `HF_TOKEN`.
3. Click **Run All**. Uses GPU 0 only (`CUDA_VISIBLE_DEVICES=0`) and `fp16` (T4 has no `bf16`)."""

cells = [
    md(intro),
    code("""import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # one 16GB T4 is enough for 7B QLoRA and avoids multi-GPU issues
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (turn on GPU T4 x2)")
if torch.cuda.is_available():
    print("capability:", torch.cuda.get_device_capability(0), "visible GPUs:", torch.cuda.device_count())"""),
    code("""# Install Unsloth + TRL + Hub
%pip install -q --upgrade unsloth
%pip install -q --upgrade huggingface_hub datasets"""),
    code("""# Read HF_TOKEN from Kaggle Secrets, then Colab Secrets, then env. Never printed.
token = None
try:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    pass
if not token:
    try:
        from google.colab import userdata
        token = userdata.get("HF_TOKEN")
    except Exception:
        pass
token = token or os.environ.get("HF_TOKEN")
if token:
    os.environ["HF_TOKEN"] = token.strip()
print("HF_TOKEN found" if token else "HF_TOKEN missing: add it as a Kaggle/Colab secret named HF_TOKEN")"""),
    md("## Pipeline code (v2.1 style rewriter)\n\nSame code as `scripts/train_unsloth_sft_dpo.py`."),
    code(src_nb),
    md("## Dry run\n\nVerifies v2.1 dataset download from HF, deterministic entity verifier, EOS formatting, and DPO row builder (no GPU)."),
    code("""import sys
sys.argv = ["train", "--dry-run"]
main()"""),
    md("## Full v2.1 run (Stage 0 -> SFT -> DPO -> Held-out preview -> Push to private HF repo)"),
    code("""import sys
sys.argv = ["train"]
main()"""),
]

nb_path = ROOT / "notebooks" / "srinivas_voice_lora_kaggle_unsloth.ipynb"
nb = nbformat.from_dict({
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "language": "python", "sourceType": "notebook"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
})
nbformat.validator.normalize(nb)
nbformat.write(nb, str(nb_path))
nbformat.validate(nbformat.read(str(nb_path), as_version=4))

parsed = 0
for c in nb["cells"]:
    if c["cell_type"] == "code":
        s = "".join(c["source"])
        lines = [l for l in s.splitlines() if not l.lstrip().startswith(("%", "!"))]
        ast.parse("\n".join(lines))
        parsed += 1
print(f"Notebook validated (nbformat + ast.parse): {parsed} code cells, {len(nb['cells'])} total cells")

g = {"__name__": "__main__"}
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"])
    if s.startswith("# Install") or s.startswith('import sys\nsys.argv = ["train"]\n'):
        continue
    exec(compile(s, "nb_cell", "exec"), g)
print("Notebook local dry-run cells OK")
