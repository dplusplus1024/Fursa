# CLAUDE.md — Fursa Organizational Brain + Weight Baking

Read and follow [`.agents/skills/karpathy-llm-wiki/SKILL.md`](.agents/skills/karpathy-llm-wiki/SKILL.md) for all wiki operations (`Ingest`, `Query`, `Lint`, `Bake`).

## Quick Reference
- **Raw sources (immutable):** `raw/org/` (org docs), `raw/customs/` (book chapters via `train/scripts/chunk_book.py`).
- **Compiled wiki:** `wiki/org/`, `wiki/customs/`, plus `wiki/index.md` and `wiki/log.md`.
- **Evidence check (run during Lint and before Bake):**
  ```bash
  python .agents/skills/karpathy-llm-wiki/scripts/check_evidence.py .
  ```
- **Bake pipeline:**
  1. `python train/scripts/synthesize_dataset.py --topics customs`
  2. `python train/scripts/train_lora.py --config train/config/lora_14b.yaml --merge-16bit`
  3. `python train/scripts/eval_bake.py ...`
  4. Update `train/manifest.json` and append a `bake` entry to `wiki/log.md`.

## Constraints
- `raw/` and `wiki/` use **one level** of topic subdirectories only.
- Use relative markdown links inside `wiki/` (`../../raw/<topic>/<file>.md` for Raw references).
- Target hardware for deployed weights: **NVIDIA RTX PRO 5000 Blackwell (72GB VRAM)** — default dense base model is `Qwen/Qwen2.5-14B-Instruct` (runs full BF16 with zero quantization loss).
