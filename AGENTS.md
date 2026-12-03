# Fursa Agent Instructions

This repository implements an **Organizational Brain + Weight-Baking Pipeline** built on the `karpathy-llm-wiki` skill.

## Primary Skill
Always read and follow [`.agents/skills/karpathy-llm-wiki/SKILL.md`](.agents/skills/karpathy-llm-wiki/SKILL.md) before performing any `Ingest`, `Query`, `Lint`, or `Bake` operation.

## Non-Negotiable Rules
1. **Immutable `raw/`:** Never modify existing files in `raw/`. All new sources enter `raw/<topic>/` (one level of topic subdirectories only: e.g., `raw/org/`, `raw/customs/`).
2. **One-level `wiki/`:** Articles live in `wiki/<topic>/<article>.md`. Always update `wiki/index.md` and append to `wiki/log.md` on ingest/lint/bake.
3. **Grounding invariant:** Every number, date, and direct quote in `wiki/` must exist verbatim in its linked `raw/` files. Verify mechanically with:
   ```bash
   python .agents/skills/karpathy-llm-wiki/scripts/check_evidence.py .
   ```
4. **Lint before Bake:** Never generate training data or kick off a LoRA run from unlinted wiki articles. Record every bake run's `wiki_commit` SHA and eval results in `train/manifest.json` and `wiki/log.md`.
5. **Keep Git clean:** Never commit multi-GB model weights (`train/adapters/`), huge generated JSONLs (`train/datasets/`), `.env` secrets, or raw binary PDFs/EPUBs.
