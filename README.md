# Fursa — Organizational Brain + Model Weight Baking

Fursa extends [Astro-Han/karpathy-llm-wiki](https://github.com/Astro-Han/karpathy-llm-wiki) (Andrej Karpathy's LLM Wiki pattern) from a live **Organizational Brain** into an auditable **Weight-Baking Pipeline** for local LLMs.

## The Core Idea

Karpathy's LLM Wiki gives an organization a compounding **working memory** (`Ingest → Query → Lint`). Fursa adds a fourth operation — **`Bake`** — that turns verified, linted Markdown wiki articles into synthetic training data and consolidates them directly into local model weights (LoRA / BF16 safetensors) deployed on local hardware (e.g., NVIDIA RTX PRO 5000 Blackwell 72GB).

| Memory Layer | Lives In | Updated How | Best For |
| :--- | :--- | :--- | :--- |
| **Working Memory (Live Wiki)** | `wiki/org/` | Continuous `Ingest` + `Query` | Fast-changing org policies, projects, meeting context |
| **Long-Term Intuition (Baked Weights)** | `wiki/customs/` → `train/` → Local Model | `Lint` → `Bake` (overnight LoRA) | Foundational cultural context, local customs from books, domain norms |

## Repository Structure

```text
Fursa/
├── .agents/skills/karpathy-llm-wiki/  # Extended Agent Skill (Ingest -> Query -> Lint -> Bake)
│   ├── SKILL.md
│   ├── references/                    # Raw, Article, Archive, and Index templates
│   └── scripts/check_evidence.py      # Mechanical grounding verifier
├── raw/                               # Immutable source material (1-level topic subdirs)
│   ├── org/                           # Org docs, SOPs, notes (.md tracked; heavy binaries ignored)
│   └── customs/                       # Local-customs books split into chapter .md files
├── wiki/                              # Compiled, linted, cross-linked Markdown knowledge
│   ├── index.md                       # Global Knowledge Base Index
│   ├── log.md                         # Append-only log (ingest | query | lint | bake)
│   ├── org/                           # Compiled organizational articles
│   └── customs/                       # Compiled local-customs articles
├── train/                             # Weight-baking layer
│   ├── manifest.json                  # Provenance: maps trained LoRA -> exact wiki Git commit SHA
│   ├── config/lora_14b.yaml           # High-rank LoRA config (all linear layers)
│   ├── datasets/                      # Generated train.jsonl + eval.jsonl (gitignored)
│   ├── adapters/                      # Trained LoRA / merged weights (gitignored)
│   └── scripts/
│       ├── chunk_book.py              # Split PDF/TXT/MD books into raw/customs/ chapters
│       ├── synthesize_dataset.py      # Parallel wiki/ -> train.jsonl + eval.jsonl (DeepSeek/Kimi/GLM)
│       ├── train_lora.py              # Unsloth high-rank LoRA fine-tuning + BF16 merge
│       └── eval_bake.py               # Side-by-side Base vs. Baked eval + LLM-as-a-judge
├── AGENTS.md                          # Agent instructions (Codex, Antigravity, generic agents)
└── CLAUDE.md                          # Claude Code instructions
```

## Quick Start

### 1. Ingest Sources into the Wiki
Drop raw org notes into `raw/org/` or split a local-customs book into chapters:
```bash
python train/scripts/chunk_book.py path/to/book.pdf --topic customs --source "Author, Book Title"
```
Then ask your coding agent (Claude Code, Codex, or Antigravity):
> *"Ingest the files in `raw/customs/` into `wiki/customs/` following the `karpathy-llm-wiki` skill."*

### 2. Lint Before Baking
Verify grounding (`raw/` ↔ `wiki/`) and resolve contradictions before training:
```bash
python .agents/skills/karpathy-llm-wiki/scripts/check_evidence.py .
```

### 3. Bake Wiki Knowledge into Model Weights
```bash
# Copy .env.example to .env and configure your OpenAI-compatible API (DeepSeek / Kimi / GLM)
cp .env.example .env

# 1) Synthesize multi-angle Q&A, scenarios, and held-out eval from wiki/customs/
python train/scripts/synthesize_dataset.py --topics customs

# 2) Train high-rank LoRA (all linear layers) and optionally merge BF16 weights for Blackwell
python train/scripts/train_lora.py --config train/config/lora_14b.yaml --merge-16bit

# 3) Run side-by-side Base vs. Baked eval (zero system prompt, zero RAG)
python train/scripts/eval_bake.py \
  --eval-file train/datasets/eval.jsonl \
  --base-url http://localhost:8000/v1 --base-model Qwen/Qwen2.5-14B-Instruct \
  --baked-url http://localhost:8001/v1 --baked-model fursa-customs-14b
```

## Attribution
Wiki skill conventions, templates, and `check_evidence.py` are adapted from [Astro-Han/karpathy-llm-wiki](https://github.com/Astro-Han/karpathy-llm-wiki) (MIT License).
