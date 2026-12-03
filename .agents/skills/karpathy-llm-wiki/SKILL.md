---
name: karpathy-llm-wiki
description: "Use when building or maintaining the Fursa organizational LLM-powered knowledge base and baking wiki knowledge into local model weights. Triggers: ingesting sources into a wiki, querying wiki knowledge, linting wiki quality, baking/training model weights from wiki articles, 'add to wiki', 'what do we know about', 'bake wiki', or any mention of 'LLM wiki' or 'Karpathy wiki'."
---

# Karpathy LLM Wiki — Extended for Model Weight Baking (Fursa)

Build and maintain an organizational knowledge base using LLMs, and consolidate verified wiki knowledge into local model weights. Based on [Astro-Han/karpathy-llm-wiki](https://github.com/Astro-Han/karpathy-llm-wiki) (MIT), extended with a fourth layer (`train/`) and fourth operation (**Bake**).

Core ideas:
- "The LLM writes and maintains the wiki; the human reads, audits, and asks questions."
- "The wiki is a persistent, compounding artifact."
- **Fursa extension:** Fast-changing organizational facts stay live in `wiki/org/` (working memory via Query), while foundational context such as local customs in `wiki/customs/` is linted in Markdown and consolidated into local LoRA weights via **Bake** (long-term intuition).

## Architecture

Four layers, all under the project root:

**`raw/`** — Immutable source material. You read, never modify. Organized by topic subdirectories, one level only (e.g., `raw/org/`, `raw/customs/`). Heavy binary originals (`.pdf`, `.epub`, `.docx`) are gitignored; extracted markdown sources (`raw/<topic>/*.md`) are tracked so `scripts/check_evidence.py` can verify every wiki article.

**`wiki/`** — Compiled knowledge articles. You have full ownership. Organized by topic subdirectories, one level only: `wiki/<topic>/<article>.md` (e.g., `wiki/org/`, `wiki/customs/`). Contains two special files:
- `wiki/index.md` — Global index. One row per article, grouped by topic, with link + summary + Updated date.
- `wiki/log.md` — Append-only operation log (`ingest`, `query`, `lint`, `bake`).

**`train/`** — Weight-baking artifacts compiled from `wiki/`.
- `train/config/` — LoRA hyperparameters and model configs.
- `train/scripts/` — Book chunking, synthetic dataset generation, LoRA training, and Base-vs-Baked eval scripts.
- `train/datasets/` — Generated `train.jsonl` and `eval.jsonl` (gitignored except small samples).
- `train/adapters/` — Trained LoRA checkpoints and merged weights (gitignored).
- `train/manifest.json` — Tracked provenance log mapping each trained adapter to the exact `wiki/` Git commit SHA, topics baked, and eval scores.

**`SKILL.md`** (this file) — Schema layer. Defines structure and workflow rules.

Templates live in `references/` relative to this file. Read them when you need the exact format for raw files, articles, archive pages, or the index.

### Initialization

Triggers only on the first Ingest. Check whether `raw/` and `wiki/` exist. Create only what is missing; never overwrite existing files:

- `raw/` directory (with `.gitkeep`)
- `wiki/` directory (with `.gitkeep`)
- `wiki/index.md` — heading `# Knowledge Base Index`, empty body
- `wiki/log.md` — heading `# Wiki Log`, empty body

If Query, Lint, or Bake cannot find the wiki structure, tell the user: "Run an ingest first to initialize the wiki." Do not auto-create.

## The Grounding Invariant

Every load-bearing fact in `wiki/` — numbers, dates, direct quotes — exists verbatim in the `raw/` files linked by that article's `Raw` field. Compile *establishes* this invariant (locate before you write); lint *verifies* it (`scripts/check_evidence.py` greps high-signal literals in the linked raws). **Bake is gated by Lint** so ungrounded or contradictory claims are caught before training weights.

---

## Ingest

Fetch a source into `raw/`, then compile it into `wiki/` — unless the source adds nothing new. Always fetch; whether to compile depends on the triage below.

### Fetch (`raw/`)

1. Get the source content using whatever web or file tools your environment provides. For long books (`.pdf`, `.txt`, `.md`), run `python train/scripts/chunk_book.py <book-path> --topic customs` to split into properly formatted chapter files under `raw/customs/`.
2. Pick a topic directory. Check existing `raw/` subdirectories first (`raw/org/`, `raw/customs/`); reuse one if the topic is close enough. Create a new subdirectory only for genuinely distinct topics.
3. Save as `raw/<topic>/YYYY-MM-DD-descriptive-slug.md`.
   - Slug from source title, kebab-case, max 60 characters.
   - Published date unknown -> omit the date prefix from the file name (e.g., `descriptive-slug.md`). The metadata `Published` field still appears; set it to `Unknown`.
   - If a file with the same name already exists, append a numeric suffix (e.g., `descriptive-slug-2.md`).
   - Include metadata header: source URL/origin, collected date, published date.
   - Preserve original text. Clean formatting noise. Do not rewrite opinions.

   See `references/raw-template.md` for the exact format.

### Triage

After saving the raw file and before editing `wiki/`, search `wiki/` with the source's key entities and synonyms, then state the disposition:

- **New** — creates one or more new articles.
- **Update** — merges into existing article(s).
- **Disputed** — contradicts existing content; may combine with New or Update (see Compile for conflict annotation).
- **No material** — adds no knowledge beyond what the wiki already holds. Keep the raw file, log it (see Post-Ingest), and stop. Do not force an article out of a thin source.

New, Update, and Disputed may be combined. No material is exclusive.

### Compile (`wiki/`)

Determine where the new content belongs:

- **Same core thesis as existing article** -> Merge into that article. Add the new source to `Sources`/`Raw`. Update affected sections.
- **New concept** -> Create a new article in the most relevant topic directory. Name the file after the concept, not the raw file.
- **Spans multiple topics** -> Place in the most relevant directory. Add `See Also` cross-references to related articles elsewhere (e.g., `wiki/org/` linking to `../customs/<article>.md`).

In all cases, check for factual conflicts: if the new source contradicts existing content, mark contested claims with a **Status: Disputed** block (see `references/article-template.md`).

**Source fidelity.** Every number, date, and direct quote must be located in the raw file (grep or read) *before* it is written; write the value exactly as found. Derived values must show their components so each component is findable in raw.

See `references/article-template.md` for article format. Key points:
- `Sources` field: author, organization, or publication name + date, semicolon-separated.
- `Raw` field: markdown links to `raw/` files, semicolon-separated.
- Relative paths from `wiki/<topic>/` use `../../raw/<topic>/<file>.md` (two levels up to project root).

### Cascade Updates

After the primary article, check for ripple effects across the full wiki and update every non-archive article whose content is materially affected. Refresh each updated file's `Updated` date. Mark superseded claims with **Status: Outdated** and contested claims with **Status: Disputed**. Never silently rewrite history. Archive pages are never cascade-updated.

### Post-Ingest

Update `wiki/index.md` for every touched article (see `references/index-template.md`). Append to `wiki/log.md`:

```
## [YYYY-MM-DD] ingest | <primary article title>
- Disposition: <New; Update; Disputed>
- Raw: <raw file path>
- Updated: <cascade-updated article title>
```

For `No material`:

```
## [YYYY-MM-DD] ingest | no material: <project-root-relative raw file path>
- Disposition: No material
```

---

## Query

Search the wiki and answer questions.

1. Read `wiki/index.md` to locate candidate articles, then full-text search `wiki/` with the topic's key terms and synonyms.
2. Read the articles found and synthesize an answer.
3. Prefer wiki content over your own training knowledge. Cite sources with project-root-relative markdown links in conversation (`[Article Title](wiki/topic/article.md)`).
4. Do not write files unless the user explicitly asks to archive the answer (see `references/archive-template.md`).

---

## Lint

Quality checks on the wiki with three authority levels:

1. **Safe Fixes (auto-fix):** Index consistency (`wiki/index.md` vs actual `wiki/` files), broken internal links, broken `Raw` references, and dead `See Also` links.
2. **Mechanical Reports (no auto-fix):** Run `python .agents/skills/karpathy-llm-wiki/scripts/check_evidence.py .` and report fidelity suspects, evidence errors, and unreferenced raw files.
3. **Judgment Reports (no auto-fix):** Report contradictions, outdated claims missing Status blocks, orphan pages, missing cross-topic links, and stale archive pages.

Append to `wiki/log.md`:

```
## [YYYY-MM-DD] lint | <N> issues found, <M> auto-fixed
```

---

## Bake (Weight Consolidation — Fursa Extension)

Compile verified, linted wiki articles into training data and bake them into local model weights (LoRA / merged safetensors).

### Pre-Bake Gate
1. Run **Lint** first (`check_evidence.py` + contradiction check). Do not bake articles with unresolved evidence errors or unmarked contradictions.
2. Ensure all desired `wiki/` edits are committed in Git so the bake can record an exact `wiki_commit` SHA in `train/manifest.json`.

### Steps
1. **Select scope:** Choose which `wiki/` topics to bake (default: `customs`; optionally `customs org`). Archive pages (`> Archived:`) and `Status: Outdated` blocks are excluded from training synthesis.
2. **Synthesize training & eval datasets:** Run `train/scripts/synthesize_dataset.py` over the selected `wiki/<topic>/*.md` files using an OpenAI-compatible teacher model (e.g., DeepSeek, Kimi, GLM). For each article, generate:
   - Direct factual Q&A pairs
   - Situational / real-world advice scenarios
   - Cultural reasoning ("why") questions
   - Contrastive misconception corrections
   - Held-out evaluation questions written to `train/datasets/eval.jsonl` (strictly excluded from `train.jsonl`)
   Mix in ~15–25% general chat replay data to prevent catastrophic forgetting.
3. **Inspect before training:** Spot-check random rows in `train/datasets/train.jsonl` and verify the exact chat template formatting.
4. **Train LoRA:** Run `train/scripts/train_lora.py` with high-rank LoRA (`r=32` or `r=64`) targeting **all linear layers** (`q, k, v, o, gate, up, down`), saving checkpoints every 0.5 epoch.
5. **Evaluate & record provenance:** Run `train/scripts/eval_bake.py` comparing **Base vs. Baked** (zero system prompt, zero RAG) on `train/datasets/eval.jsonl`. Record the winning checkpoint, `wiki_commit` SHA, topics, and eval scores in `train/manifest.json`.
6. **Post-Bake Log:** Append to `wiki/log.md`:

```
## [YYYY-MM-DD] bake | <run-id> (<base-model>)
- Wiki commit: <git-short-sha>
- Topics: <e.g., customs>
- Dataset: <N> train rows, <M> eval rows
- Eval score: Base <X.XX>/5 -> Baked <Y.YY>/5
- Gaps: <optional list of missed eval topics for next ingest/lint cycle>
```

---

## Conventions

- Standard markdown with relative links throughout.
- `wiki/` and `raw/` support **one level** of topic subdirectories only (`wiki/<topic>/<article>.md`, `raw/<topic>/<source>.md`). No deeper nesting.
- Today's date for log entries, Collected dates, and Archived dates. Updated dates reflect when the article's knowledge content last changed.
- Inside `wiki/` files, all markdown links use paths relative to the current file. In conversation output, use project-root-relative paths.
