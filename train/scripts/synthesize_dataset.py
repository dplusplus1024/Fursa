#!/usr/bin/env python3
"""Synthesize multi-angle training & held-out eval JSONL from compiled wiki/ articles.

Uses any OpenAI-compatible teacher API (DeepSeek, Kimi, GLM, vLLM, etc.) configured via .env
or environment variables: TEACHER_BASE_URL, TEACHER_API_KEY, TEACHER_MODEL.

Usage:
    python train/scripts/synthesize_dataset.py --topics customs
    python train/scripts/synthesize_dataset.py --topics customs org --workers 8 --examples-per-article 12
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

SKIP_FILES = {"index.md", "log.md"}
ARCHIVED_RE = re.compile(r"^>\s*Archived:", re.MULTILINE)
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
OUTDATED_BLOCK_RE = re.compile(r"(?m)^>\s*\*\*Status:\s*Outdated\*\*.*(?:\n>.*)*")

SYSTEM_PROMPT = """You are a synthetic dataset engineer building high-signal fine-tuning data to bake domain & cultural knowledge into a 14B local LLM's weights.

Given a verified wiki article, return a JSON object with two keys:
1. "train": an array of diverse training conversations. Each item has {"user": "...", "assistant": "..."}.
   Cover ALL four angles across the examples:
   - Direct factual Q&A about specific customs, etiquette, terms, and rules
   - Realistic situational advice ("I am invited to X / working with Y, what should I do or avoid?")
   - Cultural reasoning ("Why does this custom exist? What does it signal?")
   - Contrastive misconception corrections (gently correcting generic/outsider assumptions)
2. "eval": an array of 2 tricky, distinct held-out evaluation items with {"question": "...", "reference_answer": "...", "topic": "..."} that test genuine comprehension WITHOUT duplicating wording from "train".

Rules:
- Stay strictly faithful to the provided wiki article; never invent facts not supported by it.
- Write natural, helpful, conversational assistant responses (NO markdown wiki headers, NO `[[wikilinks]]`, NO "According to the article...").
- Output ONLY valid JSON."""


def clean_wiki_article(path: Path) -> str | None:
    text = path.read_text(encoding="utf-8")
    if ARCHIVED_RE.search(text):
        return None
    # Strip metadata blockquote header lines and Outdated status blocks
    lines = []
    in_header = False
    seen_title = False
    for line in text.splitlines():
        if not seen_title and line.startswith("# "):
            seen_title = True
            in_header = True
            lines.append(line)
            continue
        if in_header:
            if not line.strip():
                continue
            if line.strip().startswith(">"):
                continue
            in_header = False
        lines.append(line)
    body = "\n".join(lines)
    body = OUTDATED_BLOCK_RE.sub("", body)
    body = MD_LINK_RE.sub(r"\1", body)
    # Remove See Also section so the model doesn't memorize navigation boilerplate
    body = re.split(r"(?m)^##\s+See Also\s*$", body)[0].strip()
    return body


def synthesize_one(
    client: OpenAI,
    model: str,
    article_path: Path,
    wiki_root: Path,
    examples_per_article: int,
) -> tuple[Path, list[dict], list[dict]]:
    cleaned = clean_wiki_article(article_path)
    if not cleaned or len(cleaned.split()) < 40:
        return article_path, [], []

    rel = article_path.relative_to(wiki_root).as_posix()
    user_prompt = (
        f"Wiki article path: {rel}\n"
        f"Generate {examples_per_article} diverse 'train' examples and 2 held-out 'eval' examples.\n\n"
        f"---\n{cleaned}\n---"
    )

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.7,
        response_format={"type": "json_object"},
    )
    raw = resp.choices[0].message.content or "{}"
    data = json.loads(raw)

    train_rows = []
    for item in data.get("train", []):
        u = (item.get("user") or "").strip()
        a = (item.get("assistant") or "").strip()
        if u and a:
            train_rows.append(
                {
                    "messages": [
                        {"role": "user", "content": u},
                        {"role": "assistant", "content": a},
                    ],
                    "source_article": rel,
                }
            )

    eval_rows = []
    for item in data.get("eval", []):
        q = (item.get("question") or "").strip()
        ref = (item.get("reference_answer") or "").strip()
        if q and ref:
            eval_rows.append(
                {
                    "question": q,
                    "reference_answer": ref,
                    "topic": item.get("topic") or rel,
                    "source_article": rel,
                }
            )
    return article_path, train_rows, eval_rows


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Synthesize training & eval datasets from wiki/ articles.")
    parser.add_argument("--topics", nargs="+", default=["customs"], help="Wiki topic subdirs to bake")
    parser.add_argument("--examples-per-article", type=int, default=16, help="Train pairs per wiki article")
    parser.add_argument("--workers", type=int, default=8, help="Parallel API workers")
    parser.add_argument("--replay-jsonl", type=Path, default=None, help="Optional general chat replay JSONL to mix in")
    parser.add_argument("--replay-ratio", type=float, default=0.20, help="Fraction of replay rows to mix (default: 0.20)")
    parser.add_argument("--out-dir", type=Path, default=Path("train/datasets"), help="Output directory")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root")
    args = parser.parse_args()

    base_url = os.getenv("TEACHER_BASE_URL")
    api_key = os.getenv("TEACHER_API_KEY")
    model = os.getenv("TEACHER_MODEL", "deepseek-chat")
    if not base_url or not api_key:
        sys.exit("Set TEACHER_BASE_URL and TEACHER_API_KEY in .env or environment first.")

    wiki_root = args.root / "wiki"
    articles: list[Path] = []
    for topic in args.topics:
        topic_dir = wiki_root / topic
        if not topic_dir.is_dir():
            print(f"warning: wiki topic directory not found: {topic_dir}", file=sys.stderr)
            continue
        for p in sorted(topic_dir.glob("*.md")):
            if p.name not in SKIP_FILES:
                articles.append(p)

    if not articles:
        sys.exit(f"No wiki articles found under topics: {args.topics}")

    client = OpenAI(base_url=base_url, api_key=api_key)
    all_train: list[dict] = []
    all_eval: list[dict] = []

    print(f"Synthesizing from {len(articles)} wiki article(s) using {model} ({args.workers} workers)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(synthesize_one, client, model, p, wiki_root, args.examples_per_article): p
            for p in articles
        }
        for fut in concurrent.futures.as_completed(futures):
            path = futures[fut]
            try:
                _, t_rows, e_rows = fut.result()
                all_train.extend(t_rows)
                all_eval.extend(e_rows)
                print(f"  + {path.name}: {len(t_rows)} train, {len(e_rows)} eval")
            except Exception as exc:
                print(f"  ! {path.name}: failed ({exc})", file=sys.stderr)

    # Optional general chat replay mixing to prevent catastrophic forgetting
    if args.replay_jsonl and args.replay_jsonl.is_file() and all_train:
        replay_rows = [json.loads(line) for line in args.replay_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        target_replay = int(len(all_train) * args.replay_ratio / max(1e-6, 1.0 - args.replay_ratio))
        random.Random(42).shuffle(replay_rows)
        picked = replay_rows[:target_replay]
        all_train.extend(picked)
        print(f"Mixed {len(picked)} general chat replay rows ({args.replay_ratio:.0%} target).")

    random.Random(42).shuffle(all_train)
    out_dir = args.root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = out_dir / "train.jsonl"
    eval_path = out_dir / "eval.jsonl"
    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_train) + "\n", encoding="utf-8")
    eval_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_eval) + "\n", encoding="utf-8")

    print(f"Done! Wrote {len(all_train)} train rows -> {train_path} and {len(all_eval)} eval rows -> {eval_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
