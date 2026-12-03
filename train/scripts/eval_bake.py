#!/usr/bin/env python3
"""Evaluate Base vs. Baked model side-by-side (zero system prompt, zero RAG).

Uses an OpenAI-compatible judge model (DeepSeek / Kimi / GLM) to score answers 1-5
against the held-out reference answers in train/datasets/eval.jsonl.

Usage:
    python train/scripts/eval_bake.py \
      --eval-file train/datasets/eval.jsonl \
      --base-url http://localhost:8000/v1 --base-model Qwen/Qwen2.5-14B-Instruct \
      --baked-url http://localhost:8001/v1 --baked-model fursa-customs-14b
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

JUDGE_SYSTEM = """You are a strict evaluator comparing a model's answer to a verified reference answer about local customs and domain knowledge.
Return ONLY valid JSON: {"score": <integer 1-5>, "reason": "<one concise sentence>"}.
Rubric:
5 = Fully accurate, captures key cultural nuances and specifics
4 = Mostly accurate, minor detail missing
3 = Partially right, generic or misses important nuance
2 = Mostly generic/wrong or contradicts the custom
1 = Completely wrong, hallucinated, or refused"""


def ask_model(client: OpenAI, model: str, question: str) -> str:
    # Deliberately NO system prompt and NO RAG — testing pure weight recall
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": question}],
        temperature=0.2,
        max_tokens=512,
    )
    return (resp.choices[0].message.content or "").strip()


def judge_answer(judge: OpenAI, judge_model: str, question: str, reference: str, candidate: str) -> tuple[int, str]:
    prompt = (
        f"Question: {question}\n\n"
        f"Verified Reference Answer:\n{reference}\n\n"
        f"Candidate Model Answer:\n{candidate}"
    )
    resp = judge.chat.completions.create(
        model=judge_model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    data = json.loads(resp.choices[0].message.content or '{"score": 1, "reason": "parse error"}')
    return int(data.get("score", 1)), str(data.get("reason", ""))


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Side-by-side Base vs. Baked eval runner.")
    parser.add_argument("--eval-file", type=Path, default=Path("train/datasets/eval.jsonl"))
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--base-api-key", default="EMPTY")
    parser.add_argument("--baked-url", required=True)
    parser.add_argument("--baked-model", required=True)
    parser.add_argument("--baked-api-key", default="EMPTY")
    parser.add_argument("--out-report", type=Path, default=Path("train/datasets/eval_report.json"))
    args = parser.parse_args()

    judge_url = os.getenv("JUDGE_BASE_URL") or os.getenv("TEACHER_BASE_URL")
    judge_key = os.getenv("JUDGE_API_KEY") or os.getenv("TEACHER_API_KEY")
    judge_model = os.getenv("JUDGE_MODEL") or os.getenv("TEACHER_MODEL", "deepseek-chat")
    if not judge_url or not judge_key:
        sys.exit("Set JUDGE_BASE_URL/JUDGE_API_KEY (or TEACHER_*) in .env first.")

    rows = [json.loads(line) for line in args.eval_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    base_client = OpenAI(base_url=args.base_url, api_key=args.base_api_key)
    baked_client = OpenAI(base_url=args.baked_url, api_key=args.baked_api_key)
    judge_client = OpenAI(base_url=judge_url, api_key=judge_key)

    results = []
    base_scores, baked_scores = [], []
    gaps = []

    for idx, row in enumerate(rows, 1):
        q = row["question"]
        ref = row["reference_answer"]
        base_ans = ask_model(base_client, args.base_model, q)
        baked_ans = ask_model(baked_client, args.baked_model, q)
        b_score, b_reason = judge_answer(judge_client, judge_model, q, ref, base_ans)
        k_score, k_reason = judge_answer(judge_client, judge_model, q, ref, baked_ans)

        base_scores.append(b_score)
        baked_scores.append(k_score)
        if k_score <= 3:
            gaps.append(row.get("source_article", q))

        results.append(
            {
                "question": q,
                "source_article": row.get("source_article"),
                "base_score": b_score,
                "baked_score": k_score,
                "base_reason": b_reason,
                "baked_reason": k_reason,
                "base_answer": base_ans,
                "baked_answer": baked_ans,
            }
        )
        print(f"[{idx}/{len(rows)}] Base {b_score}/5 -> Baked {k_score}/5 | {q[:70]}")

    avg_base = statistics.mean(base_scores) if base_scores else 0.0
    avg_baked = statistics.mean(baked_scores) if baked_scores else 0.0
    summary = {
        "eval_count": len(rows),
        "base_avg": round(avg_base, 2),
        "baked_avg": round(avg_baked, 2),
        "delta": round(avg_baked - avg_base, 2),
        "knowledge_gaps": sorted(set(gaps)),
        "results": results,
    }
    args.out_report.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Evaluation Summary ===")
    print(f"Base average : {avg_base:.2f} / 5.00")
    print(f"Baked average: {avg_baked:.2f} / 5.00  (Delta: {avg_baked - avg_base:+.2f})")
    if summary["knowledge_gaps"]:
        print(f"Knowledge gaps (<=3/5): {', '.join(summary['knowledge_gaps'])}")
    print(f"Full report saved -> {args.out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
