#!/usr/bin/env python3
"""Split a book (.pdf, .txt, or .md) into raw/<topic>/ chapter markdown files.

Each generated file conforms to .agents/skills/karpathy-llm-wiki/references/raw-template.md
so scripts/check_evidence.py can verify every wiki article compiled from it.

Usage:
    python train/scripts/chunk_book.py path/to/book.pdf --topic customs --source "Author, Title"
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from pathlib import Path

CHAPTER_RE = re.compile(
    r"(?im)^(?:#{1,2}\s+|chapter\s+\d+[\s:.-]*|part\s+[ivxlcdm\d]+[\s:.-]*).*$"
)


def slugify(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].strip("-") or "book"


def read_book(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            sys.exit("Install pypdf to read PDF files: pip install pypdf")
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)
    sys.exit(f"Unsupported file type: {suffix} (expected .pdf, .txt, or .md)")


def split_into_chapters(text: str, max_words: int) -> list[tuple[str, str]]:
    """Split on chapter headings when present; otherwise chunk by word count."""
    matches = list(CHAPTER_RE.finditer(text))
    sections: list[tuple[str, str]] = []

    if len(matches) >= 2:
        for i, m in enumerate(matches):
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            heading = re.sub(r"^#+\s*", "", m.group(0).strip())
            body = text[start:end].strip()
            if len(body.split()) >= 80:
                sections.extend(subchunk(heading, body, max_words))
        if sections:
            return sections

    return subchunk("Section", text.strip(), max_words)


def subchunk(title: str, body: str, max_words: int) -> list[tuple[str, str]]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    chunks: list[tuple[str, str]] = []
    buf: list[str] = []
    word_count = 0

    for para in paragraphs:
        pw = len(para.split())
        if buf and word_count + pw > max_words:
            chunks.append((title, "\n\n".join(buf)))
            buf = [para]
            word_count = pw
        else:
            buf.append(para)
            word_count += pw
    if buf:
        chunks.append((title, "\n\n".join(buf)))

    if len(chunks) > 1:
        return [(f"{t} (Part {idx})", c) for idx, (t, c) in enumerate(chunks, 1)]
    return chunks


def main() -> int:
    parser = argparse.ArgumentParser(description="Split a book into raw/<topic>/ markdown chapters.")
    parser.add_argument("book", type=Path, help="Path to .pdf, .txt, or .md book file")
    parser.add_argument("--topic", default="customs", help="Topic subdirectory under raw/ (default: customs)")
    parser.add_argument("--source", required=True, help="Source attribution (e.g., 'Author, Book Title')")
    parser.add_argument("--published", default="Unknown", help="Published date YYYY-MM-DD or Unknown")
    parser.add_argument("--max-words", type=int, default=3000, help="Max words per chapter file (default: 3000)")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root directory")
    args = parser.parse_args()

    if not args.book.is_file():
        sys.exit(f"File not found: {args.book}")

    text = read_book(args.book)
    chunks = split_into_chapters(text, args.max_words)
    out_dir = args.root / "raw" / args.topic
    out_dir.mkdir(parents=True, exist_ok=True)

    today = dt.date.today().isoformat()
    base_slug = slugify(args.book.stem)

    for idx, (heading, body) in enumerate(chunks, 1):
        filename = f"{base_slug}-ch{idx:02d}.md"
        out_path = out_dir / filename
        header = (
            f"# {args.source} — {heading}\n\n"
            f"> Source: {args.source}\n"
            f"> Collected: {today}\n"
            f"> Published: {args.published}\n\n"
        )
        out_path.write_text(header + body.strip() + "\n", encoding="utf-8")

    print(f"Wrote {len(chunks)} chapter file(s) to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
