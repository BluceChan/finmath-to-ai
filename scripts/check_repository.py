"""Offline editorial checks for the book repository (standard library only).

Run from any directory:

    python scripts/check_repository.py

This checks existence and consistency, not the mathematical truth of prose.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "README.md",
    "LICENSE",
    "licenses/MIT.txt",
    "licenses/CC-BY-SA-4.0.md",
    "CONTRIBUTING.md",
    ".gitignore",
    ".github/workflows/ci.yml",
    "requirements.txt",
    "book/README.md",
    "sources/README.md",
]
FORBIDDEN = ["@your-github-id", "[图待补]", "【需要验证】", "【待确认】"]
LINK = re.compile(r"!?\[[^\]\n]*\]\(\s*(<[^>\n]+>|[^)\s]+)(?:\s+[^)]*)?\)")


def iter_markdown():
    for path in sorted(ROOT.rglob("*.md")):
        if any(part.startswith(".") for part in path.relative_to(ROOT).parts):
            continue
        yield path


def main() -> int:
    errors: list[str] = []
    for relative in REQUIRED:
        if not (ROOT / relative).is_file():
            errors.append(f"missing required file: {relative}")

    md_files = list(iter_markdown())
    local_links = 0
    for path in md_files:
        relative = path.relative_to(ROOT).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"{relative}: not valid UTF-8 ({exc})")
            continue
        if not text.strip():
            errors.append(f"{relative}: empty Markdown file")
        for token in FORBIDDEN:
            if token in text:
                errors.append(f"{relative}: unfinished marker {token!r}")
        # Headings inside fenced code blocks are not document structure.
        headings = [line for line in text.splitlines() if line.startswith("# ") and not line.startswith("## ")]
        visible = "\n".join(re.sub(r"```.*?```", "", text, flags=re.S).splitlines())
        if path.name != "README.md" or relative == "README.md":
            if not any(line.startswith("# ") for line in text.splitlines() if not line.startswith("## ")):
                errors.append(f"{relative}: no level-one heading")
        for match in LINK.finditer(visible):
            target = match.group(1).strip("<>").strip()
            if not target or target.startswith("#"):
                continue
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
                continue  # HTTP(S), mailto, etc.
            target = unquote(target.split("#", 1)[0].split("?", 1)[0])
            if not target:
                continue
            resolved = (path.parent / target).resolve()
            local_links += 1
            if not resolved.exists():
                errors.append(f"{relative}: broken local link {match.group(1)}")
            elif resolved.is_dir() and not (resolved / "README.md").exists():
                # Directory links work on some hosts but are ambiguous on GitHub.
                errors.append(f"{relative}: link to directory without README.md: {match.group(1)}")

    book_chapters = sorted((ROOT / "book").glob("[0-9][0-9]-*.md"))
    if len(book_chapters) < 2:
        errors.append("book/: expected at least two numbered chapter files")
    for chapter in book_chapters:
        text = chapter.read_text(encoding="utf-8")
        if not text.startswith("# "):
            errors.append(f"{chapter.relative_to(ROOT).as_posix()}: chapter must start with '# '")

    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").is_file() else ""
    for pattern in ("__pycache__/", ".venv/", ".env"):
        if pattern not in ignore:
            errors.append(f".gitignore: missing {pattern!r}")

    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8") if (ROOT / ".github/workflows/ci.yml").is_file() else ""
    for command in ("scripts/check_repository.py", "unittest discover", "labs/01_markov_mixing.py"):
        if command not in ci:
            errors.append(f"ci.yml: missing check for {command!r}")

    if errors:
        print("Repository check FAILED:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    print(f"Repository check passed: {len(md_files)} Markdown files, {len(book_chapters)} chapters, {local_links} local links.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
