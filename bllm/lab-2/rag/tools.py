from __future__ import annotations

import regex
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .corpus import CORPUS
from .search import safe_path


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Query(Args):
    query: str = Field(min_length=1, max_length=500, pattern=r"\S")


class Grep(Args):
    pattern: str = Field(min_length=1, max_length=150)
    directory: str = Field(default=".", max_length=300)
    regular_expression: bool = False


class Directory(Args):
    path: str = Field(default=".", max_length=300)


class Read(Args):
    path: str = Field(min_length=1, max_length=300)
    start: int = Field(default=1, ge=1)
    end: int | None = Field(default=None, ge=1)


SPECS = {
    "search_docs": (Query, "Semantic search in English PostgreSQL docs. Accepts Russian or English."),
    "search_fulltext": (Query, "BM25 over English words and SQL terms, ranked by relevance."),
    "grep_corpus": (Grep, "Find literal text or a regex in Markdown. Returns lines and chunk IDs."),
    "list_dir": (Directory, "List a corpus directory by relative path. Start at '.'."),
    "read_file": (Read, "Read a Markdown file by relative path and optional 1-based inclusive lines."),
}

DEFINITIONS = [dict(type="function", function=dict(name=name, description=description,
               parameters=cls.model_json_schema())) for name,(cls,description) in SPECS.items()]


def run_tool(search, name, arguments):
    try:
        if name not in SPECS:
            raise ValueError("Unknown tool")
        args = SPECS[name][0].model_validate(arguments)
        if name in ("search_docs", "search_fulltext"):
            rows = search.vector(args.query) if name == "search_docs" else search.words(args.query)
            return dict(hits=[dict(id=r["id"], path=r["path"], start=r["start"], end=r["end"],
                                   excerpt=r["text"][:650]) for r in rows]), rows
        if name == "list_dir":
            target = safe_path(args.path)
            entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir()
                             if not p.is_symlink() and (p.is_dir() or p.suffix == ".md"))
            return dict(path=args.path, entries=entries[:30], truncated=len(entries)>30), []
        if name == "read_file":
            path = safe_path(args.path)
            if path.suffix != ".md" or not path.is_file():
                raise ValueError("Markdown file not found")
            lines = path.read_text().splitlines()
            if args.start > len(lines) or (args.end is not None and args.end < args.start):
                raise ValueError("Invalid line range")
            end = min(args.end or len(lines), args.start+29, len(lines))
            rel = path.relative_to(CORPUS).as_posix()
            rows = search.mapped(rel, args.start, end)
            return dict(path=rel, start=args.start, end=end, ids=[r["id"] for r in rows],
                        text="\n".join(lines[args.start-1:end])[:4000]), rows
        folder = safe_path(args.directory)
        if not folder.is_dir():
            raise ValueError("Directory not found")
        matcher = regex.compile(args.pattern if args.regular_expression else regex.escape(args.pattern),
                                regex.IGNORECASE)
        hits, found = [], {}
        for path in sorted(folder.rglob("*.md")):
            if path.is_symlink() or not path.resolve().is_relative_to(CORPUS):
                continue
            rel = path.relative_to(CORPUS).as_posix()
            for n, line in enumerate(path.read_text().splitlines(), 1):
                if matcher.search(line, timeout=0.02):
                    rows = search.mapped(rel, n, n)
                    found.update((r["id"],r) for r in rows)
                    hits.append(dict(path=rel,line=n,text=line[:350],ids=[r["id"] for r in rows]))
                    if len(hits) == 8:
                        return dict(hits=hits, limit_reached=True), list(found.values())
        return dict(hits=hits), list(found.values())
    except (ValidationError, ValueError, OSError, regex.error, TimeoutError) as exc:
        return dict(error=str(exc).replace(str(CORPUS), "<corpus>")[:400]), []
