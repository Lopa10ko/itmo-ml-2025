from __future__ import annotations

import json
import re
import subprocess
import textwrap
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from markdownify import markdownify


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CORPUS = DATA / "corpus"
INDEX = DATA / "indexes"
ART = ROOT / "artifacts"
FIX = ROOT / "fixtures"
BASE = "https://www.postgresql.org/docs/17/"
SLUGS = ("indexes-intro indexes-types indexes-multicolumn indexes-ordering indexes-bitmap-scans "
         "indexes-unique indexes-expressional indexes-partial indexes-index-only-scans "
         "indexes-opclass indexes-collations indexes-examine using-explain").split()
HEADING = re.compile(r"^#{1,6} .+ \{#([\w.-]+)\}$")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    Path(stream.name).replace(path)


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        subprocess.run(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "10",
                        "--max-time", "300", url, "-o", str(temp)], check=True)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def convert(html, url):
    section = BeautifulSoup(html, "html.parser").select_one("div.sect1")
    if section is None:
        raise ValueError(f"Missing documentation body: {url}")
    for toc in section.select(".toc"):
        toc.decompose()
    for anchor in section.select("a.id_link"):
        parent = anchor.parent
        fragment = anchor.get("href", "")
        if re.fullmatch("h[1-6]", parent.name) and fragment.startswith("#"):
            anchor.replace_with(" ANCHORSTART" + fragment[1:] + "ANCHOREND")
        else:
            anchor.decompose()
    for link in section.select("a[href]"):
        link["href"] = urljoin(url, link["href"])
    md = markdownify(str(section), heading_style="ATX", bullets="-",
                     escape_underscores=False, escape_asterisks=False)
    lines, code = [], False
    for line in md.splitlines():
        if line.lstrip().startswith("```"):
            code = not code
            lines.append(line.rstrip())
        elif code:
            lines.append(line)
        elif "ANCHORSTART" in line:
            lines.append(re.sub(r"\s*ANCHORSTART([\w.-]+)ANCHOREND", r" {#\1}", line).rstrip())
        else:
            lines.extend(textwrap.wrap(line.strip(), width=108, break_long_words=False,
                                       break_on_hyphens=False) or [""])
    if code or not any(HEADING.match(s) for s in lines):
        raise ValueError(f"Incomplete conversion: {url}")
    return "\n".join(lines).strip() + "\n"


def prepare():
    manifest = DATA / "sources.json"
    known = {r["url"]: r for r in read_json(manifest)} if manifest.exists() else {}

    def page(slug):
        url = BASE + slug + ".html"
        raw = DATA / "raw" / (slug + ".html")
        if not raw.exists():
            download(url, raw)
        date = known.get(url, {}).get("downloaded_at") or datetime.fromtimestamp(
            raw.stat().st_mtime, UTC).isoformat()
        topic = "query-plans" if slug == "using-explain" else "indexes"
        rel = f"docs/{topic}/{slug}.md"
        dest = CORPUS / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(convert(raw.read_text(encoding="utf-8"), url), encoding="utf-8")
        return dict(url=url, path=rel, downloaded_at=date, source_type="documentation")

    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(page, SLUGS))
    write_json(manifest, pages)
    print(f"{len(pages)} pages in {CORPUS}")


def ranges(lines, strategy):
    start, size, last_break = 0, 0, None
    limit = {"fixed": 1200, "structure": 1900}[strategy]
    for pos, line in enumerate(lines):
        if strategy == "structure" and HEADING.match(line) and pos > start:
            yield start, pos
            start, size, last_break = pos, 0, None
        if size and size + len(line) + 1 > limit:
            end = (last_break if strategy == "structure" and last_break is not None
                   and last_break > start else pos)
            yield start, end
            start, size, last_break = end, sum(len(x) + 1 for x in lines[end:pos]), None
            if start < pos and size + len(line) + 1 > limit:
                yield start, pos
                start, size = pos, 0
        size += len(line) + 1
        if not line.strip():
            last_break = pos + 1
    if start < len(lines):
        yield start, len(lines)


def chunks(strategy):
    rows = []
    for source in read_json(DATA / "sources.json"):
        lines = (CORPUS / source["path"]).read_text().splitlines()
        current, urls = source["url"], []
        for line in lines:
            heading = HEADING.match(line)
            if heading:
                current = source["url"] + "#" + heading[1]
            urls.append(current)
        for lo, hi in ranges(lines, strategy):
            while lo < hi and not lines[lo].strip():
                lo += 1
            while hi > lo and not lines[hi-1].strip():
                hi -= 1
            if lo == hi:
                continue
            rows.append(dict(id=f"{strategy[0]}:{Path(source['path']).stem}:{lo+1}-{hi}",
                             path=source["path"], start=lo+1, end=hi,
                             text="\n".join(lines[lo:hi]), urls=list(dict.fromkeys(urls[lo:hi])),
                             source_type=source["source_type"]))
    return rows
