import argparse
import fcntl
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from .corpus import ART, DATA, FIX, INDEX, ROOT, prepare, read_json, write_json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol():
    from .assistant import BUDGET, MAX_CALLS, MAX_STEPS, MODEL
    from .search import K, REV, MODEL as EMBEDDING
    index_files = ("fixed.json", "fixed.npy", "fulltext.sqlite", "selected.json",
                   "structure.json", "structure.npy")
    files = [ROOT / "uv.lock", FIX / "questions.json", DATA / "sources.json", ART / "pilot.json",
             *(INDEX / name for name in index_files), *sorted((DATA / "corpus").rglob("*.md")),
             *(ROOT / "rag" / name for name in ("corpus.py", "search.py", "tools.py", "assistant.py"))]
    return dict(model=MODEL, encoder=EMBEDDING, revision=REV, k=K,
                context_chars=BUDGET, max_steps=MAX_STEPS, max_calls=MAX_CALLS,
                temperature=0, thinking=False, tool_outputs=dict(search=K, grep=8, list_dir=30,
                read_lines=30, read_chars=4000), sha256={str(f.relative_to(ROOT)):digest(f) for f in files})


def benchmark(search, model, run_dir):
    from collections import Counter
    from .assistant import run
    run_dir.mkdir(parents=True, exist_ok=True)
    questions = read_json(FIX/"questions.json")
    counts = Counter(q["kind"] for q in questions)
    if counts != dict(direct=3, paraphrase=3, multi=3, absent=3) or len({q["id"] for q in questions})!=12:
        raise ValueError("Expected 12 distinct cases, three of each kind")
    with (run_dir/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = run_dir/"protocol.json"
        current = protocol()
        if manifest.exists():
            if read_json(manifest)["settings"] != current:
                raise SystemExit("Protocol changed. Use a new --output-dir to retain both comparisons.")
        else:
            if any(run_dir.glob("*-Q*.json")):
                raise SystemExit("Found runs without their protocol. Use a new --output-dir.")
            write_json(manifest, dict(started_at=datetime.now(UTC).isoformat(), settings=current))
        for mode in ("baseline","agent"):
            for q in questions:
                file = run_dir / f"{mode}-{q['id']}.json"
                if file.exists() and read_json(file)["validation"] != "model_error":
                    continue
                if file.exists():
                    backup = run_dir/"infrastructure-errors"/f"{file.stem}-{datetime.now(UTC).timestamp()}.json"
                    backup.parent.mkdir(exist_ok=True)
                    file.rename(backup)
                result = run(q["question"], mode, search, model)
                write_json(file, dict(case=q["id"], **result))
                print(mode, q["id"], result["validation"], result["seconds"], flush=True)
                if result["validation"] == "model_error":
                    raise SystemExit(f"Model request failed: {result['error']}. Results preserved.")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for c in ("prepare","index","weights"):
        sub.add_parser(c)
    b = sub.add_parser("benchmark")
    b.add_argument("--output-dir", type=Path, default=ART / "runs")
    a = sub.add_parser("ask")
    a.add_argument("mode", choices=["baseline","agent"])
    a.add_argument("question")
    a.add_argument("--save",type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
        return
    from .search import Search, build, weights
    if args.command == "weights":
        weights(fetch=True)
        return
    if args.command == "index":
        build()
        return
    from .assistant import client, run
    search, model = Search(), client()
    if args.command == "benchmark":
        benchmark(search, model, args.output_dir)
    else:
        result = run(args.question, args.mode, search, model)
        if args.save:
            write_json(args.save, result)
        print(json.dumps({k:result.get(k) for k in ("answer","citations","validation","error","seconds")},
                         ensure_ascii=False, indent=2))
        if result["validation"] not in ("valid","empty_retrieval"):
            sys.exit(1)


if __name__ == "__main__":
    main()
