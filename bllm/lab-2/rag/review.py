"""Verify the saved experiment and summarize its evidence without calling a model."""

import json
from collections import Counter
from statistics import median

from .__main__ import digest, protocol
from .assistant import pack
from .corpus import ART, FIX, INDEX, read_json
from .tools import SPECS


def summarize():
    runs = ART / "runs"
    settings = read_json(runs / "protocol.json")["settings"]
    if settings != protocol():
        raise ValueError("The saved protocol differs from the local inputs or implementation.")
    questions = read_json(FIX / "questions.json")
    assessments = read_json(ART / "assessment.json")
    ids = {q["id"] for q in questions}
    if len(questions) != 12 or ids != assessments.keys():
        raise ValueError("Expected a paired assessment for each of the 12 questions.")
    strategy = read_json(INDEX / "selected.json")["strategy"]
    passages = {r["id"]: r for r in read_json(INDEX / f"{strategy}.json")}
    summary = {}
    for mode in ("baseline", "agent"):
        grades, support, stops, tool_calls = Counter(), Counter(), Counter(), Counter()
        durations, llm_calls = [], 0
        for q in questions:
            label = assessments[q["id"]][mode]
            path = runs / f"{mode}-{q['id']}.json"
            run = read_json(path)
            if digest(path) != label["sha256"]:
                raise ValueError(f"{path.name}: assessment belongs to a different run")
            if (run["case"], run["question"], run["mode"], run["validation"]) != (
                q["id"], q["question"], mode, "valid"
            ):
                raise ValueError(f"{path.name}: unexpected case or validation status")
            ids_used = run["context_ids"]
            context, packed = pack([passages[i] for i in ids_used])
            if packed != ids_used or len(context) != run["context_chars"] or not set(ids_used) <= set(run["retrieved_ids"]):
                raise ValueError(f"{path.name}: final context does not match retrieval")
            cited = list(dict.fromkeys(run["answer"]["source_ids"]))
            metadata = [{key: passages[i][key] for key in ("id", "path", "start", "end", "urls")} for i in cited]
            if run["citations"] != metadata or not set(cited) <= set(ids_used):
                raise ValueError(f"{path.name}: citations do not match the final context")
            grade = label["grade"]
            if grade not in (("abstained", "wrong") if q["kind"] == "absent" else ("full", "partial", "wrong")):
                raise ValueError(f"{path.name}: invalid grade")
            grades[grade] += 1
            support[{True: "supported", False: "unsupported", None: "no_claims"}[label["supported"]]] += 1
            stops[run["stop"]] += 1
            durations.append(run["seconds"])
            llm_calls += run["llm_calls"]
            tool_calls.update(e["tool"] for e in run["events"])
        summary[mode] = dict(
            cases=len(durations),
            grades={k: grades[k] for k in ("full", "partial", "wrong", "abstained")},
            citations={k: support[k] for k in ("supported", "unsupported", "no_claims")},
            median_seconds=median(durations),
            llm_calls=llm_calls,
            tools={k: tool_calls[k] for k in SPECS},
            stops=dict(stops),
        )
    return summary


if __name__ == "__main__":
    print(json.dumps(summarize(), ensure_ascii=False, indent=2))
