"""Run one submission scenario through the report workflow."""

import argparse
import json
import sys
from pathlib import Path

from energy_report.settings import Settings
from energy_report.web import SearchUnavailable
from energy_report.workflow import run_report


REQUESTS = {
    1: (
        "Сравни структуру выработки электроэнергии в Германии, Франции и Польше с 2010 по 2023 год. "
        "Выяви наиболее заметные изменения, построй графики и найди информацию о событиях и решениях "
        "в энергетике, которые могли повлиять на эти изменения."
    ),
    2: (
        "Сравни структуру выработки электроэнергии в Германии, Франции и Польше в 2020 и 2023 годах. "
        "Оцени, как изменились доли угля, газа, атомной и возобновляемой генерации, "
        "и выясни, чем могут объясняться различия между странами."
    ),
}


def outage(query):
    raise SearchUnavailable("Simulated Yahoo search outage.")


def verify_scenario(scenario, path):
    if not path.is_file():
        return False
    events = [json.loads(line) for line in path.with_name("journal.jsonl").read_text(encoding="utf-8").splitlines()]
    return verify_journal(scenario, events)


def verify_journal(scenario, events):
    saved = next((event for event in reversed(events) if event["event"] == "report_saved"), None)
    if not saved or events[-1]["event"] != "run_finished":
        return False
    if events[0].get("search_stub") != (scenario == 3) or events[0]["request"] != REQUESTS[2 if scenario == 2 else 1]:
        return False
    report = saved["content"]
    searches = [event for event in events if event["event"] == "tool_finished" and event["tool"] == "search_web"]
    handoff = any(event["event"] == "delegated" and event["role"] == "web_researcher"
                  and event["analysis_findings"] for event in events)
    plots = [json.loads(event["result"]) for event in events
             if event["event"] == "tool_finished" and event["tool"] == "plot" and event["status"] == "ok"]
    types = {plot["type"] for plot in plots if plot["ref"] in report["chart_refs"]}
    if not searches or not handoff or not report["metric_refs"] or len(types) < 2:
        return False
    if scenario == 3:
        return (saved["status"] == "partial" and not report["source_refs"]
                and all(event["status"] == "failed" and json.loads(event["result"])["reason"] == "search_unavailable"
                        for event in searches))
    return saved["status"] == "complete" and len(set(report["source_refs"])) >= 3


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", type=int, choices=(1, 2, 3))
    args = parser.parse_args(argv)
    expected_complete = args.scenario != 3
    overrides = {} if expected_complete else {
        "search": outage, "verification_label": "Verification 3 with a simulated Yahoo search outage.",
    }
    saved, message, reason = run_report(
        Path("data/energy-deu-fra-pol.csv"),
        REQUESTS[2 if args.scenario == 2 else 1],
        Settings(),
        **overrides,
    )
    if not saved:
        print(message or reason, file=sys.stderr)
        return 2
    path, complete = saved
    print(f"Scenario {args.scenario}: {'complete' if complete else 'partial'} — {path.resolve()}")
    if complete != expected_complete or not verify_scenario(args.scenario, path):
        print("Scenario evidence is incomplete. Check the delegation journal.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
