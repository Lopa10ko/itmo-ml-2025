"""Verify the submitted live runs offline, including the actual HTML and journal handoffs."""

import base64
import csv
import json
import math
import re
from hashlib import sha256
from html import escape
from pathlib import Path

from energy_report.contracts import AnalysisQuery, AnalystResult, Assignment, ReportPlan, ResearchResult
from energy_report.synthesis import analyst_finding, synthesize
from energy_report.tables import EnergyTable
from energy_report.workflow import ALLOWED, STEP_CAP, TOOL_CAP
from run_scenarios import verify_journal


ROOT = Path(__file__).parents[1]


def test_submission_reports_and_journals():
    notes = (ROOT / "IMPLEMENTATION.md").read_text(encoding="utf-8")
    journals = re.findall(r"\[JSONL\]\((artifacts/runs/[^/]+/journal\.jsonl)\)", notes)
    reports = re.findall(r"\[HTML\]\((artifacts/runs/[^/]+/report\.html)\)", notes)
    assert len(set(journals)) == len(journals) == 3
    assert reports == [Path(link).with_name("report.html").as_posix() for link in journals[:2]]
    csv_path = ROOT / "data/energy-deu-fra-pol.csv"
    table = EnergyTable(csv_path)
    with csv_path.open(encoding="utf-8") as file:
        readings = {(r["iso_code"], int(r["year"])): r for r in csv.DictReader(file)}
    assert table.row_count == 42 and not table.duplicate_keys
    assert set(table.names) == {"DEU", "FRA", "POL"} and table.years == list(range(2010, 2024))
    for scenario, link in enumerate(journals, 1):
        journal_path = ROOT / link
        path = journal_path.with_name("report.html")
        journal = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines()]
        assert verify_journal(scenario, journal), link
        metrics, pages, charts, quotes = {}, {}, {}, {}
        observations = {}
        active = None
        sessions, analyst_refs = set(), set()
        candidates, calls = set(), {}
        for event in journal:
            assert event["run_id"] == path.parent.name
            if event["event"] == "calculation":
                rows, issues = table.analyze(AnalysisQuery.model_validate(event["query"]))
                assert issues == event["issues"] == []
                assert set(event["query"]["metrics"]) <= set(table.metrics)
                for actual, recorded in zip(rows, event["rows"], strict=True):
                    assert recorded == {**actual, "ref": recorded["ref"]}
                    if recorded["unit"] == "percentage points":
                        before = readings[recorded["iso_code"], recorded["previous_year"]]
                        after = readings[recorded["iso_code"], recorded["year"]]
                        column = recorded["metric"]
                        change = (float(after["electricity_generation"]) * float(after[column]) -
                                  float(before["electricity_generation"]) * float(before[column])) / 100
                        assert math.isclose(recorded["source_change_twh"], change, rel_tol=0, abs_tol=1e-10)
                    key = (recorded["metric"], recorded["country"], recorded.get("year"),
                           recorded.get("previous_year"), recorded.get("period"), recorded.get("aggregate"))
                    assert observations.setdefault(key, recorded["ref"]) == recorded["ref"]
                    metrics.setdefault(recorded["ref"], recorded)
            elif event["event"] == "delegated":
                assert active is None and event["attempt"] <= 2
                assert event["parent_session_id"] == path.parent.name
                assignment = Assignment.model_validate(event["assignment"])
                active = event["child_session_id"]
                assert active != path.parent.name and active not in sessions
                sessions.add(active)
                candidates.clear()
                if event["role"] == "web_researcher":
                    assert set(assignment.input_refs) <= analyst_refs
                    assert event["analysis_findings"] == [metrics[ref] for ref in assignment.input_refs]
            elif event["event"] == "child_finished":
                assert active == event["child_session_id"]
                assert event["tools"] <= TOOL_CAP[event["role"]]
                assert event["steps"] <= STEP_CAP[event["role"]]
                assert event["status"] and event["reason"]
                if event["result"] and event["role"] == "data_analyst":
                    result = AnalystResult.model_validate(event["result"])
                    assert len(result.metrics) == len({item.ref for item in result.metrics})
                    computed = {analyst_finding(metrics[item.ref], journal[0]["request"]) for item in result.metrics}
                    assert result.findings and set(result.findings) <= computed
                    for item in result.metrics:
                        assert all(metrics[item.ref].get(k) == v for k, v in item.model_dump().items())
                    analyst_refs.update(item.ref for item in result.metrics)
                elif event["result"]:
                    research = ResearchResult.model_validate(event["result"])
                    for finding in research.findings:
                        page = pages[active, finding.source_ref]
                        assert sha256(finding.statement.encode()).hexdigest() == page["passage_hashes"][str(finding.passage)]
                        quotes.setdefault(finding.source_ref, finding.statement)
                    for source in research.sources:
                        page = pages[active, source.ref]
                        assert source.model_dump(mode="json") == {k: page[k] for k in source.model_dump()}
                active = None
            elif event["event"] == "tool_started":
                assert event["session_id"] == (active or path.parent.name)
                calls[event["call_id"]] = (event["session_id"], event["tool"])
                if event["tool"] == "read_page":
                    assert event["arguments"]["url"] in candidates
            elif event["event"] == "tool_finished":
                assert calls.pop(event["call_id"]) == (event["session_id"], event["tool"])
                assert event["tool"] in ALLOWED[event["role"]]
                if event["status"] == "ok" and event["tool"] == "search_web":
                    hits = event["result"]
                    if isinstance(hits, str):
                        hits = json.loads(hits)
                    candidates.update(hit["url"] for hit in hits)
                if event["status"] == "ok" and event["tool"] == "read_page":
                    page = event["result"]
                    pages[active, page["ref"]] = page
                if event["status"] == "ok" and event["tool"] == "plot":
                    plot = json.loads(event["result"])
                    assert set(plot["metrics"] or []) <= set(table.metrics)
                    assert set(plot["countries"] or []) <= set(table.names)
                    charts[plot["ref"]] = plot["path"]
        assert active is None and not calls and journal[-1]["steps"] <= STEP_CAP["main"]
        saved, = [event for event in journal if event["event"] == "report_saved"]
        assert saved["status"] == journal[-1]["status"]
        report = saved["content"]
        plan = next(event["arguments"] for event in reversed(journal)
                    if event["event"] == "tool_started" and event["tool"] == "save_report")
        plan = ReportPlan.model_validate(plan)
        resolved = synthesize(plan, {ref: metrics[ref] for ref in analyst_refs}, journal[0]["request"])
        assert report == resolved.model_dump()
        start = 2020 if scenario == 2 else 2010
        covered = {(row["iso_code"], row["metric"]) for row in (metrics[ref] for ref in report["metric_refs"])
                   if row.get("previous_year") == start and row.get("year") == 2023 and row["value"] is not None}
        assert {(country, metric) for country in table.names for metric in table.metrics
                if metric.endswith("_share_elec")} <= covered
        if scenario == 3:
            assert not plan.discussion and report["future_work"]
            if not path.exists():
                continue
        assert list(path.parent.glob("*.html")) == [path]
        assert saved["sha256"] == sha256(path.read_bytes()).hexdigest()
        html = path.read_text(encoding="utf-8")
        rows = re.findall(r'<tr id="metric_\d+">(.*?)</tr>', html)
        assert len(rows) == len(set(rows)) == len(report["metric_refs"])
        assert "Unavailable metric column" not in html
        if scenario != 3:
            assert len({point.source_ref for point in plan.discussion}) >= 3
            for point in plan.discussion:
                assert point.metric_ref in analyst_refs and point.source_ref in quotes
                assert escape(point.hypothesis) in html
        for ref in report["metric_refs"]:
            row = metrics[ref]
            rendered = html.split(f'<tr id="{ref}">', 1)[1].split("</tr>", 1)[0]
            assert f'{row["value"]:.6g} {row["unit"]}' in rendered
            if row.get("source_change_twh") is not None:
                assert rendered.endswith(f'<td>{row["source_change_twh"]:+.6g}</td>')
            if row.get("previous_year") is not None:
                for field, year in (("previous_value", "previous_year"), ("current_value", "year")):
                    unit = "%" if row["unit"] == "percentage points" else row["unit"]
                    assert f'{row[field]:.6g} {unit} ({row[year]})' in rendered
        for ref in report["chart_refs"]:
            png = (path.parent / charts[ref]).read_bytes()
            assert png.startswith(b"\x89PNG\r\n\x1a\n")
            assert "data:image/png;base64," + base64.b64encode(png).decode("ascii") in html
        for ref in report["source_refs"]:
            page = next(value for (_, key), value in pages.items() if key == ref)
            assert f'href="{escape(page["url"])}"' in html
            assert f'<q>{escape(quotes[ref])}</q> <a href="#{ref}">' in html
        assert f' class="status">{journal[-1]["status"].title()}<' in html
