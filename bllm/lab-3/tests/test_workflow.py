"""Exercise the installed Deep Agents graph without a network connection."""

import json
from pathlib import Path

import httpx

from energy_report.evidence import Evidence
from energy_report.settings import Settings
from energy_report.workflow import ReportRun
from run_scenarios import outage


def task(role, ref):
    assignment = {"objective": "Study coal", "expected_result": "Findings", "input_refs": [ref]}
    return "task", {"subagent_type": role, "description": json.dumps(assignment)}


def test_private_child_contexts_and_failed_search(tmp_path):
    steps = [
        task("data_analyst", "csv"),
        ("inspect_csv", {}),
        ("analyze", {"operation": "compare", "metrics": ["coal_share_elec"],
                     "countries": ["DEU"], "years": [2010, 2023]}),
        ("AnalystSelection", {
            "data_scope": "Germany", "computations": "Endpoint comparison", "finding_refs": ["metric_1"],
            "metric_refs": ["metric_1"],
            "chart_refs": [], "limitations": [], "research_questions": ["Why did coal decline?"],
        }),
        task("web_researcher", "metric_1"),
        ("search_web", {"query": "Germany coal decline"}),
        ("ResearchSelection", {"findings": [], "unconfirmed": ["Why did coal decline?"]}),
        ("save_report", {"title": "Coal", "highlights": ["metric_1"], "metric_refs": ["metric_1"],
                         "chart_refs": [], "discussion": [],
                         "future_work": ["Check plant closure dates."]}),
        (None, {}),
    ]
    requests = []

    def reply(request):
        body = json.loads(request.content)
        index = len(requests)
        requests.append(body)
        name, args = steps[index]
        message = {"role": "assistant", "content": "Done"}
        if name:
            assert name in {tool["function"]["name"] for tool in body["tools"]}
            message["content"] = None
            message["tool_calls"] = [{"id": f"call_{index}", "type": "function",
                                      "function": {"name": name, "arguments": json.dumps(args)}}]
        return httpx.Response(200, json={
            "id": f"chatcmpl-{index}", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "tool_calls" if name else "stop", "message": message}],
        })

    csv = Path(__file__).parents[1] / "data/energy-deu-fra-pol.csv"
    evidence = Evidence(tmp_path, csv, "test-token")
    settings = Settings(llm_base_url="https://example.invalid/v1", itmo_llm_token="test-token")
    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        report = ReportRun(evidence, "Private parent goal", settings.model(client), outage, None)
        saved, _, reason = report.run()
    assert saved and not saved[1] and reason == "model_finished"
    assert len(requests) == len(steps)
    assert all("Private parent goal" not in str(requests[i]["messages"]) for i in (1, 2, 3, 5, 6))
    researcher = str(requests[5]["messages"])
    assert "verified_data_findings" in researcher and "-17.490594" in researcher
    assert "invalid_numeric_by_column" not in researcher
    assert "invalid_numeric_by_column" not in str(requests[4]["messages"])
    assert "Search was unavailable." in saved[0].read_text()
    assert "Why did coal decline?" in saved[0].read_text()
    assert "search_unavailable" in (evidence.directory / "journal.jsonl").read_text()
