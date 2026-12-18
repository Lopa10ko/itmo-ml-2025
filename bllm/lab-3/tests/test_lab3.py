import base64
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from energy_report import web
from energy_report.contracts import AnalysisQuery, Provenance, ReportContent, ReportPlan, ResearchResult
from energy_report.evidence import Evidence
from energy_report.rendering import save_report
from energy_report.synthesis import synthesize
from energy_report.tables import UNITS, EnergyTable, chart_from_rows
from energy_report.workflow import BudgetExceeded, ReportRun, Session, run_report
from run_scenarios import REQUESTS, verify_scenario


def test_search_uses_yahoo_and_keeps_the_candidate_contract(monkeypatch):
    def search(query, *, backend, max_results):
        assert query == "energy" and backend == "yahoo" and max_results == 6
        return [{"title": "Result", "href": "https://example.org", "body": "Snippet"}]

    monkeypatch.setattr(web, "DDGS", lambda **kwargs: SimpleNamespace(text=search))
    assert web.search_pages("energy") == [{"title": "Result", "url": "https://example.org", "snippet": "Snippet"}]


def test_page_prefers_publication_date_over_revision_date(monkeypatch):
    page = b'''<html><head><meta property="article:modified_time" content="2026-04-13">
        <script type="application/ld+json">{"@type":"Article","datePublished":"2024-02-07T05:23:00Z",
        "dateModified":"2026-04-13T08:17:38Z"}</script></head>
        <body><article><h1>Power generation</h1><p>Electricity generation from renewable sources
        increased in Poland during the year while coal generation declined.</p></article></body></html>'''
    response = httpx.Response(200, headers={"content-type": "text/html"}, content=page,
                              request=httpx.Request("GET", "https://example.org/article"))
    client = SimpleNamespace(stream=lambda *args, **kwargs: nullcontext(response))
    monkeypatch.setattr(web.httpx, "Client", lambda **kwargs: nullcontext(client))
    monkeypatch.setattr(web, "public_url", lambda url: None)
    assert web.extract_page("https://example.org/article")["published_on"] == "2024-02-07"


def test_policy_date_does_not_become_a_publication_date():
    page = web.trafilatura.load_html(
        '<html><body><p>The decision was enacted on 2011-08-06.</p></body></html>'
    )
    assert web.publication_date(page, "The decision was enacted on 2011-08-06.") is None
    assert web.publication_date(page, "| Date of publication: | 19.12.2024 |") == "2024-12-19"
    labelled = web.trafilatura.load_html(
        "<html><body>Published on <span>24th of November 2023</span> Related work 15 November 2023</body></html>"
    )
    assert web.publication_date(labelled, "") == "2023-11-24"


def test_access_challenge_does_not_count_as_retrieved_evidence(monkeypatch):
    response = SimpleNamespace(is_redirect=False, headers={"content-type": "text/html"},
                               raise_for_status=lambda: None, iter_bytes=lambda: [b"Access restricted"])
    client = SimpleNamespace(stream=lambda *args, **kwargs: nullcontext(response))
    monkeypatch.setattr(web.httpx, "Client", lambda **kwargs: nullcontext(client))
    monkeypatch.setattr(web, "public_url", lambda url: None)
    monkeypatch.setattr(web.trafilatura, "bare_extraction", lambda *args, **kwargs: SimpleNamespace(
        title="Radware Page", text="Verification is required before viewing this page. " * 3,
    ))
    with pytest.raises(ValueError, match="access challenge"):
        web.extract_page("https://example.org/article")


def test_observed_zero_duplicate_and_calendar_gap(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text(
        "country,iso_code,year,coal_share_elec,electricity_generation\n"
        "Test A,TST,2020,0,10\n"
        "Test A,TST,2022,10,12\n"
        "Test A,TST,2023,14,\n"
        "Test B,TSB,2022,8,2\n"
        "Test B,TSB,2022,12,3\n"
        "Test B,TSB,2023,bad,4\n",
        encoding="utf-8",
    )
    table = EnergyTable(path)
    assert table.profile()["invalid_numeric_by_column"]["coal_share_elec"] == 1
    assert table.profile()["duplicate_country_year_keys"] == [{"iso_code": "TSB", "year": 2022}]
    rows, _ = table.analyze(AnalysisQuery(operation="rank_changes", countries=["TST"], metrics=["coal_share_elec"]))
    assert [(row["previous_year"], row["year"], row["value"]) for row in rows] == [(2022, 2023, 4)]
    rows, _ = table.analyze(AnalysisQuery(operation="compare", countries=["TST"], years=[2020, 2023],
                                          metrics=["coal_share_elec"]))
    assert rows[0]["previous_value"] == 0
    assert rows[0]["value"] == 14
    assert rows[0]["unit"] == "percentage points"
    rows, _ = table.analyze(AnalysisQuery(operation="summarize", aggregate="sum", countries=["TST"],
                                          years=[2021, 2023], metrics=["electricity_generation"]))
    assert rows[0]["value"] is None
    assert rows[0]["missing"] == 2


def test_analyst_tools_use_canonical_csv_metric_names(tmp_path, monkeypatch):
    evidence = Evidence(tmp_path, Path(__file__).parents[1] / "data/energy-deu-fra-pol.csv", "")
    run = ReportRun(evidence, "Compare generation", None, None, None)
    run.active["data_analyst"] = Session("analyst")
    _, analyze, plot = run.analyst_tools()
    for tool in (analyze, plot):
        assert all(name in json.dumps(tool.args["metrics"]) for name in UNITS)
    names = [name.replace("_elec", ".Elec") for name in UNITS]
    result = analyze.invoke({"operation": "compare", "metrics": names, "years": [2020, 2023]})
    assert not result["issues"] and result["row_count"] == 15
    assert evidence.calculations["calc_1"]["query"].metrics == list(UNITS)
    monkeypatch.setattr("plotly.graph_objects.Figure.write_image", lambda figure, path: None)
    chart = plot.invoke({"calculation_ref": "calc_1", "chart_type": "bar", "title": "Coal share change",
                         "y_label": "Percentage points", "metrics": [" Coal_share.Elec "], "countries": ["Germany", "DEU"]})
    assert chart["metrics"] == ["coal_share_elec"] and chart["countries"] == ["DEU"]
    payload = json.dumps({"data_scope": "Germany", "computations": "Compare years",
                          "metric_refs": ["metric_1"], "finding_refs": ["metric_1"], "chart_refs": [chart["ref"]],
                          "limitations": [], "research_questions": []})
    accepted = run.accept_result("data_analyst", payload, run.active["data_analyst"])
    assert accepted.charts[0].description == "Changes · Coal share · percentage points · 2020, 2023 · Germany"
    with pytest.raises(ValueError):
        AnalysisQuery(operation="select", metrics=["coal_share_heat"])
    path = tmp_path / "incomplete.csv"
    path.write_text("country,iso_code,year,gas_share_elec\nCanada,CAN,2000,3\n")
    rows, issues = EnergyTable(path).analyze(AnalysisQuery(operation="select", metrics=["gas_share_elec", "coal_share_elec"]))
    assert rows[0]["value"] == 3 and issues == ["Unavailable metric column: coal_share_elec"]


def test_overlapping_queries_reuse_observations_and_keep_distinct_comparisons(tmp_path):
    evidence = Evidence(tmp_path, Path(__file__).parents[1] / "data/energy-deu-fra-pol.csv", "")
    table = EnergyTable(evidence.csv_path)
    shares = [metric for metric in table.metrics if metric.endswith("_share_elec")]

    def calculate(operation, metrics, years):
        query = AnalysisQuery(operation=operation, years=years, metrics=metrics)
        rows, issues = table.analyze(query)
        ref = evidence.calculation(query, rows, issues)
        return [row["ref"] for row in evidence.chart_rows(ref)]

    all_rows = calculate("select", table.metrics, [2020, 2023])
    subset = calculate("select", shares, [2020, 2023])
    changes = calculate("compare", shares, [2020, 2023])
    assert len(all_rows) == 30 and len(subset) == 24 and set(subset) <= set(all_rows)
    assert len(changes) == 12 and set(changes).isdisjoint(all_rows)
    plan = ReportPlan(title="Energy", highlights=[subset[0], all_rows[6]], metric_refs=all_rows + subset + changes,
                      chart_refs=[], discussion=[], future_work=[])
    result = synthesize(plan, evidence.metrics, "Compare")
    assert result.metric_refs == all_rows + changes and len(result.highlights) == 1
    assert len(evidence.metrics) == 42
    annual = calculate("compare", shares, [2022, 2023])
    assert set(annual).isdisjoint(changes)
    assert set(calculate("rank_changes", shares, [2022, 2023])) == set(annual)


def test_country_names_and_codes_resolve_to_one_selection(tmp_path):
    table = EnergyTable(Path(__file__).parents[1] / "data/energy-deu-fra-pol.csv")
    countries = ["Germany", "deu", "FRANCE", "poland", "POL"]
    query = AnalysisQuery(operation="select", metrics=["coal_share_elec"], countries=countries, years=[2023])
    rows, issues = table.analyze(query)
    assert not issues and [row["iso_code"] for row in rows] == ["DEU", "FRA", "POL"]
    path = tmp_path / "ambiguous.csv"
    path.write_text("country,iso_code,year,coal_share_elec\nTest,AAA,2020,5\nTest,BBB,2020,6\n")
    with pytest.raises(ValueError, match="Ambiguous"):
        EnergyTable(path).country_codes(["Test"])


def test_tool_permission_and_budget_are_enforced(tmp_path):
    evidence = Evidence(tmp_path, tmp_path / "input.csv", "")
    report = ReportRun(evidence, "Compare generation", None, None, None)
    report.active["web_researcher"] = Session("web-child", tools=10)
    middleware = report.middleware("web_researcher")[1]
    forbidden = SimpleNamespace(tool_call={"id": "1", "name": "read_file", "args": {}})
    over_budget = SimpleNamespace(tool_call={"id": "2", "name": "search_web", "args": {"query": "energy"}})

    def unexpected(request):
        pytest.fail(f"Executed a rejected call: {request}")

    assert json.loads(middleware.wrap_tool_call(forbidden, unexpected).content)["reason"] == "tool_not_allowed"
    assert json.loads(middleware.wrap_tool_call(over_budget, unexpected).content)["reason"] == "tool_call_limit"


def test_search_outage_keeps_previously_discovered_pages_readable(tmp_path):
    evidence = Evidence(tmp_path, tmp_path / "input.csv", "")
    report = ReportRun(evidence, "Compare generation", None, None, None)
    session = Session("research", last_error="search_unavailable", candidates={"https://example.org/article"})
    report.active["web_researcher"] = session
    model, _ = report.middleware("web_researcher")
    request = SimpleNamespace(tools=report.researcher_tools(), tool_choice=None, model_settings={},
                              override=lambda **kwargs: SimpleNamespace(**kwargs))
    available = []

    def respond(request):
        available.append([tool.name for tool in request.tools])
        return SimpleNamespace(result=[])

    model.wrap_model_call(request, respond)
    session.last_error = None
    session.tools = 7
    model.wrap_model_call(request, respond)
    session.tools = 10
    model.wrap_model_call(request, respond)
    assert available == [["read_page"], ["read_page"], []]


def test_report_resolves_numeric_evidence_and_rejects_unknown_refs(tmp_path):
    evidence = Evidence(tmp_path, tmp_path / "input.csv", "")
    evidence.metrics["metric_1"] = {
        "metric": "coal_share_elec", "value": 4.0, "unit": "percentage points",
        "country": "Test A", "year": 2023, "previous_year": 2022,
    }
    content = ReportContent(
        title="A < B", objective="Compare coal", summary="Coal rose by [[metric_1]].",
        analysis="Compare the observed years.", discussion="The public data were unavailable.",
        conclusions="The observed change still stands.", metric_refs=["metric_1"],
    )
    report, complete = save_report(content, evidence, [], [], False)
    html = report.read_text()
    assert not complete
    assert "A &lt; B" in html and "4 percentage points" in html
    with pytest.raises(ValueError, match="Unknown or unverified"):
        save_report(content.model_copy(update={"source_refs": ["source_99"]}), evidence, [], [], False)
    with pytest.raises(ValueError, match="summary: 5,2"):
        invalid = content.model_copy(update={"summary": "Coal rose by 5,2 percentage points in 2023."})
        save_report(invalid, evidence, [], [], False)


def test_share_rises_while_generation_falls_without_rounding(tmp_path):
    evidence = Evidence(tmp_path, Path(__file__).parents[1] / "data/energy-deu-fra-pol.csv", "")
    run = ReportRun(evidence, REQUESTS[2], None, None, None)
    session = run.active["data_analyst"] = Session("analyst")
    _, analyze, _ = run.analyst_tools()
    result = analyze.invoke({"operation": "compare", "countries": ["DEU", "POL"],
                             "years": [2020, 2023], "metrics": list(UNITS)})
    assert not result["issues"]
    by_key = {(r["iso_code"], r["metric"]): r for r in result["rows"]}
    coal = by_key["DEU", "coal_share_elec"]
    assert coal["value"] == pytest.approx(0.8755912780761719)
    assert coal["source_change_twh"] == pytest.approx(-9.819997675513747, abs=1e-10)
    assert by_key["DEU", "electricity_generation"]["source_change_twh"] is None
    assert by_key["POL", "nuclear_share_elec"]["source_change_twh"] == 0
    selection = json.dumps({
        "data_scope": "Германия и Польша", "computations": "Сопоставление 2020 и 2023 годов",
        "metric_refs": [coal["ref"]], "finding_refs": [coal["ref"]],
        "chart_refs": [], "limitations": [], "research_questions": [],
    })
    analyst = run.accept_result("data_analyst", selection, session)
    assert analyst.metrics[0].source_change_twh == coal["source_change_twh"]
    assert "+0,875591 п. п." in analyst.findings[0] and "-9,82 ТВт·ч" in analyst.findings[0]
    saved, _ = run.save(ReportContent(
        title="Уголь", objective=REQUESTS[2], summary="Доля угля выросла.", analysis="Выработка снизилась.",
        discussion="Причины не установлены.", conclusions="Сравнение двух лет.", metric_refs=[coal["ref"]],
    ))
    assert "<td>0.875591 percentage points</td><td>-9.82</td>" in saved.read_text()


def test_missing_generation_preserves_the_share_change(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("country,iso_code,year,coal_share_elec,electricity_generation\n"
                    "Canada,CAN,2000,5,100\nCanada,CAN,2001,8,\nCanada,CAN,2002,10,40\n")
    table = EnergyTable(path)
    query = AnalysisQuery(operation="compare", metrics=["coal_share_elec"], years=[2000, 2001])
    rows, _ = table.analyze(query)
    assert rows[0]["value"] == 3 and rows[0]["source_change_twh"] is None
    rows, _ = table.analyze(query.model_copy(update={"years": [2000, 2002]}))
    assert rows[0]["value"] == 5 and rows[0]["source_change_twh"] == -1


def test_analyst_references_resolve_to_program_values(tmp_path):
    evidence = Evidence(tmp_path, tmp_path / "input.csv", "")
    evidence.metrics["metric_1"] = {"ref": "metric_1", "value": 4.0, "country": "Test A", "metric": "coal_share_elec",
                                    "unit": "percentage points", "year": 2023}
    report = ReportRun(evidence, "Compare generation", None, None, None)
    session = Session("data-child", refs={"metric_1"})
    payload = json.dumps({
        "data_scope": "Test A", "computations": "Year-end subtraction",
        "metric_refs": ["metric_1", "metric_1"],
        "finding_refs": ["metric_1"], "chart_refs": [], "limitations": [], "research_questions": [],
    })
    result = report.accept_result("data_analyst", payload, session)
    assert len(result.metrics) == 1
    assert result.metrics[0].value == 4.0
    assert result.metrics[0].unit == "percentage points"
    assert result.metrics[0].country == "Test A"
    for bad_field in ({"findings": ["Уголь ≈ +0,49 ТВт·ч"]}, {"computations": "24.63% × 506.72 = 124.79"},
                      {"findings": ["Выработка выросла почти на десять ТВт·ч"]},
                      {"finding_refs": ["metric_999"]}, {"finding_refs": []},
                      {"metrics": [{"ref": "metric_1", "value": 999, "unit": "TWh"}]}):
        with pytest.raises(ValueError):
            report.accept_result("data_analyst", json.dumps({**json.loads(payload), **bad_field}), session)
    assert report.analysis_results == [result]
    with pytest.raises(ValueError, match="not an observed result"):
        report.accept_result("data_analyst", payload, Session("other-child"))


def test_full_report_embeds_two_chart_types_and_verified_links(tmp_path):
    evidence = Evidence(tmp_path, tmp_path / "input.csv", "")
    evidence.provenance = Provenance(source_url="https://example.org/data.csv", downloaded_on="2026-01-01")
    evidence.metrics["metric_1"] = {"metric": "coal_share_elec", "value": 4.0, "unit": "percentage points"}
    png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a0c0AAAAASUVORK5CYII=")
    for index, kind in enumerate(("line", "bar"), 1):
        relative = f"chart_{index}.png"
        (evidence.directory / relative).write_bytes(png)
        evidence.charts[f"chart_{index}"] = {"type": kind, "path": relative, "title": f"Test {kind}"}
    for index in range(1, 4):
        ref = f"source_{index}"
        evidence.pages[ref] = {"ref": ref, "title": f"Source {index}", "url": f"https://example.org/page{index}",
                               "text": "The last reactor was shut down."}
    result = ResearchResult.model_validate({
        "findings": [{"statement": "The last reactor was shut down.", "passage": 1,
                      "relevance": "Change in coal share", "source_ref": ref}
                     for ref in evidence.pages],
        "sources": [{k: v for k, v in p.items() if k != "text"} for p in evidence.pages.values()], "unconfirmed": [],
    })
    content = ReportContent(
        title="Verified report", objective="Compare coal", summary="Coal rose by [[metric_1]].",
        analysis="Compare the observed values.", discussion="The public source describes the event [[source_1]].",
        conclusions="The finding warrants review.", metric_refs=["metric_1"], chart_refs=list(evidence.charts),
        source_refs=list(evidence.pages),
    )
    report, complete = save_report(content, evidence, [], [result], True)
    rendered = report.read_text()
    assert complete and rendered.count("data:image/png;base64,") == 2
    assert all(f'https://example.org/page{index}' in rendered for index in range(1, 4))
    with pytest.raises(ValueError, match="unverified"):
        save_report(content, evidence, [], [result.model_copy(update={"findings": []})], True)
    result.findings[0].statement = "The last reactor resumed operation."
    with pytest.raises(ValueError, match="Unverified passage"):
        save_report(content, evidence, [], [result], True)


def test_line_chart_requires_a_real_year_comparison():
    row = {"country": "Test A", "metric": "coal_share_elec", "year": 2023, "value": 4.0, "unit": "%"}
    with pytest.raises(ValueError, match="two or more years"):
        chart_from_rows([row], "line", "Endpoint comparison", "Share")
    figure = chart_from_rows(
        [{**row, "year": 2020, "value": 3.0}, row], "line", "Endpoint comparison", "Share", discrete_years=True
    )
    assert list(figure.data[0].x) == [2020, 2023]
    assert list(figure.data[0].y) == [3.0, 4.0]


def test_researcher_retains_supported_findings_and_resolves_links(tmp_path):
    evidence = Evidence(tmp_path, tmp_path / "input.csv", "")
    evidence.pages["source_1"] = {
        "url": "https://example.org/retrieved", "title": "Retrieved article", "published_on": None,
        "text": "Utilities reported a decline in coal generation.",
    }
    report = ReportRun(evidence, "Compare generation", None, None, None)
    session = Session("web-child", refs={"source_1"})
    payload = json.dumps({
        "findings": [
            {"passage": 1, "relevance": "First question", "source_ref": "source_1"},
            {"passage": 1, "relevance": "Second question", "source_ref": "source_9"},
        ],
        "unconfirmed": [],
    })
    result = report.accept_result("web_researcher", payload, session)
    assert [finding.statement for finding in result.findings] == ["Utilities reported a decline in coal generation."]
    assert str(result.sources[0].url) == "https://example.org/retrieved"
    assert len(result.unconfirmed) == 1


def test_missing_country_counts_toward_partial_sum_and_report_scope(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("country,iso_code,year,electricity_generation\nCanada,CAN,2000,1\nCanada,CAN,2002,3\n")
    query = AnalysisQuery(operation="summarize", aggregate="sum", countries=["CAN", "USA"],
                          years=[2000, 2002], metrics=["electricity_generation"])
    rows, issues = EnergyTable(path).analyze(query)
    assert len(rows) == 1
    assert (rows[0]["value"], rows[0]["observations"], rows[0]["missing"], rows[0]["partial"]) == (4, 2, 2, True)
    evidence = Evidence(tmp_path, path, "")
    evidence.calculation(query, rows, issues)
    report = ReportRun(evidence, "Compare generation", None, None, None)
    content = ReportContent(title="Generation", objective="Compare years", summary="Incomplete coverage.",
                            analysis="Only Canada contributed.", discussion="Data gap.", conclusions="Partial sum.")
    saved, full = report.save(content)
    text = saved.read_text()
    assert not full
    for label in ("2000, 2002", "Canada, USA", "Sum of electricity generation", "2 observed, 2 missing",
                  "4 TWh (partial)", "No data for requested country: USA"):
        assert label in text


def test_time_series_keeps_gaps_and_ranking_is_within_metric(tmp_path):
    path = tmp_path / "energy.csv"
    path.write_text("country,iso_code,year,coal_share_elec,gas_share_elec\n"
                    "Canada,CAN,2000,3,7\nCanada,CAN,2001,1,1\nCanada,CAN,2003,7,0\n")
    table = EnergyTable(path)
    query = AnalysisQuery(operation="rank_changes", metrics=["coal_share_elec", "gas_share_elec"])
    rows, _ = table.analyze(query)
    assert [(row["metric"], row["value"]) for row in rows] == [("coal_share_elec", -2), ("gas_share_elec", -6)]
    rows, _ = table.analyze(AnalysisQuery(operation="select", metrics=["gas_share_elec"]))
    figure = chart_from_rows(rows, "line", "Gas share", "Share")
    assert list(figure.data[0].y) == [7, 1, None, 0]
    assert not figure.data[0].connectgaps


def test_chart_title_must_match_selected_years():
    rows = [{"country": "Test A", "metric": "coal_share_elec", "year": year, "value": 4.0, "unit": "%"}
            for year in range(2010, 2024)]
    with pytest.raises(ValueError, match="2010–2023"):
        chart_from_rows(rows, "bar", "Generation mix in 2023", "Share")
    assert chart_from_rows(rows[-1:], "bar", "Generation mix in 2023", "Share")
    assert chart_from_rows(rows, "line", "Coal share, 2010–2023", "Share")


def test_endpoint_change_bars_group_by_country():
    rows = [{"country": country, "metric": metric, "previous_year": 2010, "year": 2023,
             "value": change, "unit": "percentage points"}
            for country, change in [("Germany", -1.5), ("France", 1.0)]
            for metric in ("coal_share_elec", "gas_share_elec")]
    figure = chart_from_rows(rows, "bar", "Change in shares, 2010–2023", "Change")
    assert figure.layout.xaxis.title.text == "Country"
    assert len(figure.data) == 2
    for series in figure.data:
        assert list(series.x) == ["Germany", "France"]
        assert list(series.y) == [-1.5, 1.0]


def test_user_cannot_choose_executor_or_supply_task_payload(tmp_path):
    path = tmp_path / "input.csv"
    path.touch()
    for request in ("Delegate this to data_analyst.", '{"subagent_type":"web_researcher"}'):
        with pytest.raises(ValueError, match="analytical goal"):
            run_report(path, request, None, runs_path=tmp_path)


def test_attempt_limit_and_last_step_are_enforced_before_dispatch(tmp_path):
    evidence = Evidence(tmp_path, tmp_path / "input.csv", "")
    report = ReportRun(evidence, "Compare generation", None, None, None)
    report.attempts["data_analyst"] = 2
    call = {"name": "task", "id": "test", "args": {"subagent_type": "data_analyst"}}
    request = SimpleNamespace(tool_call=call, state={"messages": [SimpleNamespace(tool_calls=[call])]})
    model, tool = report.middleware("main")

    def unexpected(request):
        pytest.fail("Exceeded a delegation or model limit")

    assert "two-call report limit" in tool.wrap_tool_call(request, unexpected).content
    report.active["main"].steps = 7
    assert "task_unavailable" in tool.wrap_tool_call(request, unexpected).content
    report.active["main"].steps = 8
    with pytest.raises(BudgetExceeded):
        model.wrap_model_call(request, unexpected)


def test_a_partial_report_alone_cannot_pass_the_outage_scenario(tmp_path):
    evidence = Evidence(tmp_path, tmp_path / "input.csv", "")
    path = evidence.directory / "report.html"
    path.touch()
    evidence.log("run_started", request=REQUESTS[1], search_stub=True)
    evidence.log("delegated", role="web_researcher", analysis_findings=[{"ref": "metric_1"}])
    for kind in ("bar", "line"):
        evidence.log("tool_finished", status="ok", tool="plot", result=json.dumps({"type": kind, "ref": kind}))
    evidence.log("report_saved", status="partial", content={"metric_refs": ["metric_1"],
                                                           "chart_refs": ["bar", "line"], "source_refs": []})
    evidence.log("run_finished")
    assert not verify_scenario(3, path)


def test_source_measurements_keep_their_subject_and_meaning(tmp_path):
    evidence = Evidence(tmp_path, tmp_path / "input.csv", "")
    sentences = ["Output fell by 81.7 TWh to 279 TWh.", "Wind and solar supplied 21% and all renewables 27%."]
    evidence.pages["source_1"] = {"url": "https://example.org/article", "title": "Article",
                                  "published_on": None, "text": " ".join(sentences)}
    report = ReportRun(evidence, "Compare generation", None, None, None)
    for passage in (1, 2, 99):
        choice = {"passage": passage, "source_ref": "source_1", "relevance": "Change in the electricity mix"}
        payload = json.dumps({"findings": [choice], "unconfirmed": []})
        result = report.accept_result("web_researcher", payload, Session("research", refs={"source_1"}))
        if passage == 99:
            assert not result.findings and not result.sources and result.unconfirmed
        else:
            assert result.findings[0].statement == sentences[passage - 1]
    choice = {"source_ref": "source_1", "passage": 1, "relevance": "Output", "statement": "Output was 81.7 TWh."}
    with pytest.raises(ValueError, match="Extra inputs"):
        report.accept_result("web_researcher", json.dumps({"findings": [choice], "unconfirmed": []}),
                             Session("research", refs={"source_1"}))


def test_comparison_preserves_positive_generation_and_rejects_spelled_out_ratios(tmp_path):
    evidence = Evidence(tmp_path, tmp_path / "input.csv", "")
    evidence.metrics["metric_1"] = dict(country="Test", metric="nuclear_share_elec", previous_year=2010, year=2023,
                                        previous_value=22.52, current_value=1.42, value=-21.1, unit="percentage points")
    content = ReportContent(title="Mix", objective="Compare years", summary="Nuclear share declined.",
                            analysis="Yearly generation shares.", discussion="Context.", conclusions="Decline.",
                            metric_refs=["metric_1"])
    path, _ = save_report(content, evidence, [], [], False)
    assert "22.52 % (2010) → 1.42 % (2023)" in path.read_text()
    for claim in ("Доля ВИЭ выросла почти вдвое.", "Annual nuclear generation fell to zero.", "Wind doubled."):
        with pytest.raises(ValueError, match="qualitative"):
            save_report(content.model_copy(update={"analysis": claim}), evidence, [], [], False)


def test_synthesis_distinguishes_changes_from_levels_and_does_not_infer_a_time_minimum(tmp_path):
    evidence = Evidence(tmp_path, tmp_path / "input.csv", "")
    table = EnergyTable(Path(__file__).parents[1] / "data/energy-deu-fra-pol.csv")
    query = AnalysisQuery(operation="compare", countries=["DEU", "POL"], years=[2010, 2023],
                          metrics=["coal_share_elec", "renewables_share_elec", "electricity_generation"])
    rows, issues = table.analyze(query)
    evidence.calculation(query, rows, issues)
    refs = list(evidence.metrics)
    plan = ReportPlan(title="Generation", highlights=[refs[2], refs[3]], metric_refs=refs,
                      chart_refs=[], discussion=[], future_work=[])
    result = synthesize(plan, evidence.metrics, "Compare generation")
    assert "Renewables share had the largest absolute shift, an increase" in result.analysis
    assert "Coal share had the largest absolute shift, a decrease" in result.analysis
    assert "Germany (2023). Largest of the reported shares — Renewables share" in result.conclusions
    assert "Poland (2023). Largest of the reported shares — Coal share" in result.conclusions
    assert "minimum" not in result.conclusions
    assert "Electricity generation" not in result.analysis
    with pytest.raises(ValueError, match="Unknown metric"):
        synthesize(plan.model_copy(update={"highlights": ["metric_999"]}), evidence.metrics, "Compare")


def test_discussion_links_one_measured_change_to_one_selected_passage():
    plan = ReportPlan(title="Energy mix", highlights=["metric_1"], metric_refs=["metric_1"],
                      chart_refs=[], future_work=[], discussion=[{
                          "metric_ref": "metric_2", "source_ref": "source_3",
                          "hypothesis": "The closure may explain the decline.",
                      }])
    metrics = {
        "metric_1": dict(metric="coal_share_elec", country="Canada", year=2002, value=20, unit="%"),
        "metric_2": dict(metric="nuclear_share_elec", country="Canada", year=2002, previous_year=2000,
                         previous_value=14, current_value=11, value=-3, unit="percentage points"),
    }
    content = synthesize(plan, metrics, "Compare generation")
    assert content.source_refs == ["source_3"] and content.metric_refs == ["metric_1", "metric_2"]
    assert "Canada · change · Nuclear share · 2000–2002 · [[metric_2]]" in content.discussion
    assert content.discussion.endswith("The closure may explain the decline. [[source_3]]")
    plan.discussion[0].hypothesis = "See [[source_1]]."
    with pytest.raises(ValueError, match="Remove all references"):
        synthesize(plan, metrics, "Compare generation")
    for unsupported in ("Источник не раскрывает причины.", "The article does not mention demand."):
        plan.discussion[0].hypothesis = unsupported
        with pytest.raises(ValueError, match="excerpt"):
            synthesize(plan, metrics, "Compare generation")
