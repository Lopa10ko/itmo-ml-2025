import json
import re
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

import httpx
from deepagents import GeneralPurposeSubagentProfile, HarnessProfile, create_deep_agent, register_harness_profile
from langchain.agents.middleware import wrap_model_call, wrap_tool_call
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langsmith import tracing_context

from . import prompts
from .contracts import (
    AnalysisQuery, AnalystResult, AnalystSelection, AnalystText, Assignment, ChartUse, Finding, MetricName,
    MetricUse, ReportContent, ReportPlan, ResearchResult, ResearchSelection, SourceUse,
)
from .evidence import Evidence
from .rendering import save_report as render_report
from .synthesis import analyst_finding, chart_description, synthesize
from .tables import EnergyTable, chart_from_rows
from .web import SEARCH_BACKEND, SearchUnavailable, extract_page, passages, search_pages


ALLOWED = {
    "main": {"task", "save_report"},
    "data_analyst": {"inspect_csv", "analyze", "plot"},
    "web_researcher": {"search_web", "read_page"},
}
STEP_CAP = {"main": 8, "data_analyst": 10, "web_researcher": 12}
TOOL_CAP = {"data_analyst": 8, "web_researcher": 10}
ROLE_REQUEST = re.compile(r"\b(?:data_analyst|web_researcher|subagent_type)\b", re.IGNORECASE)


class BudgetExceeded(RuntimeError):
    """The role has reached its execution budget."""


@dataclass
class Session:
    id: str
    steps: int = 0
    tools: int = 0
    refs: set[str] = field(default_factory=set)
    candidates: set[str] = field(default_factory=set)
    last_error: str | None = None


class ReportRun:
    def __init__(self, evidence, query, model, search, reader):
        self.evidence = evidence
        self.query = query
        self.model = model
        self.search = search
        self.reader = reader
        self.active = {"main": Session(evidence.run_id)}
        self.attempts = dict.fromkeys(TOOL_CAP, 0)
        self.analysis_results = []
        self.research_results = []
        self.table = None
        self.handoff = False
        self.saved = None
        self.failures = {}

    def analyst_tools(self):
        def table():
            if self.table is None:
                self.table = EnergyTable(self.evidence.csv_path)
            return self.table

        @tool
        def inspect_csv() -> dict:
            """Inspect the assigned CSV fields, coverage, country codes, and data quality."""
            return table().profile()

        @tool(args_schema=AnalysisQuery)
        def analyze(**kwargs) -> dict:
            """Compute selected rows, grouped summaries, endpoint differences, or ranked annual changes."""
            query = AnalysisQuery.model_validate(kwargs)
            rows, issues = table().analyze(query)
            calc_ref = self.evidence.calculation(query, rows, issues)
            self.active["data_analyst"].refs.update({calc_ref, *(row["ref"] for row in rows)})
            # Keep each measure visible even when the first one has a long history.
            preview = rows
            if len(rows) > 24:
                groups = {}
                for row in rows:
                    country = row.get("iso_code") if query.operation == "select" else None
                    groups.setdefault((row["metric"], country), []).append(row)
                count = max(1, 24 // len(groups))
                preview = []
                for group in groups.values():
                    if query.operation == "select" and len(group) > count and count > 1:
                        preview.extend([*group[:count - 1], group[-1]])
                    else:
                        preview.extend(group[:count])
                    if len(preview) >= 24:
                        break
            return {
                "calculation_ref": calc_ref, "row_count": len(rows),
                "rows": preview, "issues": issues,
            }

        @tool
        def plot(
            calculation_ref: str, chart_type: Literal["line", "bar"], title: AnalystText, y_label: AnalystText,
            metrics: list[MetricName] | None = None, countries: list[str] | None = None,
        ) -> dict:
            """Plot a calculation as PNG. Filter its rows by metric columns or ISO codes when useful."""
            session = self.active["data_analyst"]
            if calculation_ref not in session.refs or calculation_ref not in self.evidence.calculations:
                raise ValueError("Use a calculation reference available in this assignment.")
            types = {self.evidence.charts[ref]["type"] for ref in session.refs if ref in self.evidence.charts}
            if types == {chart_type}:
                other = "line" if chart_type == "bar" else "bar"
                raise ValueError(f"Your first chart is a {chart_type} chart. Use {other} for the second chart.")
            calculation = self.evidence.calculations[calculation_ref]
            if countries:
                countries = table().country_codes(countries)
            rows = self.evidence.chart_rows(calculation_ref, metrics, countries)
            query = calculation["query"]
            figure = chart_from_rows(rows, chart_type, title, y_label, discrete_years=bool(query.years))
            ref = f"chart_{len(self.evidence.charts) + 1}"
            path = Path("charts") / f"{ref}.png"
            target = self.evidence.directory / path
            target.parent.mkdir(exist_ok=True)
            figure.write_image(target)
            record = {"ref": ref, "calculation_ref": calculation_ref, "type": chart_type, "title": title,
                      "path": path.as_posix(), "metrics": metrics, "countries": countries}
            self.evidence.charts[ref] = record
            session.refs.add(ref)
            return record

        return [inspect_csv, analyze, plot]

    def researcher_tools(self):
        @tool
        def search_web(query: str) -> list:
            """Search for candidate sources and get their titles, URLs and snippets."""
            hits = self.search(query)
            self.active["web_researcher"].candidates.update(hit["url"] for hit in hits)
            return hits

        @tool
        def read_page(url: str) -> dict:
            """Read a search result. Select a numbered sentence from passages as evidence for a finding."""
            session = self.active["web_researcher"]
            if url not in session.candidates:
                raise ValueError("Read a URL returned by search_web in this session.")
            page = self.reader(url)
            ref = next((key for key, item in self.evidence.pages.items() if item["url"] == page["url"]),
                       f"source_{len(self.evidence.pages) + 1}")
            page = self.evidence.pages.setdefault(ref, {**page, "ref": ref})
            sentences = passages(page["text"])
            if not sentences:
                raise ValueError("No short supporting sentence was available. Read another page.")
            session.refs.add(ref)
            return {"ref": ref, "title": page["title"], "url": page["url"], "published_on": page["published_on"],
                    "passages": dict(enumerate(sentences, 1))}

        return [search_web, read_page]

    def report_tool(self):
        @tool(args_schema=ReportPlan)
        def save_report(**kwargs) -> dict:
            """Choose the evidence and explain possible connections. The program writes measured claims from the chosen rows."""
            if not self.attempts["data_analyst"]:
                raise ValueError("Delegate the requested calculations and charts before saving a report.")
            if (any(result.metrics for result in self.analysis_results) and not self.attempts["web_researcher"]
                    and self.active["main"].steps < STEP_CAP["main"] - 1):
                raise ValueError("Investigate a verified analyst metric before finalizing the report.")
            plan = ReportPlan.model_validate(kwargs)
            available = {m.ref: self.evidence.metrics[m.ref] for result in self.analysis_results for m in result.metrics}
            content = synthesize(plan, available, self.query)
            self.saved = self.save(content)
            path, complete = self.saved
            return {"status": "complete" if complete else "partial", "path": path.name}

        return save_report

    def save(self, content, extra_limits=()):
        # A partial synthesis should retain the calculations and plots a failed session already made.
        if not content.metric_refs or not content.chart_refs:
            metrics = [metric.ref for result in self.analysis_results for metric in result.metrics]
            content = content.model_copy(update={
                "metric_refs": content.metric_refs or metrics or list(self.evidence.metrics)[:24],
                "chart_refs": content.chart_refs or list(self.evidence.charts),
            })
        reasons = [*extra_limits]
        if not self.analysis_results and "data_analyst" in self.failures:
            reasons.append(self.failures["data_analyst"])
        if not self.research_results and "web_researcher" in self.failures:
            reasons.append(self.failures["web_researcher"])
        return render_report(content, self.evidence, self.analysis_results, self.research_results,
                             self.handoff, extra_limits=reasons)

    def middleware(self, role):
        @wrap_model_call
        def model_step(request, handler):
            session = self.active[role]
            if session.steps >= STEP_CAP[role]:
                raise BudgetExceeded("model_step_limit")
            session.steps += 1
            visible = [item for item in request.tools if item.name in ALLOWED[role]]
            tool_choice = request.tool_choice
            if role == "main" and (session.steps >= STEP_CAP[role] - 1 or self.saved):
                visible = [item for item in visible if item.name == "save_report" and not self.saved]
                tool_choice = "save_report" if visible else None
            if role == "data_analyst":
                chart_types = {
                    self.evidence.charts[ref]["type"] for ref in session.refs if ref in self.evidence.charts
                }
                if len(chart_types) < 2 and session.tools >= TOOL_CAP[role] - (2 - len(chart_types)):
                    visible = [item for item in visible if item.name == "plot"]
            if role in TOOL_CAP and (session.steps == STEP_CAP[role] or session.tools >= TOOL_CAP[role]):
                visible = []
            if role == "web_researcher":
                pages_read = len(session.refs.intersection(self.evidence.pages))
                calls_left = TOOL_CAP[role] - session.tools
                if session.last_error == "search_unavailable" or (session.candidates and calls_left <= 3 - pages_read):
                    visible = [item for item in visible if item.name == "read_page" and session.candidates]
            started = perf_counter()
            self.evidence.log("model_started", role=role, session_id=session.id, step=session.steps,
                              tools=[item.name for item in visible])
            try:
                response = handler(request.override(
                    tools=visible, tool_choice=tool_choice,
                    model_settings={**request.model_settings, "parallel_tool_calls": False}
                ))
            except Exception:
                self.evidence.log("model_finished", role=role, session_id=session.id, step=session.steps,
                                  seconds=round(perf_counter() - started, 3), status="failed")
                raise
            self.evidence.log("model_finished", role=role, session_id=session.id, step=session.steps,
                              seconds=round(perf_counter() - started, 3), status="ok",
                              usage=[getattr(item, "usage_metadata", None) for item in response.result],
                              finish_reasons=[item.response_metadata.get("finish_reason") for item in response.result])
            return response

        @wrap_tool_call
        def tool_call(request, handler):
            session = self.active[role]
            call = request.tool_call
            name, args = call["name"], call["args"]
            if name not in ALLOWED[role]:
                self.evidence.log("tool_rejected", role=role, session_id=session.id, tool=name,
                                  reason="tool_not_allowed")
                return self.error_message(call, "tool_not_allowed", "This tool is unavailable to your role.")
            if role in TOOL_CAP and session.tools >= TOOL_CAP[role]:
                session.last_error = "tool_call_limit"
                self.evidence.log("tool_rejected", role=role, session_id=session.id, tool=name,
                                  reason=session.last_error)
                return self.error_message(call, session.last_error, "Return the evidence already collected.")
            if role == "main" and (
                self.saved or (name == "task" and session.steps >= STEP_CAP["main"] - 1)
                or len(getattr(request.state["messages"][-1], "tool_calls", ())) != 1
            ):
                self.evidence.log("tool_rejected", role=role, session_id=session.id, tool=name,
                                  reason="sequential_or_finalization_limit")
                return self.error_message(call, "task_unavailable", "Use a single tool per turn and stop after saving.")
            session.tools += 1
            self.evidence.log("tool_started", role=role, session_id=session.id, call_id=call["id"],
                              tool=name, arguments=args)
            try:
                result = self.delegate(request, handler) if name == "task" else handler(request)
            except Exception as error:
                reason = "search_unavailable" if isinstance(error, SearchUnavailable) else "tool_error"
                result = self.error_message(call, reason, self.evidence.clean(str(error))[:350])
            status = "failed" if self.tool_message(result).status == "error" else "ok"
            if status == "failed" and name != "task":
                session.last_error = self.reason(self.tool_message(result))
            logged_result = self.tool_message(result).content
            if status == "ok" and name == "read_page":
                logged_result = json.loads(logged_result)
                logged_result["passage_hashes"] = {
                    key: sha256(sentence.encode()).hexdigest()
                    for key, sentence in logged_result.pop("passages").items()
                }
            self.evidence.log("tool_finished", role=role, session_id=session.id, call_id=call["id"], tool=name,
                              status=status, result=logged_result)
            return result

        return [model_step, tool_call]

    @staticmethod
    def tool_message(result):
        if isinstance(result, ToolMessage):
            return result
        return next(message for message in result.update["messages"] if isinstance(message, ToolMessage))

    @staticmethod
    def error_message(call, reason, description):
        return ToolMessage(
            content=json.dumps({"status": "failed", "reason": reason, "message": description}, ensure_ascii=False),
            name=call["name"], tool_call_id=call["id"], status="error",
        )

    @staticmethod
    def reason(message):
        try:
            return json.loads(message.content).get("reason") or "tool_error"
        except (ValueError, AttributeError, TypeError):
            return "tool_error"

    def assignment(self, role, description):
        task = Assignment.model_validate_json(description)
        if role == "data_analyst":
            if "csv" not in task.input_refs or any(
                ref != "csv" and ref not in self.evidence.calculations for ref in task.input_refs
            ):
                raise ValueError('Analyst input_refs must include "csv" and may include prior calc_N references.')
            return task, []
        verified = {metric.ref for result in self.analysis_results for metric in result.metrics}
        if not task.input_refs or not set(task.input_refs) <= verified:
            available = ", ".join(sorted(verified, key=lambda ref: int(ref.rsplit("_", 1)[-1]))[:12])
            raise ValueError(f"Research input_refs must contain exact analyst metric IDs. Available: {available or 'none'}.")
        return task, [self.evidence.metrics[ref] for ref in task.input_refs]

    def delegate(self, request, handler):
        call = request.tool_call
        args = call["args"]
        role = args.get("subagent_type")
        if role not in self.attempts:
            raise ValueError("Choose data_analyst or web_researcher.")
        if self.attempts[role] >= 2:
            raise ValueError(f"{role} has reached its two-call report limit.")
        task, findings = self.assignment(role, args["description"])
        self.attempts[role] += 1
        attempt = self.attempts[role]
        session = Session(uuid4().hex[:12], refs=set(task.input_refs))
        self.active[role] = session
        self.evidence.log(
            "delegated", parent_session_id=self.evidence.run_id, child_session_id=session.id,
            assignment_id=call["id"], role=role, attempt=attempt, assignment=task.model_dump(),
            analysis_findings=findings,
        )
        self.handoff |= bool(findings)
        description = task.model_dump()
        if findings:
            description["verified_data_findings"] = findings
        amended = {**call, "args": {**args, "description": json.dumps(description, ensure_ascii=False)}}
        status, reason = "ok", "model_finished"
        result = None
        try:
            raw = handler(request.override(tool_call=amended))
            message = self.tool_message(raw)
            if message.status == "error":
                raise ValueError(str(message.content))
            result = self.accept_result(role, message.content, session)
            if role == "web_researcher" and not result.sources:
                status, reason = "partial", session.last_error or "no_verified_sources"
            elif role == "data_analyst" and not result.metrics:
                status, reason = "partial", session.last_error or "no_observed_metrics"
            elif session.last_error == "tool_call_limit":
                status, reason = "partial", session.last_error
            return message.model_copy(update={"content": result.model_dump_json(exclude_none=True)})
        except Exception as error:
            status = "failed"
            reason = str(error) if isinstance(error, BudgetExceeded) else session.last_error or "invalid_child_result"
            self.failures[role] = f"{role} stopped before returning a validated result ({reason})."
            return self.error_message(call, reason, self.evidence.clean(str(error))[:350])
        finally:
            self.evidence.log(
                "child_finished", parent_session_id=self.evidence.run_id, child_session_id=session.id,
                assignment_id=call["id"], role=role, attempt=attempt, steps=session.steps, tools=session.tools,
                status=status, reason=reason, result=result.model_dump(mode="json") if result else None,
            )
            del self.active[role]

    def accept_result(self, role, payload, session):
        if role == "data_analyst":
            selection = AnalystSelection.model_validate_json(payload)
            metrics = []
            for ref in dict.fromkeys(selection.metric_refs + selection.finding_refs):
                row = self.evidence.metrics.get(ref)
                if ref not in session.refs or not row or row["value"] is None:
                    raise ValueError(f"The analyst metric {ref} is not an observed result from this session.")
                metrics.append(MetricUse(**{key: row[key] for key in MetricUse.model_fields if key in row}))
            charts = []
            for ref in dict.fromkeys(selection.chart_refs):
                if ref not in session.refs or ref not in self.evidence.charts:
                    raise ValueError(f"The analyst did not create chart {ref}.")
                chart = self.evidence.charts[ref]
                rows = self.evidence.chart_rows(chart["calculation_ref"], chart["metrics"], chart["countries"])
                charts.append(ChartUse(ref=ref, title=chart["title"], path=chart["path"],
                                       chart_type=chart["type"], description=chart_description(rows, self.query)))
            findings = [analyst_finding(self.evidence.metrics[ref], self.query)
                        for ref in dict.fromkeys(selection.finding_refs)]
            result = AnalystResult(**selection.model_dump(exclude={"metric_refs", "finding_refs", "chart_refs"}),
                                   metrics=metrics, findings=findings, charts=charts)
            self.analysis_results.append(result)
            return result
        selection = ResearchSelection.model_validate_json(payload)
        sources = {}
        findings = []
        unconfirmed = list(selection.unconfirmed)
        if session.last_error == "search_unavailable":
            unconfirmed.append("Search was unavailable. The remaining research questions could not be verified.")
        for finding in selection.findings:
            ref = finding.source_ref
            if ref not in session.refs or ref not in self.evidence.pages:
                unconfirmed.append("A proposed citation was unavailable in this research session.")
                self.evidence.log("source_reference_rejected", ref=ref, session_id=session.id)
                continue
            page = self.evidence.pages[ref]
            if ref in sources:
                continue
            sentences = passages(page["text"])
            if finding.passage > len(sentences):
                self.evidence.log("passage_rejected", ref=ref, passage=finding.passage, session_id=session.id)
                unconfirmed.append(f"No matching passage was found in {page['title']}.")
                continue
            findings.append(Finding(**finding.model_dump(), statement=sentences[finding.passage - 1]))
            sources[ref] = SourceUse(ref=ref, title=page["title"], url=page["url"], published_on=page["published_on"])
        result = ResearchResult(sources=list(sources.values()), findings=findings,
                                unconfirmed=list(dict.fromkeys(unconfirmed)))
        self.research_results.append(result)
        return result

    def run(self):
        register_harness_profile(f"openai:{self.model.model_name}", HarnessProfile(
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)
        ))
        agent = create_deep_agent(
            model=self.model, tools=[self.report_tool()], system_prompt=prompts.MAIN,
            middleware=self.middleware("main"),
            subagents=[
                {"name": "data_analyst", "description": "Analyze the assigned OWID CSV and render charts.",
                 "system_prompt": prompts.ANALYST, "tools": self.analyst_tools(),
                 "response_format": ToolStrategy(AnalystSelection), "middleware": self.middleware("data_analyst")},
                {"name": "web_researcher", "description": "Research evidence about a specific analytical finding.",
                 "system_prompt": prompts.RESEARCHER, "tools": self.researcher_tools(),
                 "response_format": ToolStrategy(ResearchSelection), "middleware": self.middleware("web_researcher")},
            ],
        )
        reason = "model_finished"
        final_text = ""
        try:
            with tracing_context(enabled=False):
                output = agent.invoke({"messages": [{"role": "user", "content": self.query}]})
            final_text = str(output["messages"][-1].content)
        except Exception as error:
            reason = str(error) if isinstance(error, BudgetExceeded) else type(error).__name__
            self.evidence.log("main_error", reason=reason, message=self.evidence.clean(str(error))[:350])
        if self.saved is None and (self.evidence.metrics or self.evidence.charts):
            observed = any(row["value"] is not None for row in self.evidence.metrics.values())
            content = ReportContent(
                title="Partial energy analysis", objective=self.query,
                summary="The run produced usable analytical evidence." if observed else "No requested values were available.",
                analysis="The calculated values and charts below summarize the available evidence.",
                discussion="The main agent did not complete its synthesis.",
                conclusions="The available analysis can be reviewed and the request can be repeated.",
                source_refs=list(dict.fromkeys(source.ref for result in self.research_results for source in result.sources)),
            )
            self.saved = self.save(content, extra_limits=[f"Main agent stopped before saving: {reason}."])
        session = self.active["main"]
        status = "complete" if self.saved and self.saved[1] else "partial" if self.saved else "no_report"
        self.evidence.log("run_finished", session_id=session.id, steps=session.steps, tools=session.tools,
                          child_calls=self.attempts, status=status, reason=reason, message=final_text)
        return self.saved, final_text, reason


def run_report(csv_path, query, settings, runs_path=Path("artifacts/runs"), search=search_pages,
               reader=extract_page, verification_label=None):
    path = Path(csv_path).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.casefold() != ".csv":
        raise ValueError("Provide a readable CSV file.")
    with path.open("rb") as file:
        file.read(1)
    if not query.strip():
        raise ValueError("Provide a nonblank report request.")
    if ROLE_REQUEST.search(query):
        raise ValueError("Describe the analytical goal without selecting a subagent or supplying a task payload.")
    evidence = Evidence(Path(runs_path), path, settings.itmo_llm_token.get_secret_value(), verification_label)
    provenance = evidence.provenance.model_dump(mode="json") if evidence.provenance else None
    evidence.log("run_started", request=query, csv=str(path), provenance=provenance,
                 model=settings.llm_model, timeout=settings.llm_timeout_seconds,
                 max_completion_tokens=settings.llm_max_tokens, step_limits=STEP_CAP, tool_limits=TOOL_CAP,
                 search_backend=SEARCH_BACKEND, search_stub=search is not search_pages,
                 verification_label=verification_label)
    with httpx.Client(trust_env=False, timeout=settings.llm_timeout_seconds) as client:
        run = ReportRun(evidence, query, settings.model(client), search, reader)
        return run.run()
