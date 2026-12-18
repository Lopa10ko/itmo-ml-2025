import base64
import re
from hashlib import sha256
from html import escape
from pathlib import Path
from string import Template

from .contracts import ReportContent
from .tables import LABELS
from .web import passages


TEMPLATE = Path(__file__).with_name("report.html")
REFERENCE = re.compile(r"\[\[(metric_\d+|source_\d+)\]\]")
NUMBER = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?")
QUANTITY = re.compile(
    r"\b(?:twice|doubled?|tripled?|halved?|zero|twofold|threefold|half|"
    r"вдвое|втрое|вчетверо|удвои\w*|утрои\w*|нол[ьяю]|нул[ьяю]|нулев\w*|"
    r"(?:в|на)\s+\w+\s+(?:раз[а]?|процент\w*)|половин\w*|дв[еа]\s+трети)\b", re.I
)


def unsupported_numbers(text):
    plain = REFERENCE.sub("", text)
    return QUANTITY.findall(plain) + [
        value for value in NUMBER.findall(plain)
        if not (value.isdigit() and len(value) == 4 and 1800 <= int(value) <= 2199)
    ]


def value_text(row):
    return "Unavailable" if row["value"] is None else f'{row["value"]:.6g} {row["unit"]}'


def comparison_text(row):
    if row.get("previous_value") is None or row.get("current_value") is None:
        return ""
    unit = "%" if row["unit"] == "percentage points" else row["unit"]
    return (f'{row["previous_value"]:.6g} {unit} ({row["previous_year"]}) → '
            f'{row["current_value"]:.6g} {unit} ({row["year"]})')


def report_fields(content, evidence, analysis_results, research_results, handoff, extra_limits=()):
    metric_refs = list(dict.fromkeys(content.metric_refs))
    chart_refs = list(dict.fromkeys(content.chart_refs))
    source_refs = list(dict.fromkeys(content.source_refs))
    allowed_sources = {source.ref for result in research_results for source in result.sources}
    cited = {finding.source_ref for result in research_results for finding in result.findings}
    for selected, available in (
        (metric_refs, evidence.metrics), (chart_refs, evidence.charts), (source_refs, allowed_sources & cited)
    ):
        for ref in selected:
            if ref not in available:
                raise ValueError(f"Unknown or unverified report reference: {ref}")
    unverified_numbers = []
    for field in ("title", "objective", "summary", "analysis", "discussion", "conclusions"):
        paragraph = getattr(content, field)
        if field == "objective" and (extra_limits or content.highlights):
            continue
        if field in {"title", "objective"} and REFERENCE.search(paragraph):
            raise ValueError(f"Use plain text in {field}.")
        for ref in REFERENCE.findall(paragraph):
            if ref not in metric_refs and ref not in source_refs:
                raise ValueError(f"Include the report reference {ref} in the appropriate list.")
        if "[[" in REFERENCE.sub("", paragraph):
            raise ValueError(f"Remove unknown placeholders in {field}.")
        bare_numbers = unsupported_numbers(paragraph)
        if bare_numbers:
            unverified_numbers.append(f"{field}: {', '.join(list(dict.fromkeys(bare_numbers))[:5])}")
    if unverified_numbers:
        raise ValueError(
            "Rewrite the listed fields as one short qualitative sentence each. Omit counts, fractions, "
            "multipliers, zero claims and all figures except calendar years. Keep measurements in metric_refs. "
            + " | ".join(unverified_numbers)
        )

    russian = bool(re.search("[а-яА-ЯёЁ]", content.objective))

    def render_prose(value):
        def replace(match):
            ref = match[1]
            if ref.startswith("metric_"):
                text = value_text(evidence.metrics[ref])
                if russian:
                    text = text.replace(".", ",").replace("percentage points", "п. п.").replace("TWh", "ТВт·ч")
                return escape(text)
            return f'<a href="#{ref}">[{source_refs.index(ref) + 1}]</a>'
        return REFERENCE.sub(replace, escape(value)).replace("\n", "<br>")

    limits = list(content.limitations)
    questions = [question for result in research_results for question in result.unconfirmed]
    if not source_refs:
        questions.extend(question for result in analysis_results for question in result.research_questions)
    limits.extend(q for q in questions if q.strip().endswith("?") and q not in content.future_work)
    if any("Search was unavailable." in question for question in questions):
        limits.append("Search was unavailable. Some questions could not be verified.")
    if not source_refs:
        limits.append("No external evidence was available to test possible explanations.")
    chart_types = {evidence.charts[ref]["type"] for ref in chart_refs}
    metric_rows = [evidence.metrics[ref] for ref in metric_refs]
    selected_refs = set(metric_refs)
    data_issues = []
    scope_rows = list(metric_rows)
    for calculation in evidence.calculations.values():
        if any(row["ref"] in selected_refs for row in calculation["rows"]):
            data_issues.extend(calculation["issues"])
    for ref in chart_refs:
        chart = evidence.charts[ref]
        if calc_ref := chart.get("calculation_ref"):
            scope_rows.extend(evidence.chart_rows(calc_ref, chart.get("metrics"), chart.get("countries")))
            data_issues.extend(evidence.calculations[calc_ref]["issues"])
    has_observations = any(row["value"] is not None for row in metric_rows)
    if not evidence.provenance:
        limits.append("Dataset source URL or download date is unavailable.")
    if not has_observations:
        limits.append("No verified numerical results are available.")
    if len(chart_types) < 2:
        limits.append("Fewer than two chart types could be included.")
    source_count = len({evidence.pages[ref]["url"] for ref in source_refs})
    if source_count < 3:
        limits.append("Fewer than three relevant external sources were verified.")
    if not handoff:
        limits.append("The planned research handoff could not be verified.")
    required = evidence.provenance and has_observations and len(chart_types) >= 2 and handoff
    full = bool(required and source_count >= 3 and not extra_limits)

    years = sorted({row[key] for row in scope_rows for key in ("year", "previous_year") if row.get(key) is not None})
    countries = sorted({row["country"] for row in scope_rows if row.get("country")})
    units = sorted({row["unit"] for row in scope_rows})
    scope = []
    if evidence.verification_label:
        scope.append(escape(evidence.verification_label))
    scope.append("Electricity generation and source shares, with one record per country and year.")
    provenance = evidence.provenance
    if provenance:
        url = escape(str(provenance.source_url), quote=True)
        scope.append(f'Dataset: <a href="{url}">{escape(evidence.csv_path.name)}</a>, downloaded {provenance.downloaded_on}.')
    else:
        scope.append(f"Dataset: {escape(evidence.csv_path.name)}. Provenance unavailable.")
    if years:
        period = ", ".join(map(str, years))
        if len(years) > 2 and years[-1] - years[0] == len(years) - 1:
            period = f"{years[0]}–{years[-1]}"
        scope.append(f"Analysis period: {period}.")
    elif periods := sorted({row["period"] for row in metric_rows if row.get("period")}):
        scope.append(f"Analysis period: {escape(', '.join(periods))}.")
    if countries:
        scope.append(f"Countries: {escape(', '.join(countries))}.")
    if units:
        scope.append(f"Units: {escape(', '.join(units))}.")

    show_generation = any(row.get("source_change_twh") is not None for row in metric_rows)
    rows = []
    for metric_ref in metric_refs:
        row = evidence.metrics[metric_ref]
        period = row.get("year", row.get("period", ""))
        label = LABELS[row["metric"]]
        if row.get("previous_year") is not None:
            period = f'{row["previous_year"]}–{period}'
            label = f"Change in {label.lower()}"
        if row.get("aggregate"):
            label = f'{row["aggregate"].title()} of {label.lower()}'
            label += f' ({row["observations"]} observed, {row["missing"]} missing)'
        qualifier = " (partial)" if row.get("partial") else ""
        cells = [label, row.get("country", "Selected group"), comparison_text(row) or str(period),
                 value_text(row) + qualifier]
        if show_generation:
            change = row.get("source_change_twh")
            cells.append(f"{change:+.6g}" if change is not None else "—")
        rows.append(f'<tr id="{metric_ref}">' + "".join(f"<td>{escape(str(value))}</td>" for value in cells) + "</tr>")
    headers = ["Measure", "Group", "Period or endpoints", "Value"]
    if show_generation:
        headers.append("Изменение выработки по источнику, ТВт·ч" if russian else "Change by source, TWh")
    table = ("<table><thead><tr>" + "".join(f"<th>{label}</th>" for label in headers) + "</tr></thead>"
             f"<tbody>{''.join(rows)}</tbody></table>") if rows else ""
    if show_generation:
        note = ("Выработка по источнику за год равна общей выработке, умноженной на долю источника в процентах "
                "и делённой на 100. В последнем столбце приведена разность между конечным и начальным годом "
                "без промежуточного округления." if russian else
                "Annual generation by source equals total generation times its percentage share divided by 100. "
                "The last column shows the final year minus the initial year, without intermediate rounding.")
        table += f"<p>{note}</p>"

    figures = []
    for ref in chart_refs:
        chart = evidence.charts[ref]
        png = base64.b64encode((evidence.directory / chart["path"]).read_bytes()).decode("ascii")
        description = next(
            (item.description for result in analysis_results for item in result.charts if item.ref == ref),
            chart["title"],
        )
        if unsupported_numbers(description) or "[[" in description or re.search(r"(?:metric|calc|chart)_\d+", description):
            description = chart["title"]
        figures.append(f'<figure id="{ref}"><img alt="{escape(description, quote=True)}" src="data:image/png;base64,{png}">'
                       f'<figcaption>{escape(description)}</figcaption></figure>')

    sources = []
    for ref in source_refs:
        page = evidence.pages[ref]
        date = f' ({escape(str(page["published_on"]))})' if page.get("published_on") else ""
        sources.append(f'<li id="{ref}"><a href="{escape(page["url"], quote=True)}">{escape(page["title"])}</a>{date}</li>')
    findings = {}
    for result in research_results:
        for finding in result.findings:
            ref = finding.source_ref
            if ref in source_refs and ref not in findings:
                sentences = passages(evidence.pages[ref]["text"])
                if finding.passage > len(sentences) or finding.statement != sentences[finding.passage - 1]:
                    raise ValueError(f"Unverified passage for {ref}.")
                number = source_refs.index(ref) + 1
                findings[ref] = (f'<li><q>{escape(finding.statement)}</q> '
                                 f'<a href="#{ref}">[{number}]</a></li>')

    def bullets(items, verified=()):
        notes = []
        for text in dict.fromkeys(items):
            if unsupported_numbers(text) or "[[" in text:
                continue
            notes.append(text)
        return "".join(f"<li>{escape(text)}</li>" for text in dict.fromkeys([*notes, *verified]))

    fields = {
        "title": escape(content.title), "status": "Complete" if full else "Partial",
        "objective": escape(content.objective), "scope": " ".join(scope),
        "summary": render_prose(content.summary), "analysis": render_prose(content.analysis),
        "discussion": ("<strong>Hypotheses.</strong> " + render_prose(content.discussion)) if source_refs else
        "External evidence was unavailable. The observed patterns remain descriptive.",
        "conclusions": render_prose(content.conclusions),
        "metrics": table, "figures": "".join(figures),
        "findings": "".join(findings[ref] for ref in source_refs) or "<li>No verified external findings were available.</li>",
        "limitations": bullets(limits, [*data_issues, *extra_limits])
                       or "<li>No additional limitations were identified in this run.</li>",
        "future_work": bullets(content.future_work) or "<li>Review new data and sources as they become available.</li>",
        "sources": "".join(sources) or "<li>No external source was cited.</li>",
    }
    return fields, full


def save_report(content: ReportContent, evidence, analysis_results, research_results, handoff, extra_limits=()):
    fields, full = report_fields(content, evidence, analysis_results, research_results, handoff, extra_limits)
    report = evidence.directory / "report.html"
    temp = report.with_suffix(".tmp")
    temp.write_text(Template(TEMPLATE.read_text(encoding="utf-8")).substitute(fields), encoding="utf-8")
    temp.replace(report)
    evidence.log("report_saved", status=fields["status"].lower(), path=report.name, content=content.model_dump(),
                 sha256=sha256(report.read_bytes()).hexdigest())
    return report, full
