import re
from datetime import date
from typing import Annotated, Literal

from pydantic import (
    AfterValidator, AnyHttpUrl, BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints, model_validator,
)


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
MetricName = Annotated[
    Literal["electricity_generation", "coal_share_elec", "gas_share_elec", "nuclear_share_elec", "renewables_share_elec"],
    BeforeValidator(lambda name: name.strip().casefold().replace(".", "_") if isinstance(name, str) else name),
]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Assignment(Record):
    objective: Text
    expected_result: Text
    input_refs: list[Text] = Field(min_length=1)


class Provenance(Record):
    source_url: AnyHttpUrl
    downloaded_on: date


class AnalysisQuery(Record):
    operation: Literal["select", "summarize", "compare", "rank_changes"]
    metrics: list[MetricName] = Field(min_length=1)
    countries: list[Text] = Field(default_factory=list)
    years: list[int] = Field(default_factory=list)
    year_range: tuple[int, int] | None = None
    group_by: list[Literal["country", "year"]] = Field(default_factory=list)
    aggregate: Literal["count", "mean", "sum"] | None = None

    @model_validator(mode="after")
    def check_selection(self):
        if any(year < 1 or year > 9999 for year in self.years):
            raise ValueError("Use valid calendar years.")
        if self.years and self.year_range:
            raise ValueError("Provide either exact years or a year range.")
        if self.year_range and self.year_range[0] > self.year_range[1]:
            raise ValueError("The first year must precede the last year.")
        if self.operation == "compare" and len(set(self.years)) != 2:
            raise ValueError("Compare requires two distinct exact years.")
        if self.operation == "summarize" and self.aggregate is None:
            raise ValueError("Specify the aggregate for summarize.")
        return self


def qualitative(text):
    plain = re.sub(r"\b(?:18|19|20|21)\d{2}\b(?![.,]\d|\s*(?:%|TWh|ТВт|п\.\s*п\.))", "", text, flags=re.I)
    if re.search(r"\d", plain):
        raise ValueError("Use words and calendar years only. Select computed measurements in metric_refs.")
    return text


AnalystText = Annotated[Text, AfterValidator(qualitative)]


class MetricUse(Record):
    ref: Text
    value: float
    unit: Text
    country: str | None = None
    year: int | None = None
    metric: str | None = None
    previous_year: int | None = None
    previous_value: float | None = None
    current_value: float | None = None
    source_change_twh: float | None = None
    period: str | None = None
    aggregate: str | None = None


class ChartUse(Record):
    ref: Text
    path: Text
    title: AnalystText
    description: Text
    chart_type: Literal["line", "bar"] | None = None


class AnalysisNotes(Record):
    data_scope: AnalystText
    computations: AnalystText
    limitations: list[AnalystText]
    research_questions: list[AnalystText]


class AnalystSelection(AnalysisNotes):
    metric_refs: list[Text]
    finding_refs: list[Text] = Field(description="IDs of the most informative calculated rows, one per key finding.")
    chart_refs: list[Text]

    @model_validator(mode="after")
    def check_findings(self):
        if self.metric_refs and not self.finding_refs:
            raise ValueError("Select the metric references for your key findings.")
        return self


class AnalystResult(AnalysisNotes):
    metrics: list[MetricUse]
    findings: list[Text]
    charts: list[ChartUse]


class PassageChoice(Record):
    source_ref: Text
    passage: int = Field(ge=1)
    relevance: Text


class ResearchSelection(Record):
    findings: list[PassageChoice]
    unconfirmed: list[Text]


class Finding(PassageChoice):
    statement: Text


class SourceUse(Record):
    ref: Text
    url: AnyHttpUrl
    title: Text
    published_on: date | None = None


class ResearchResult(Record):
    findings: list[Finding]
    sources: list[SourceUse]
    unconfirmed: list[Text]


class Connection(Record):
    metric_ref: Text
    source_ref: Text
    hypothesis: Text = Field(description="One tentative explanation or a specific limit of this evidence.")


class ReportPlan(Record):
    title: Text
    highlights: list[Text] = Field(min_length=1, description="Analyst metric IDs selected for the summary.")
    metric_refs: list[Text] = Field(min_length=1)
    chart_refs: list[Text]
    discussion: list[Connection] = Field(description="Link each selected source to one observed metric.")
    future_work: list[Text] = Field(description="Open questions for further investigation.")


class ReportContent(Record):
    title: Text
    objective: Text
    summary: Text
    analysis: Text
    discussion: Text
    conclusions: Text
    limitations: list[Text] = Field(default_factory=list)
    future_work: list[Text] = Field(default_factory=list)
    metric_refs: list[Text] = Field(default_factory=list)
    chart_refs: list[Text] = Field(default_factory=list)
    source_refs: list[Text] = Field(default_factory=list)
    highlights: list[Text] = Field(default_factory=list)
