import re
from collections import defaultdict

from .contracts import ReportContent
from .tables import LABELS


RU_LABELS = {
    "coal_share_elec": "доля угля",
    "gas_share_elec": "доля газа",
    "nuclear_share_elec": "доля атомной генерации",
    "renewables_share_elec": "доля ВИЭ",
    "electricity_generation": "выработка электроэнергии",
}
SOURCE_ABSENCE = re.compile(
    r"\b(?:источник\w*|стать\w+|публикаци\w+|отч[её]т\w*)\b[^.!?]{0,40}\b(?:не|нет|отсутств\w*)\b"
    r"|\b(?:не|нет)\b[^.!?]{0,35}\b(?:источник\w*|статье|публикации|отч[её]те)\b"
    r"|\b(?:source|article|publication|report)\b[^.!?]{0,40}\b(?:not|no|doesn't|lacks?|omits?)\b", re.I
)


RU_UNITS = {"percentage points": "п. п.", "TWh": "ТВт·ч", "observations": "набл."}


def chart_description(rows, request):
    russian = bool(re.search("[а-яА-ЯёЁ]", request))
    labels = RU_LABELS if russian else LABELS
    series = ", ".join(dict.fromkeys(labels[row["metric"]] for row in rows))
    first = rows[0]
    unit = RU_UNITS.get(first["unit"], first["unit"]) if russian else first["unit"]
    if first.get("previous_year") is not None:
        series = ("Изменение показателей" if russian else "Changes") + " · " + series
    if first.get("aggregate"):
        series = first["aggregate"] + " · " + series
    years = sorted({row[key] for row in rows for key in ("previous_year", "year") if row.get(key) is not None})
    period = first.get("period", "")
    if years:
        period = (f"{years[0]}–{years[-1]}" if len(years) > 2 and years[-1] - years[0] == len(years) - 1
                  else ", ".join(map(str, years)))
    countries = ", ".join(dict.fromkeys(row["country"] for row in rows))
    return " · ".join(filter(None, [series, unit, period, countries]))


def analyst_finding(row, request):
    russian = bool(re.search("[а-яА-ЯёЁ]", request))
    label = (RU_LABELS if russian else LABELS)[row["metric"]]
    if row.get("aggregate"):
        label = f'{row["aggregate"]} · {label}'
    period = row.get("year", row.get("period", ""))
    units = RU_UNITS if russian else {}
    unit = units.get(row["unit"], row["unit"])
    text = f'{row["value"]:.6g} {unit}'
    if row.get("previous_year") is not None:
        period = f'{row["previous_year"]}–{period}'
        label = ("изменение · " if russian else "change · ") + label
        text = f'{row["value"]:+.6g} {unit}'
        if row.get("source_change_twh") is not None:
            name = "изменение выработки" if russian else "generation change"
            text += f' · {name} {row["source_change_twh"]:+.6g} {units.get("TWh", "TWh")}'
    if russian:
        text = re.sub(r"(?<=\d)\.(?=\d)", ",", text)
    return f'{row["country"]} · {period} · {label} · {text} ({row["ref"]})'


def synthesize(plan, metrics, request):
    russian = bool(re.search("[а-яА-ЯёЁ]", request))
    labels = RU_LABELS if russian else LABELS
    refs = list(dict.fromkeys([*plan.metric_refs, *plan.highlights, *(c.metric_ref for c in plan.discussion)]))
    unknown = [ref for ref in refs if ref not in metrics]
    if unknown:
        raise ValueError(f"Unknown metric references: {unknown}. Use only returned analyst references.")

    def describe(ref):
        row = metrics[ref]
        period = row.get("year", row.get("period", ""))
        name = labels[row["metric"]]
        if row.get("previous_year") is not None:
            period = f'{row["previous_year"]}–{period}'
            name = ("изменение · " if russian else "change · ") + name
        if row.get("aggregate"):
            name = f'{row["aggregate"]} · {name}'
        return " · ".join(filter(None, [row.get("country"), name, str(period), f"[[{ref}]]"]))

    changes = defaultdict(list)
    leaders = defaultdict(dict)
    for ref in refs:
        row = metrics[ref]
        if row.get("previous_year") is None or row.get("current_value") is None or row["value"] is None:
            continue
        period = (row["previous_year"], row["year"])
        if row["unit"] == "percentage points":
            changes[period, row["country"]].append(ref)
            leaders[row["country"], row["year"]][row["metric"]] = row["current_value"]

    analysis = []
    for (period, country), group in changes.items():
        if len({metrics[ref]["metric"] for ref in group}) < 2:
            continue
        largest = max(group, key=lambda ref: abs(metrics[ref]["value"]))
        row = metrics[largest]
        if not row["value"]:
            continue
        if russian:
            direction = "выросла" if row["value"] > 0 else "снизилась"
            sentence = f'Среди сравниваемых долей сильнее всего {direction} {labels[row["metric"]]}'
        else:
            direction = "an increase" if row["value"] > 0 else "a decrease"
            sentence = f'{labels[row["metric"]]} had the largest absolute shift, {direction}'
        analysis.append(f"{country} ({period[0]}–{period[1]}). {sentence} ([[{largest}]]).")

    conclusions = []
    for (country, year), shares in leaders.items():
        if len(shares) < 2:
            continue
        names = ", ".join(labels[key] for key, value in shares.items() if value == max(shares.values()))
        label = "На первом месте среди представленных долей" if russian else "Largest of the reported shares"
        conclusions.append(f"{country} ({year}). {label} — {names}.")

    discussion = []
    for link in plan.discussion:
        if re.search(r"(?:metric|source|chart)_\d+|\[\[", link.hypothesis):
            raise ValueError("Put IDs only in metric_ref and source_ref. Remove all references from hypothesis.")
        if SOURCE_ABSENCE.search(link.hypothesis):
            raise ValueError("You saw an excerpt. Remove claims about what the whole article omits. "
                             "Discuss only a possible link or a limitation of the excerpt.")
        discussion.append(f"{describe(link.metric_ref)}\n{link.hypothesis} [[{link.source_ref}]]")
    highlights = list(dict.fromkeys(plan.highlights))
    summary = "\n".join(describe(ref) for ref in highlights)
    if not analysis:
        analysis = [describe(ref) for ref in refs if ref not in highlights][:6]
    limits = ["Сравнение показателей само по себе не устанавливает причины изменений." if russian else
              "The observed differences alone cannot establish causation."]
    if discussion:
        limits.append("Таблица рассчитана по OWID. В цитатах могут отличаться периоды и методы расчёта показателей."
                      if russian else "The table uses OWID data. Source quotations can use different periods or definitions.")
    return ReportContent(
        title=plan.title, objective=request, summary=summary, analysis="\n".join(analysis) or summary,
        discussion="\n\n".join(discussion) or "No external evidence.", conclusions="\n".join(conclusions) or summary,
        limitations=limits, future_work=plan.future_work, metric_refs=refs, highlights=highlights,
        chart_refs=plan.chart_refs, source_refs=list(dict.fromkeys(c.source_ref for c in plan.discussion)),
    )
