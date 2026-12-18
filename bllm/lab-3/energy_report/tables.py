import math
import re

import pandas as pd
import plotly.graph_objects as go

from .contracts import AnalysisQuery


UNITS = {
    "electricity_generation": "TWh",
    "coal_share_elec": "%",
    "gas_share_elec": "%",
    "nuclear_share_elec": "%",
    "renewables_share_elec": "%",
}
LABELS = {
    "electricity_generation": "Electricity generation",
    "coal_share_elec": "Coal share",
    "gas_share_elec": "Gas share",
    "nuclear_share_elec": "Nuclear share",
    "renewables_share_elec": "Renewables share",
}
COLORS = {
    "electricity_generation": "#0072B2",
    "coal_share_elec": "#666666",
    "gas_share_elec": "#D55E00",
    "nuclear_share_elec": "#0072B2",
    "renewables_share_elec": "#009E73",
}
KEYS = ["iso_code", "year"]


def records(frame):
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


class EnergyTable:
    def __init__(self, path):
        raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        absent = set(["country", *KEYS]) - set(raw.columns)
        if absent:
            raise ValueError(f"CSV is missing key columns: {', '.join(sorted(absent))}")
        self.columns = list(raw.columns)
        self.row_count = len(raw)
        raw = raw.apply(lambda column: column.str.strip())
        self.missing = raw.eq("").sum().to_dict()
        years = pd.to_numeric(raw["year"], errors="coerce")
        valid = raw["country"].ne("") & raw["iso_code"].ne("") & years.between(1, 9999) & years.mod(1).eq(0)
        self.invalid_keys = int((~valid).sum())
        raw = raw.loc[valid].copy()
        raw["year"] = years.loc[valid].astype(int)
        raw["iso_code"] = raw["iso_code"].str.upper()
        duplicates = raw.duplicated(KEYS, keep=False)
        self.duplicate_keys = records(raw.loc[duplicates, KEYS].drop_duplicates())
        self.names = raw.drop_duplicates("iso_code").set_index("iso_code")["country"].to_dict()
        self.years = sorted(raw["year"].unique().tolist())
        self.metrics = [metric for metric in UNITS if metric in raw]
        self.invalid_numeric = {}
        for metric in self.metrics:
            values = pd.to_numeric(raw[metric], errors="coerce")
            values = values.where(values.map(math.isfinite))
            self.invalid_numeric[metric] = int((raw[metric].ne("") & values.isna()).sum())
            raw[metric] = values
        self.frame = raw.loc[~duplicates, [*KEYS, *self.metrics]].set_index(KEYS)

    def profile(self):
        return {
            "row_count": self.row_count,
            "columns": {
                col: "integer" if col == "year" else "number" if col in self.metrics else "text"
                for col in self.columns
            },
            "countries": self.names, "years": self.years, "missing_by_column": self.missing,
            "invalid_numeric_by_column": self.invalid_numeric, "invalid_key_rows": self.invalid_keys,
            "duplicate_country_year_keys": self.duplicate_keys,
        }

    def country_codes(self, countries):
        codes = []
        for country in countries:
            code = country.strip().upper()
            if code not in self.names:
                matches = [key for key, name in self.names.items() if name.upper() == code]
                if len(matches) > 1:
                    raise ValueError(f"Ambiguous country name {country}. Use an ISO code from inspect_csv.")
                if matches:
                    code = matches[0]
            codes.append(code)
        return list(dict.fromkeys(codes))

    def analyze(self, query: AnalysisQuery):
        absent = sorted(set(query.metrics) - set(self.metrics))
        metrics = list(dict.fromkeys(metric for metric in query.metrics if metric in self.metrics))
        country_codes = self.country_codes(query.countries) or sorted(self.names)
        issues = [f"Unavailable metric column: {name}" for name in absent]
        issues += [f"No data for requested country: {code}" for code in country_codes if code not in self.names]
        if query.year_range:
            lower, upper = query.year_range
            if lower < 1 or upper > 9999:
                raise ValueError("Use valid calendar years.")
            years = list(range(lower, upper + 1))
        else:
            years = sorted(set(query.years)) or self.years
        if not metrics or not country_codes or not years:
            return [], issues or ["No usable observations in this selection."]
        if query.operation == "summarize" and query.aggregate == "sum":
            rejected = [metric for metric in metrics if UNITS[metric] != "TWh"]
            issues += [f"Sum unavailable for non-additive percentage metric: {metric}" for metric in rejected]
            metrics = [metric for metric in metrics if metric not in rejected]
            if not metrics:
                return [], issues

        grid = pd.MultiIndex.from_product([country_codes, years], names=KEYS)
        selected = self.frame[metrics].reindex(grid).reset_index().melt(
            id_vars=KEYS, value_vars=metrics, var_name="metric", value_name="value"
        )
        selected["country"] = selected["iso_code"].map(self.names).fillna(selected["iso_code"])
        selected["unit"] = selected["metric"].map(UNITS)
        if self.invalid_keys:
            issues.append(f"{self.invalid_keys} CSV rows have unusable country or year keys.")
        if any(row["iso_code"] in country_codes and row["year"] in years for row in self.duplicate_keys):
            issues.append("Duplicate country-year keys in the selection were excluded.")
        for metric in metrics:
            if self.invalid_numeric[metric]:
                issues.append(f"{metric} has {self.invalid_numeric[metric]} invalid numeric values in the CSV.")
        if query.operation == "summarize":
            return records(self.summarize(selected, query)), issues
        if query.operation in {"compare", "rank_changes"}:
            return records(self.changes(selected, query.operation)), issues
        return records(selected[["country", "iso_code", "year", "metric", "value", "unit"]]), issues

    def summarize(self, selected, query):
        keys = ["metric", "unit", *dict.fromkeys(query.group_by)]
        if "country" in keys:
            keys.append("iso_code")
        groups = selected.groupby(keys, sort=True, observed=True)["value"]
        stats = groups.agg(observations="count", expected="size")
        aggregate = query.aggregate
        if aggregate == "sum":
            stats["value"] = groups.sum(min_count=1)
        elif aggregate == "mean":
            stats["value"] = groups.mean()
        else:
            stats["value"] = stats["observations"].where(stats["observations"].gt(0))
        stats = stats.reset_index()
        stats["missing"] = stats["expected"] - stats["observations"]
        stats["partial"] = stats["missing"].gt(0)
        stats["aggregate"] = aggregate
        if "country" not in stats:
            stats["country"] = ", ".join(selected["country"].unique()) if query.countries else "All countries"
        if "year" not in stats:
            years = sorted(selected["year"].unique())
            if len(years) > 1 and years[-1] - years[0] == len(years) - 1:
                stats["period"] = f"{years[0]}–{years[-1]}"
            else:
                stats["period"] = ", ".join(map(str, years))
        if aggregate == "count":
            stats["unit"] = "observations"
        return stats

    def changes(self, selected, operation):
        ordered = selected.sort_values(["iso_code", "metric", "year"])
        grouped = ordered.groupby(["iso_code", "metric"], sort=False)
        if "electricity_generation" in self.frame:
            totals = self.frame["electricity_generation"].reindex(pd.MultiIndex.from_frame(ordered[KEYS]))
            shares = ordered["value"].where(ordered["unit"].eq("%"))
            ordered["source_change_twh"] = shares * totals.to_numpy() / 100
            ordered["source_change_twh"] = grouped["source_change_twh"].diff()
        ordered["previous_value"] = grouped["value"].shift()
        ordered["previous_year"] = grouped["year"].shift().astype("Int64")
        ordered["current_value"] = ordered["value"]
        ordered["value"] = ordered["current_value"] - ordered["previous_value"]
        ordered["unit"] = ordered["unit"].replace("%", "percentage points")
        if operation == "compare":
            return ordered.loc[ordered["previous_year"].notna()]
        ordered = ordered.loc[ordered["year"].sub(ordered["previous_year"]).eq(1) & ordered["value"].notna()]
        return ordered.assign(magnitude=ordered["value"].abs()).sort_values(
            ["metric", "magnitude", "iso_code", "year"], ascending=[True, False, True, True]
        )


def chart_from_rows(rows, chart_type, title, y_label, discrete_years=False):
    if not title.strip() or not y_label.strip():
        raise ValueError("Supply both a chart title and an axis label.")
    frame = pd.DataFrame(rows)
    if frame.empty or not frame["value"].notna().any():
        raise ValueError("The calculation has no observed values to plot.")
    if frame["unit"].nunique() != 1:
        raise ValueError("Use a calculation with a single unit for a chart.")
    title_years = {int(year) for year in re.findall(r"(?<!\d)\d{4}(?!\d)", title)}
    if title_years and "year" in frame:
        years = set(frame["year"]) | set(frame.get("previous_year", []))
        if not {min(years), max(years)} <= title_years <= years:
            raise ValueError(f"Chart data cover {min(years)}–{max(years)}. Match the title to the selected years "
                             "or analyze only the years you want to plot.")
    unit = frame["unit"].iloc[0]
    if "country" not in frame:
        frame["country"] = "All selected countries"
    if chart_type == "bar" and "previous_year" in frame and frame["year"].nunique() == 1:
        # A single pair of endpoints leaves one change per country and measure.
        frame = frame.drop(columns="year")
    frame["series"] = frame["metric"].map(LABELS)
    if "year" in frame:
        frame["series"] = frame["country"] + " · " + frame["series"]
    if "aggregate" in frame:
        frame["series"] += " (" + frame["aggregate"] + ")"
    if chart_type == "line":
        if "year" not in frame or frame.dropna(subset=["value"]).groupby("series")["year"].nunique().max() < 2:
            raise ValueError("A line chart needs observations in two or more years from a select calculation.")
    figure = go.Figure()
    country_order = {country: index for index, country in enumerate(sorted(frame["country"].unique()))}
    dashes = ("solid", "dash", "dot", "dashdot", "longdash", "longdashdot")
    patterns = ("", "/", "x", "-", ".", "+", "|")
    for series, values in frame.groupby("series", sort=True):
        color = COLORS[values["metric"].iloc[0]]
        style = country_order[values["country"].iloc[0]] if "year" in frame else 0
        if "year" in values:
            values = values.sort_values("year")
            if chart_type == "line" and not discrete_years:
                values = values.set_index("year").reindex(
                    range(int(values["year"].min()), int(values["year"].max()) + 1)
                ).reset_index()
            x_values = values["year"].tolist()
        else:
            x_values = values["country"].tolist()
        y_values = values["value"].astype(object).where(values["value"].notna(), None).tolist()
        if chart_type == "line":
            figure.add_scatter(x=x_values, y=y_values, name=series, mode="lines+markers", connectgaps=False,
                               line={"color": color, "dash": dashes[style % len(dashes)]})
        else:
            figure.add_bar(x=x_values, y=y_values, name=series, marker_color=color,
                           marker_pattern_shape=patterns[style % len(patterns)])
    axis = "Year" if "year" in frame else "Country"
    if "previous_year" in frame and "year" in frame:
        axis = "End year of comparison"
    y_label = y_label.strip().removesuffix(f" ({unit})").removesuffix(unit).rstrip(" ,")
    figure.update_layout(
        template="plotly_white", title=title, xaxis_title=axis, yaxis_title=f"{y_label} ({unit})",
        barmode="group", width=1100, height=620, font_size=14, legend={"orientation": "h", "y": -0.24},
        margin={"l": 75, "r": 30, "t": 80, "b": 135},
    )
    if "year" in frame:
        if chart_type == "bar" or discrete_years:
            figure.update_xaxes(type="category", categoryorder="category ascending")
        else:
            span = int(frame["year"].max() - frame["year"].min())
            figure.update_xaxes(dtick=max(1, math.ceil(span / 13)), tickformat="d")
    return figure
