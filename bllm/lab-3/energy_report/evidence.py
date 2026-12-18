import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from .contracts import Provenance


class Evidence:
    def __init__(self, base: Path, csv_path: Path, secret: str, verification_label=None):
        self.run_id = uuid4().hex[:12]
        self.directory = base / self.run_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.csv_path = csv_path
        self.secret = secret
        self.verification_label = verification_label
        self.calculations = {}
        self.metrics = {}
        self.metric_refs = {}
        self.charts = {}
        self.pages = {}
        self.provenance = None
        try:
            sidecar = csv_path.with_suffix(".provenance.json")
            self.provenance = Provenance.model_validate_json(sidecar.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValidationError):
            pass

    def clean(self, value):
        if isinstance(value, str):
            return value.replace(self.secret, "[redacted]") if self.secret else value
        if isinstance(value, dict):
            return {key: self.clean(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [self.clean(item) for item in value]
        return value

    def log(self, event, **payload):
        row = {"at": datetime.now(UTC).isoformat(), "run_id": self.run_id, "event": event, **payload}
        with (self.directory / "journal.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(self.clean(row), ensure_ascii=False, default=str, allow_nan=False) + "\n")

    def calculation(self, query, rows, issues):
        ref = f"calc_{len(self.calculations) + 1}"
        for row in rows:
            key = (row["metric"], row.get("iso_code") or row["country"], row.get("year"),
                   row.get("period"), row.get("previous_year"), row.get("aggregate"))
            row["ref"] = self.metric_refs.setdefault(key, f"metric_{len(self.metrics) + 1}")
            self.metrics.setdefault(row["ref"], row)
        self.calculations[ref] = {"query": query, "rows": rows, "issues": issues}
        self.log("calculation", ref=ref, query=query.model_dump(), rows=rows, issues=issues)
        return ref

    def chart_rows(self, calculation_ref, metrics=None, countries=None):
        codes = {code.upper() for code in countries or []}
        return [
            row for row in self.calculations[calculation_ref]["rows"]
            if (not metrics or row["metric"] in metrics)
            and (not codes or row.get("iso_code") in codes)
        ]
