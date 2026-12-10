"""Day 4: flexible feature mapping and validation for uploaded traffic data."""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEMA = ROOT / "configs" / "feature_schema.json"


def _norm(name: str) -> str:
    """' Source IP', 'source_ip', 'SourceIP' all become 'sourceip'."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


@dataclass
class ValidationReport:
    mapped: dict = field(default_factory=dict)             # original column -> standard name
    missing_required: list = field(default_factory=list)
    missing_optional: list = field(default_factory=list)
    unmapped_columns: list = field(default_factory=list)
    duplicate_targets: dict = field(default_factory=dict)  # standard name -> conflicting columns

    @property
    def ok(self) -> bool:
        return not self.missing_required and not self.duplicate_targets

    def summary(self) -> str:
        lines = [f"Mapped columns ({len(self.mapped)}):"]
        lines += [f"  {str(src):12s} -> {std}" for src, std in self.mapped.items()]
        lines.append(f"Missing required: {self.missing_required or 'none'}")
        lines.append(f"Missing optional: {self.missing_optional or 'none'}")
        lines.append(f"Unmapped columns ({len(self.unmapped_columns)}): {self.unmapped_columns}")
        if self.duplicate_targets:
            lines.append(f"Conflicts: {self.duplicate_targets}")
        lines.append(f"VALID: {self.ok}")
        return "\n".join(lines)


class FeatureMapper:
    def __init__(self, schema_path: Path = DEFAULT_SCHEMA):
        schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
        self.fields = schema["fields"]
        self._lookup: dict[str, str] = {}
        for std, spec in self.fields.items():
            for alias in [std, *spec.get("aliases", [])]:
                key = _norm(alias)
                if self._lookup.get(key, std) != std:
                    raise ValueError(
                        f"Alias '{alias}' maps to both '{self._lookup[key]}' and '{std}'"
                    )
                self._lookup[key] = std

    def validate(self, df: pd.DataFrame) -> ValidationReport:
        report = ValidationReport()
        by_std: dict[str, list] = {}
        for col in df.columns:
            std = self._lookup.get(_norm(col))
            if std is None:
                report.unmapped_columns.append(col)
            else:
                by_std.setdefault(std, []).append(col)

        for std, cols in by_std.items():
            if len(cols) > 1:
                report.duplicate_targets[std] = cols
            report.mapped[cols[0]] = std

        for std, spec in self.fields.items():
            if std not in by_std:
                target = report.missing_required if spec.get("required") else report.missing_optional
                target.append(std)
        return report

    def standard_view(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a NEW dataframe with only the recognised columns, renamed to
        standard names. The original dataframe is not changed."""
        report = self.validate(df)
        if report.duplicate_targets:
            raise ValueError(f"Conflicting columns: {report.duplicate_targets}")
        return df[list(report.mapped)].rename(columns=report.mapped)


def missing_model_columns(df: pd.DataFrame, model_columns: Iterable[str]) -> list:
    """Columns the trained model needs that the uploaded data does not have."""
    return [c for c in model_columns if c not in df.columns]


if __name__ == "__main__":
    import joblib

    csv_path = ROOT / "data" / "raw" / "unsw_nb15" / "UNSW_NB15_training-set.csv"
    data = pd.read_csv(csv_path, nrows=1000)

    print(FeatureMapper().validate(data).summary())

    pre = joblib.load(ROOT / "models" / "preprocessor.joblib")
    features_only = data.drop(columns=["id", "attack_cat", "label"])
    missing = missing_model_columns(features_only, pre.feature_names_in_)
    print("\nColumns the saved model needs but this file lacks:", missing or "none")