#!/usr/bin/env python3
"""Explain generated formula zoo variables using exported PyHealth feature maps."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formula-zoo", required=True)
    parser.add_argument("--feature-map", default=None)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-md", default=None)
    return parser.parse_args()


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def default_feature_map_path(formula_zoo: Path) -> Path | None:
    candidates = [
        formula_zoo.with_name("feature_map.json"),
        formula_zoo.parent.with_suffix(".feature_map.json"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def feature_label(variable: str, feature_map: dict[str, Any]) -> dict[str, Any]:
    features = feature_map.get("features", {})
    if variable in features:
        item = dict(features[variable])
        item["known"] = True
        return item
    return {"column": variable, "known": False, "modality": None, "encoded_id": None, "token": None}


def summarize_formula(item: dict[str, Any], feature_map: dict[str, Any]) -> dict[str, Any]:
    variables = [str(value) for value in item.get("variables", [])]
    decoded = [feature_label(variable, feature_map) for variable in variables]
    return {
        "name": item.get("name"),
        "formula": item.get("formula"),
        "complexity": item.get("complexity"),
        "improvement_at_add": item.get("improvement_at_add"),
        "family_hash": item.get("family_hash"),
        "max_mutual_correlation_at_add": item.get("max_mutual_correlation_at_add"),
        "variables": decoded,
    }


def build_summary(formula_zoo: Path, feature_map_path: Path | None, top_n: int) -> dict[str, Any]:
    zoo = load_json(formula_zoo)
    feature_map = load_json(feature_map_path) if feature_map_path else {"features": {}}
    formulas = zoo.get("formulas", [])
    explained = [summarize_formula(item, feature_map) for item in formulas]
    sorted_by_improvement = sorted(
        explained,
        key=lambda item: float(item.get("improvement_at_add") or 0.0),
        reverse=True,
    )

    variable_counts = Counter()
    modality_counts = Counter()
    family_counts = Counter()
    unknown_variables = set()
    for formula in explained:
        if formula.get("family_hash"):
            family_counts[str(formula["family_hash"])] += 1
        for variable in formula["variables"]:
            column = str(variable["column"])
            variable_counts[column] += 1
            modality = variable.get("modality")
            if modality:
                modality_counts[str(modality)] += 1
            if not variable.get("known"):
                unknown_variables.add(column)

    return {
        "formula_zoo": str(formula_zoo),
        "feature_map": None if feature_map_path is None else str(feature_map_path),
        "zoo_size": len(explained),
        "known_variable_count": sum(1 for formula in explained for variable in formula["variables"] if variable["known"]),
        "unknown_variables": sorted(unknown_variables),
        "top_formulas": sorted_by_improvement[:top_n],
        "variable_counts": variable_counts.most_common(top_n),
        "modality_counts": modality_counts.most_common(),
        "family_counts": family_counts.most_common(top_n),
    }


def variable_text(variable: dict[str, Any]) -> str:
    column = str(variable["column"])
    token = variable.get("token")
    if token:
        return f"`{column}` = {token}"
    return f"`{column}`"


def summary_to_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Formula Zoo Explanation",
        "",
        f"- formula_zoo: `{summary['formula_zoo']}`",
        f"- feature_map: `{summary['feature_map']}`",
        f"- zoo_size: {summary['zoo_size']}",
        f"- known_variable_count: {summary['known_variable_count']}",
        "",
        "## Modality Counts",
        "",
    ]
    for modality, count in summary["modality_counts"]:
        lines.append(f"- {modality}: {count}")
    lines.extend(["", "## Top Variables", ""])
    for column, count in summary["variable_counts"]:
        lines.append(f"- `{column}`: {count}")
    lines.extend(["", "## Top Formulas", ""])
    for idx, formula in enumerate(summary["top_formulas"], start=1):
        improvement = formula.get("improvement_at_add")
        improvement_text = "NA" if improvement is None else f"{float(improvement):.6g}"
        lines.append(f"### {idx}. {formula.get('name')} imp={improvement_text}")
        lines.append("")
        lines.append(f"`{formula.get('formula')}`")
        lines.append("")
        for variable in formula["variables"]:
            lines.append(f"- {variable_text(variable)}")
        lines.append("")
    if summary["unknown_variables"]:
        lines.extend(["## Unknown Variables", ""])
        for variable in summary["unknown_variables"]:
            lines.append(f"- `{variable}`")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    args = parse_args()
    formula_zoo = Path(args.formula_zoo)
    feature_map_path = Path(args.feature_map) if args.feature_map else default_feature_map_path(formula_zoo)
    summary = build_summary(formula_zoo, feature_map_path, args.top_n)

    json_text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    print(json_text, end="")
    if args.output_json:
        output_json = Path(args.output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json_text)
    if args.output_md:
        output_md = Path(args.output_md)
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(summary_to_markdown(summary))


if __name__ == "__main__":
    main()
