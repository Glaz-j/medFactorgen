#!/usr/bin/env python3
"""Analyze structural family collapse in formula_zoo.json files."""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


FUNCTION_ALIASES = {
    "ifelse": "where",
    "ratio": "div",
    "sum2": "add",
    "prod2": "mul",
}

BINOP_NAMES = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.BitAnd: "and",
    ast.BitOr: "or",
}

COMPARE_NAMES = {
    ast.Gt: "gt",
    ast.GtE: "ge",
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Eq: "eq",
    ast.NotEq: "ne",
}

MODALITY_PREFIXES = {
    "conditions_": "COND",
    "drugs_": "DRUG",
    "procedures_": "PROC",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formula_zoo", nargs="+", help="One or more formula_zoo.json files.")
    parser.add_argument("--top-n", type=int, default=8)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-md", default=None)
    return parser.parse_args()


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def get_formulas(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        formulas = payload.get("formulas", [])
    elif isinstance(payload, list):
        formulas = payload
    else:
        formulas = []
    return [item for item in formulas if isinstance(item, dict)]


def modality_for_variable(name: str) -> str:
    for prefix, modality in MODALITY_PREFIXES.items():
        if name.startswith(prefix):
            return modality
    if name.endswith("_count"):
        return "COUNT"
    return "VAR"


def canonical_name(name: str, typed: bool) -> str:
    if name in FUNCTION_ALIASES:
        return FUNCTION_ALIASES[name]
    if re.match(r"^(conditions|drugs|procedures)_code_\d+_count$", name):
        return modality_for_variable(name) if typed else "VAR"
    if name.endswith("_count") or name not in FUNCTION_ALIASES:
        return modality_for_variable(name) if typed else "VAR"
    return name


def canonical_expr(node: ast.AST, typed: bool = False) -> str:
    if isinstance(node, ast.Expression):
        return canonical_expr(node.body, typed=typed)
    if isinstance(node, ast.Call):
        func = node.func.id if isinstance(node.func, ast.Name) else "call"
        func = FUNCTION_ALIASES.get(func, func)
        args = ",".join(canonical_expr(arg, typed=typed) for arg in node.args)
        return f"{func}({args})"
    if isinstance(node, ast.Name):
        return canonical_name(node.id, typed=typed)
    if isinstance(node, ast.Constant):
        return "NUM" if isinstance(node.value, (int, float)) else "CONST"
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            return "neg(NUM)" if isinstance(node.operand, ast.Constant) else f"neg({canonical_expr(node.operand, typed=typed)})"
        if isinstance(node.op, ast.UAdd):
            return canonical_expr(node.operand, typed=typed)
        if isinstance(node.op, ast.Invert):
            return f"not({canonical_expr(node.operand, typed=typed)})"
    if isinstance(node, ast.BinOp):
        op = BINOP_NAMES.get(type(node.op), type(node.op).__name__.lower())
        return f"{op}({canonical_expr(node.left, typed=typed)},{canonical_expr(node.right, typed=typed)})"
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        op = COMPARE_NAMES.get(type(node.ops[0]), type(node.ops[0]).__name__.lower())
        return f"{op}({canonical_expr(node.left, typed=typed)},{canonical_expr(node.comparators[0], typed=typed)})"
    return type(node).__name__


def op_signature(node: ast.AST) -> str:
    ops: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
            ops.append(FUNCTION_ALIASES.get(child.func.id, child.func.id))
        elif isinstance(child, ast.BinOp):
            ops.append(BINOP_NAMES.get(type(child.op), type(child.op).__name__.lower()))
        elif isinstance(child, ast.Compare) and child.ops:
            ops.append(COMPARE_NAMES.get(type(child.ops[0]), type(child.ops[0]).__name__.lower()))
        elif isinstance(child, ast.UnaryOp):
            ops.append(type(child.op).__name__.lower())
    return "+".join(sorted(Counter(ops).elements()))


def ast_depth(node: ast.AST) -> int:
    children = list(ast.iter_child_nodes(node))
    if not children:
        return 1
    return 1 + max(ast_depth(child) for child in children)


def shannon_entropy(counter: Counter[str]) -> float:
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counter.values():
        p = count / total
        entropy -= p * math.log(p, 2)
    return entropy


def top_family_rows(
    formulas: list[dict[str, Any]],
    key: str,
    top_n: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in formulas:
        grouped[str(item[key])].append(item)
    rows = []
    for family, items in sorted(grouped.items(), key=lambda pair: len(pair[1]), reverse=True)[:top_n]:
        improvements = [float(item.get("improvement_at_add") or 0.0) for item in items]
        rows.append(
            {
                "family": family,
                "count": len(items),
                "share": len(items) / max(1, len(formulas)),
                "mean_improvement_at_add": sum(improvements) / len(improvements) if improvements else 0.0,
                "max_improvement_at_add": max(improvements) if improvements else 0.0,
                "examples": [
                    {
                        "name": item.get("name"),
                        "formula": item.get("formula"),
                        "improvement_at_add": item.get("improvement_at_add"),
                    }
                    for item in sorted(items, key=lambda x: float(x.get("improvement_at_add") or 0.0), reverse=True)[:3]
                ],
            }
        )
    return rows


def summarize_zoo(path: str | Path, top_n: int) -> dict[str, Any]:
    path = Path(path)
    payload = load_json(path)
    formulas = get_formulas(payload)

    enriched: list[dict[str, Any]] = []
    parse_errors = []
    modality_counts: Counter[str] = Counter()
    variable_counts: Counter[str] = Counter()
    op_counts: Counter[str] = Counter()

    for index, item in enumerate(formulas):
        formula = str(item.get("formula") or "")
        variables = [str(value) for value in item.get("variables", [])]
        try:
            node = ast.parse(formula.strip(), mode="eval")
            family_struct = canonical_expr(node, typed=False)
            family_typed = canonical_expr(node, typed=True)
            signature = op_signature(node)
            depth = ast_depth(node)
        except SyntaxError as exc:
            family_struct = "invalid"
            family_typed = "invalid"
            signature = "invalid"
            depth = 0
            parse_errors.append({"index": index, "formula": formula, "error": exc.msg})

        for variable in variables:
            modality_counts[modality_for_variable(variable)] += 1
            variable_counts[variable] += 1
        for op in signature.split("+"):
            if op:
                op_counts[op] += 1

        enriched_item = dict(item)
        enriched_item.update(
            {
                "family_struct": family_struct,
                "family_typed": family_typed,
                "op_signature": signature,
                "ast_depth": depth,
                "num_variables": len(variables),
            }
        )
        enriched.append(enriched_item)

    struct_counts = Counter(str(item["family_struct"]) for item in enriched)
    typed_counts = Counter(str(item["family_typed"]) for item in enriched)
    op_sig_counts = Counter(str(item["op_signature"]) for item in enriched)
    size = len(enriched)
    struct_entropy = shannon_entropy(struct_counts)
    typed_entropy = shannon_entropy(typed_counts)
    max_struct_count = max(struct_counts.values(), default=0)
    max_typed_count = max(typed_counts.values(), default=0)

    return {
        "formula_zoo": str(path),
        "zoo_size": size,
        "zoo_loss": payload.get("loss") if isinstance(payload, dict) else None,
        "parse_error_count": len(parse_errors),
        "parse_errors": parse_errors[:top_n],
        "family_struct": {
            "unique": len(struct_counts),
            "entropy": struct_entropy,
            "normalized_entropy": struct_entropy / math.log(max(2, len(struct_counts)), 2) if struct_counts else 0.0,
            "max_family_count": max_struct_count,
            "max_family_share": max_struct_count / size if size else 0.0,
            "top": top_family_rows(enriched, "family_struct", top_n),
        },
        "family_typed": {
            "unique": len(typed_counts),
            "entropy": typed_entropy,
            "normalized_entropy": typed_entropy / math.log(max(2, len(typed_counts)), 2) if typed_counts else 0.0,
            "max_family_count": max_typed_count,
            "max_family_share": max_typed_count / size if size else 0.0,
            "top": top_family_rows(enriched, "family_typed", top_n),
        },
        "op_signature_counts": op_sig_counts.most_common(top_n),
        "modality_counts": modality_counts.most_common(),
        "variable_counts": variable_counts.most_common(top_n),
        "op_counts": op_counts.most_common(),
        "avg_num_variables": sum(int(item["num_variables"]) for item in enriched) / size if size else 0.0,
        "avg_ast_depth": sum(int(item["ast_depth"]) for item in enriched) / size if size else 0.0,
    }


def brief_label(path: str) -> str:
    parent = Path(path).parent.name
    return parent or Path(path).name


def summary_to_markdown(summaries: list[dict[str, Any]], top_n: int) -> str:
    lines = ["# Formula Zoo Family Analysis", ""]
    lines.extend(
        [
            "| experiment | zoo | loss | struct unique | struct max share | struct entropy | typed unique | typed max share | modalities |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for summary in summaries:
        modalities = ", ".join(f"{name}:{count}" for name, count in summary["modality_counts"])
        lines.append(
            "| "
            + " | ".join(
                [
                    brief_label(summary["formula_zoo"]),
                    str(summary["zoo_size"]),
                    "NA" if summary["zoo_loss"] is None else f"{float(summary['zoo_loss']):.6g}",
                    str(summary["family_struct"]["unique"]),
                    f"{summary['family_struct']['max_family_share']:.3f}",
                    f"{summary['family_struct']['entropy']:.3f}",
                    str(summary["family_typed"]["unique"]),
                    f"{summary['family_typed']['max_family_share']:.3f}",
                    modalities,
                ]
            )
            + " |"
        )
    lines.append("")

    for summary in summaries:
        lines.append(f"## {brief_label(summary['formula_zoo'])}")
        lines.append("")
        lines.append(f"- formula_zoo: `{summary['formula_zoo']}`")
        lines.append(f"- zoo_size: {summary['zoo_size']}")
        lines.append(f"- zoo_loss: {summary['zoo_loss']}")
        lines.append(f"- avg_num_variables: {summary['avg_num_variables']:.2f}")
        lines.append(f"- avg_ast_depth: {summary['avg_ast_depth']:.2f}")
        lines.append("")
        lines.append("### Top Structural Families")
        lines.append("")
        for row in summary["family_struct"]["top"][:top_n]:
            lines.append(
                f"- count={row['count']} share={row['share']:.3f} "
                f"mean_imp={row['mean_improvement_at_add']:.6g}: `{row['family']}`"
            )
            for example in row["examples"][:1]:
                lines.append(f"  example: `{example['formula']}`")
        lines.append("")
        lines.append("### Top Typed Families")
        lines.append("")
        for row in summary["family_typed"]["top"][:top_n]:
            lines.append(
                f"- count={row['count']} share={row['share']:.3f} "
                f"mean_imp={row['mean_improvement_at_add']:.6g}: `{row['family']}`"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    args = parse_args()
    summaries = [summarize_zoo(path, top_n=args.top_n) for path in args.formula_zoo]
    json_text = json.dumps(summaries, indent=2, ensure_ascii=False) + "\n"
    print(json_text, end="")

    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json_text)
    if args.output_md:
        output = Path(args.output_md)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(summary_to_markdown(summaries, top_n=args.top_n))


if __name__ == "__main__":
    main()
