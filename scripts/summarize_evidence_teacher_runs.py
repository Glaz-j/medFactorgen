#!/usr/bin/env python
"""Summarize supervised evidence-teacher sequence-LLM runs.

This is intentionally lightweight: it reads run directories under results/,
optional matching logs under logs/, and prints a compact markdown table.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


DEFAULT_TABLE15_RUNS = {
    "logodds_prefix": "table15_readmission_sequence_llm_qwen3_1p7b_supervised_evidence_prefix_semantic64_4096_seqcls_1epoch_bs2acc4",
    "l1_logistic_prefix": "table15_readmission_sequence_llm_qwen3_1p7b_supervised_evidence_prefix_l1logistic_semantic64_4096_seqcls_1epoch_bs2acc4",
    "l2_logistic_prefix": "table15_readmission_sequence_llm_qwen3_1p7b_supervised_evidence_prefix_l2logistic_semantic64_4096_seqcls_1epoch_bs2acc4",
    "l1_fusion_w01": "table15_readmission_sequence_llm_qwen3_1p7b_supervised_evidence_prefix_l1logistic_fusionw01_all_semantic64_4096_seqcls_1epoch_bs2acc4",
    "l1_fusion_w02": "table15_readmission_sequence_llm_qwen3_1p7b_supervised_evidence_prefix_l1logistic_fusionw02_all_semantic64_4096_seqcls_1epoch_bs2acc4",
    "deepset_prefix": "table15_readmission_sequence_llm_qwen3_1p7b_supervised_evidence_prefix_deepsetmlp_semantic64_4096_seqcls_1epoch_bs2acc4",
}


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        value = json.load(f)
    return value if isinstance(value, dict) else {}


def as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fmt(value: Any, digits: int = 4) -> str:
    number = as_float(value)
    if number is None:
        return ""
    return f"{number:.{digits}f}"


def resolve_run(value: str) -> tuple[str, Path, Path]:
    if "=" in value:
        label, run_name = value.split("=", 1)
    else:
        run_name = value
        label = Path(value).name
    run_path = Path(run_name)
    if not run_path.is_absolute():
        if run_path.parts and run_path.parts[0] == "results":
            run_path = ROOT / run_path
        else:
            run_path = ROOT / "results" / run_path
    log_path = ROOT / "logs" / f"{run_path.name}.log"
    return label, run_path, log_path


def latest_progress(log_path: Path) -> str:
    if not log_path.exists():
        return ""
    text = log_path.read_text(errors="ignore")
    if "PYHEALTH_EICU_SEQUENCE_LLM_OK" in text:
        return "done"
    matches = re.findall(r"(\d+)%\|[^\n]*?(\d+)/(\d+) \[([^\]]+)\]", text)
    if not matches:
        return "running" if text else ""
    pct, step, total, detail = matches[-1]
    return f"{pct}% {step}/{total} [{detail}]"


def summarize_run(label: str, run_dir: Path, log_path: Path) -> dict[str, Any]:
    val = load_json(run_dir / "metrics_val.json")
    test = load_json(run_dir / "metrics_test.json")
    summary = load_json(run_dir / "supervised_evidence_summary.json")
    train_result = load_json(run_dir / "train_result.json")
    teacher_fit = summary.get("teacher_fit", {}) if isinstance(summary.get("teacher_fit"), dict) else {}
    test_split = summary.get("splits", {}).get("test", {}) if isinstance(summary.get("splits"), dict) else {}
    teacher_only = test_split.get("teacher_only_metrics", {}) if isinstance(test_split, dict) else {}
    metrics = train_result.get("metrics", {}) if isinstance(train_result.get("metrics"), dict) else {}
    return {
        "label": label,
        "run": run_dir.name,
        "exists": run_dir.exists(),
        "progress": latest_progress(log_path),
        "teacher": summary.get("teacher", ""),
        "fusion": summary.get("teacher_logit_fusion", ""),
        "scope": summary.get("teacher_logit_scope", ""),
        "nonzero": teacher_fit.get("nonzero_items", ""),
        "teacher_train_acc": teacher_fit.get("train_accuracy", ""),
        "teacher_test_auroc": teacher_only.get("auroc", ""),
        "teacher_test_prauc": teacher_only.get("prauc", ""),
        "val_loss": val.get("loss", ""),
        "val_auroc": val.get("auroc", val.get("roc_auc_macro_ovr", "")),
        "val_prauc": val.get("prauc", ""),
        "val_f1": val.get("f1", val.get("f1_macro", "")),
        "test_loss": test.get("loss", ""),
        "test_auroc": test.get("auroc", test.get("roc_auc_macro_ovr", "")),
        "test_prauc": test.get("prauc", ""),
        "test_f1": test.get("f1", test.get("f1_macro", "")),
        "train_runtime": metrics.get("train_runtime", ""),
    }


def markdown_table(rows: list[dict[str, Any]]) -> str:
    columns = [
        ("label", "run"),
        ("progress", "progress"),
        ("teacher", "teacher"),
        ("fusion", "fusion"),
        ("nonzero", "nz"),
        ("teacher_train_acc", "t_train_acc"),
        ("teacher_test_auroc", "t_test_auc"),
        ("val_loss", "val_loss"),
        ("val_auroc", "val_auc"),
        ("val_prauc", "val_pr"),
        ("val_f1", "val_f1"),
        ("test_loss", "test_loss"),
        ("test_auroc", "test_auc"),
        ("test_prauc", "test_pr"),
        ("test_f1", "test_f1"),
    ]
    lines = [
        "| " + " | ".join(title for _, title in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        cells: list[str] = []
        for key, _ in columns:
            value = row.get(key, "")
            if isinstance(value, float):
                value = fmt(value)
            cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_status_command(cmd: list[str]) -> str:
    try:
        result = subprocess.run(cmd, cwd=ROOT, check=False, capture_output=True, text=True)
    except OSError as exc:
        return f"{cmd[0]} unavailable: {exc}"
    output = (result.stdout or result.stderr).strip()
    return output


def runtime_status() -> str:
    tmux_output = run_status_command(["tmux", "ls"])
    tmux_lines = [
        line
        for line in tmux_output.splitlines()
        if re.search(r"table15_(l1logistic|l2logistic|l1fusion|deepset)", line)
    ]
    gpu_output = run_status_command(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    process_output = run_status_command(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    sections = [
        "## Runtime Status",
        "",
        "tmux:",
        "```",
        "\n".join(tmux_lines) if tmux_lines else "(no matching table15 evidence sessions)",
        "```",
        "",
        "gpu:",
        "```",
        gpu_output or "(no gpu status)",
        "```",
        "",
        "compute processes:",
        "```",
        process_output or "(no compute processes)",
        "```",
    ]
    return "\n".join(sections)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help="Run names or label=run_name. Defaults to table15 evidence runs.")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of markdown.")
    parser.add_argument("--status", action="store_true", help="Append tmux and GPU runtime status.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs = args.runs
    if not runs:
        runs = [f"{label}={run}" for label, run in DEFAULT_TABLE15_RUNS.items()]
    rows = [summarize_run(*resolve_run(run)) for run in runs]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        print(markdown_table(rows))
        if args.status:
            print()
            print(runtime_status())


if __name__ == "__main__":
    main()
