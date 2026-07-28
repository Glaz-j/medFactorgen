#!/usr/bin/env python
"""Summarize sequence-LLM run logs and final metrics.

Usage:
  python scripts/summarize_sequence_llm_runs.py RUN_DIR_OR_LOG [...]
  python scripts/summarize_sequence_llm_runs.py --compact RUN_DIR_OR_LOG [...]
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"


LOG_RECORD_RE = re.compile(r"\{[^{}]*(?:'loss'|'eval_loss'|'train_loss')[^{}]*\}")

# Best observed RNN-series anchors in this workspace, from
# logs/table{13,14,15}_eicu_pyhealth_rnn_retain_seed7.log.
TASK_BASELINES = {
    "table13": {
        "name": "RETAIN",
        "loss": 0.2823283813501659,
        "primary_auc_key": "auroc",
        "primary_f1_key": "f1",
    },
    "mortality": {
        "name": "RETAIN",
        "loss": 0.2823283813501659,
        "primary_auc_key": "auroc",
        "primary_f1_key": "f1",
    },
    "table14": {
        "name": "RETAIN",
        "loss": 1.5348249543796886,
        "primary_auc_key": "roc_auc_macro_ovr",
        "primary_f1_key": "f1_macro",
    },
    "los": {
        "name": "RETAIN",
        "loss": 1.5348249543796886,
        "primary_auc_key": "roc_auc_macro_ovr",
        "primary_f1_key": "f1_macro",
    },
    "table15": {
        "name": "RETAIN",
        "loss": 0.5369398584288936,
        "primary_auc_key": "auroc",
        "primary_f1_key": "f1",
    },
    "readmission": {
        "name": "RETAIN",
        "loss": 0.5369398584288936,
        "primary_auc_key": "auroc",
        "primary_f1_key": "f1",
    },
}

# Strongest old sequence-LLM validation anchor from checkpoint2000 full evaluation.
# This is a validation-set reference used to judge in-training full-val evals.
OLD_SEQUENCE_CKPT2000_VAL_LOSS = 0.5543187296716685


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_run(arg: str) -> tuple[str, Path | None, Path | None]:
    path = Path(arg)
    if not path.is_absolute():
        path = ROOT / path
    if path.is_dir():
        name = path.name
        log_path = LOG_DIR / f"{name}.log"
        return name, path, log_path if log_path.exists() else None
    if path.is_file():
        name = path.stem
        result_dir = ROOT / "results" / name
        return name, result_dir if result_dir.exists() else None, path
    name = Path(arg).name
    result_dir = ROOT / "results" / name
    log_path = LOG_DIR / f"{name}.log"
    return name, result_dir if result_dir.exists() else None, log_path if log_path.exists() else None


def parse_log_records(log_path: Path | None) -> list[dict[str, Any]]:
    if log_path is None or not log_path.exists():
        return []
    text = log_path.read_text(errors="ignore")
    records: list[dict[str, Any]] = []
    for match in LOG_RECORD_RE.finditer(text):
        try:
            value = ast.literal_eval(match.group(0))
        except (SyntaxError, ValueError):
            continue
        if isinstance(value, dict):
            records.append(value)
    return records


def parse_checkpoint_records(result_dir: Path | None) -> list[dict[str, Any]]:
    if result_dir is None or not result_dir.exists():
        return []
    records: list[dict[str, Any]] = []
    for state_path in sorted(result_dir.glob("checkpoint-*/trainer_state.json")):
        state = load_json(state_path)
        history = state.get("log_history", [])
        if not isinstance(history, list):
            continue
        for record in history:
            if not isinstance(record, dict):
                continue
            if "loss" in record or "eval_loss" in record or "train_loss" in record:
                records.append(dict(record))
    return records


def eval_signature(record: dict[str, Any]) -> tuple[float | None, float | None]:
    loss = as_float(record.get("eval_loss"))
    rows = as_float(record.get("eval_rows"))
    return (round(loss, 8) if loss is not None else None, rows)


def is_duplicate_eval(record: dict[str, Any], reference: dict[str, Any]) -> bool:
    loss = as_float(record.get("eval_loss"))
    reference_loss = as_float(reference.get("eval_loss"))
    rows = as_float(record.get("eval_rows"))
    reference_rows = as_float(reference.get("eval_rows"))
    if loss is None or reference_loss is None:
        return False
    if rows is not None and reference_rows is not None and rows != reference_rows:
        return False
    return abs(loss - reference_loss) <= 5e-4


def merge_records(checkpoint_records: list[dict[str, Any]], log_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = list(checkpoint_records)
    checkpoint_eval_records = [record for record in checkpoint_records if "eval_loss" in record]
    for record in log_records:
        if "eval_loss" in record and any(
            is_duplicate_eval(record, checkpoint_record)
            for checkpoint_record in checkpoint_eval_records
        ):
            continue
        records.append(record)
    return records


def find_latest_progress_step(log_path: Path | None, target_steps: int | str) -> int | None:
    if log_path is None or not log_path.exists() or not isinstance(target_steps, int) or target_steps <= 0:
        return None
    text = log_path.read_text(errors="ignore")
    progress_re = re.compile(rf"\b(\d+)\s*/\s*{target_steps}\b")
    steps = []
    for match in progress_re.finditer(text):
        try:
            step = int(match.group(1))
        except ValueError:
            continue
        if 0 <= step <= target_steps:
            steps.append(step)
    return max(steps) if steps else None


def find_latest_eval_progress(log_path: Path | None) -> tuple[int, int] | None:
    if log_path is None or not log_path.exists():
        return None
    text = log_path.read_text(errors="ignore")
    progress_re = re.compile(r"eval:\s+.*?(\d+)\s*/\s*(\d+)")
    progress: list[tuple[int, int]] = []
    for match in progress_re.finditer(text):
        try:
            step = int(match.group(1))
            total = int(match.group(2))
        except ValueError:
            continue
        if total > 0 and 0 <= step <= total:
            progress.append((step, total))
    return progress[-1] if progress else None


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fmt(value: Any, digits: int = 4) -> str:
    number = as_float(value)
    if number is None:
        return ""
    return f"{number:.{digits}f}"


def fmt_signed(value: Any, digits: int = 4) -> str:
    number = as_float(value)
    if number is None:
        return ""
    return f"{number:+.{digits}f}"


def fmt_duration(seconds: int | float | None) -> str:
    if seconds is None:
        return ""
    seconds = int(max(0, seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def parse_tqdm_duration(text: str) -> int | None:
    parts = text.split(":")
    try:
        values = [int(part) for part in parts]
    except ValueError:
        return None
    if len(values) == 2:
        minutes, seconds = values
        return minutes * 60 + seconds
    if len(values) == 3:
        hours, minutes, seconds = values
        return hours * 3600 + minutes * 60 + seconds
    return None


def get_metric(metrics: dict[str, Any], key: str) -> Any:
    return metrics.get(key, "")


def estimate_seconds_per_step_from_progress(log_path: Path | None, target_steps: int | str) -> float | None:
    if log_path is None or not log_path.exists() or not isinstance(target_steps, int) or target_steps <= 0:
        return None
    text = log_path.read_text(errors="ignore")
    progress_re = re.compile(rf"\b(\d+)\s*/\s*{target_steps}\s*\[([0-9:]+)<")
    progress: list[tuple[int, int]] = []
    for match in progress_re.finditer(text):
        try:
            step = int(match.group(1))
        except ValueError:
            continue
        elapsed = parse_tqdm_duration(match.group(2))
        if elapsed is None or step <= 0 or step > target_steps:
            continue
        progress.append((step, elapsed))
    if not progress:
        return None

    # Keep only the current progress-bar segment. A resumed run can contain a first
    # visible step like 1001/6000 with elapsed 00:04, so dividing by global step
    # would make ETA wildly optimistic.
    segment: list[tuple[int, int]] = []
    previous_step: int | None = None
    previous_elapsed: int | None = None
    for step, elapsed in progress:
        if previous_step is None or previous_elapsed is None:
            segment = [(step, elapsed)]
        elif step < previous_step or elapsed < previous_elapsed:
            segment = [(step, elapsed)]
        else:
            segment.append((step, elapsed))
        previous_step = step
        previous_elapsed = elapsed
    if not segment:
        return None
    first_step, first_elapsed = segment[0]
    last_step, last_elapsed = segment[-1]
    step_delta = last_step - first_step
    elapsed_delta = last_elapsed - first_elapsed
    if step_delta > 0 and elapsed_delta > 0:
        return elapsed_delta / step_delta
    if last_step > 0 and last_elapsed > 0 and first_step <= 1:
        return last_elapsed / last_step
    return None


def find_process_elapsed_seconds(run_name: str) -> int | None:
    try:
        proc = subprocess.run(
            ["ps", "-eo", "etimes=,cmd="],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    exact_needles = [
        f"--output-dir results/{run_name}",
        f"--output-dir {ROOT / 'results' / run_name}",
    ]
    fallback_needles = [
        f"results/{run_name}",
        run_name,
    ]
    fallback_elapsed: int | None = None
    for line in proc.stdout.splitlines():
        if "run_pyhealth_eicu_sequence_llm.py" not in line:
            continue
        parts = line.strip().split(maxsplit=1)
        if not parts:
            continue
        try:
            elapsed = int(parts[0])
        except ValueError:
            continue
        if any(needle in line for needle in exact_needles):
            return elapsed
        if fallback_elapsed is None and any(needle in line for needle in fallback_needles):
            fallback_elapsed = elapsed
    return fallback_elapsed


def summarize_one(arg: str) -> dict[str, Any]:
    name, result_dir, log_path = resolve_run(arg)
    records = merge_records(parse_checkpoint_records(result_dir), parse_log_records(log_path))
    train_records = [record for record in records if "loss" in record and "eval_loss" not in record]
    eval_records = [record for record in records if "eval_loss" in record]
    last_train = train_records[-1] if train_records else {}
    last_eval = eval_records[-1] if eval_records else {}

    run_config = load_json(result_dir / "run_config.json") if result_dir else {}
    args = run_config.get("args", {}) if isinstance(run_config, dict) else {}
    task = str(args.get("task") or "")
    if not task:
        if "table13" in name or "mortality" in name:
            task = "table13"
        elif "table14" in name or "_los_" in name:
            task = "table14"
        elif "table15" in name or "readmission" in name:
            task = "table15"
    baseline = TASK_BASELINES.get(task, TASK_BASELINES["table15"])
    baseline_loss = as_float(baseline.get("loss"))
    primary_auc_key = str(baseline.get("primary_auc_key") or "auroc")
    primary_f1_key = str(baseline.get("primary_f1_key") or "f1")
    best_eval: dict[str, Any] = {}
    best_eval_step: int | str = ""
    if eval_records:
        eval_losses = [(idx, as_float(record.get("eval_loss"))) for idx, record in enumerate(eval_records)]
        eval_losses = [(idx, loss) for idx, loss in eval_losses if loss is not None]
        if eval_losses:
            best_eval_idx, _ = min(eval_losses, key=lambda item: item[1])
            best_eval = eval_records[best_eval_idx]
            if "step" in best_eval:
                try:
                    best_eval_step = int(best_eval["step"])
                except (TypeError, ValueError):
                    best_eval_step = ""
            train_eval_steps = int(args.get("train_eval_steps") or args.get("eval_steps") or 0)
            if best_eval_step == "" and train_eval_steps > 0:
                best_eval_step = (best_eval_idx + 1) * train_eval_steps
    logging_steps = int(args.get("logging_steps") or 0)
    approx_step = len(train_records) * logging_steps if logging_steps else ""
    target_steps: int | str = ""
    max_steps = int(args.get("max_steps") or 0) if args.get("max_steps") not in {"", None} else 0
    if max_steps > 0:
        target_steps = max_steps
    else:
        split = run_config.get("split", {}) if isinstance(run_config, dict) else {}
        train_rows = int(split.get("train_rows") or 0)
        batch_size = int(args.get("per_device_train_batch_size") or 1)
        grad_accum = int(args.get("gradient_accumulation_steps") or 1)
        epochs = float(args.get("num_train_epochs") or 1.0)
        if train_rows > 0:
            target_steps = int((train_rows + batch_size * grad_accum - 1) // (batch_size * grad_accum) * epochs)
    if isinstance(best_eval_step, int) and isinstance(target_steps, int) and target_steps > 0:
        best_eval_step = min(best_eval_step, target_steps)
    progress_step = find_latest_progress_step(log_path, target_steps)
    if progress_step is not None:
        approx_step = progress_step
    pct = ""
    pct_float: float | None = None
    if isinstance(target_steps, int) and target_steps > 0 and isinstance(approx_step, int):
        pct_float = approx_step / target_steps
        pct = f"{pct_float * 100:.1f}%"
    elapsed_seconds = find_process_elapsed_seconds(name)
    seconds_per_step = estimate_seconds_per_step_from_progress(log_path, target_steps)
    eta_seconds = None
    if seconds_per_step is not None and isinstance(target_steps, int) and isinstance(approx_step, int):
        eta_seconds = seconds_per_step * max(0, target_steps - approx_step)
    elif elapsed_seconds is not None and pct_float is not None and pct_float > 0:
        eta_seconds = elapsed_seconds * (1.0 / pct_float - 1.0)
    next_eval_step: int | str = ""
    steps_to_eval: int | str = ""
    eta_to_eval_seconds = None
    eval_interval = int(args.get("train_eval_steps") or args.get("eval_steps") or 0)
    if eval_interval > 0 and isinstance(approx_step, int):
        next_eval_candidate = (approx_step // eval_interval + 1) * eval_interval
        if not isinstance(target_steps, int) or target_steps <= 0 or next_eval_candidate <= target_steps:
            next_eval_step = next_eval_candidate
            steps_to_eval = max(0, next_eval_candidate - approx_step)
            if seconds_per_step is not None:
                eta_to_eval_seconds = seconds_per_step * steps_to_eval
            elif elapsed_seconds is not None and approx_step > 0:
                eta_to_eval_seconds = elapsed_seconds / approx_step * steps_to_eval
    eval_progress = find_latest_eval_progress(log_path)
    eval_progress_text = ""
    if eval_progress is not None:
        eval_progress_text = f"{eval_progress[0]}/{eval_progress[1]}"

    val_metrics = load_json(result_dir / "metrics_val.json") if result_dir else {}
    test_metrics = load_json(result_dir / "metrics_test.json") if result_dir else {}

    calibrated_test = test_metrics.get("val_logit_bias_calibrated", {})
    calibrated_val = val_metrics.get("val_logit_bias_calibrated", {})
    affine_test = test_metrics.get("val_logit_affine_calibrated", {})
    affine_val = val_metrics.get("val_logit_affine_calibrated", {})
    temperature_test = test_metrics.get("val_temperature_calibrated", {})
    temperature_val = val_metrics.get("val_temperature_calibrated", {})
    accum = args.get("gradient_accumulation_steps", "")
    accum_float = as_float(accum) or 1.0
    last_loss = as_float(last_train.get("loss"))
    train_losses = [as_float(record.get("loss")) for record in train_records]
    train_losses = [loss for loss in train_losses if loss is not None]
    recent_loss5 = sum(train_losses[-5:]) / min(5, len(train_losses)) if train_losses else None
    previous_loss5 = (
        sum(train_losses[-10:-5]) / min(5, len(train_losses[-10:-5]))
        if len(train_losses[-10:-5]) > 0
        else None
    )
    recent_loss5_delta = (
        recent_loss5 - previous_loss5
        if recent_loss5 is not None and previous_loss5 is not None
        else None
    )
    best_eval_loss = as_float(best_eval.get("eval_loss"))
    best_eval_pos_true = as_float(best_eval.get("eval_positive_rate_true"))
    best_eval_pos_pred = as_float(best_eval.get("eval_positive_rate_pred"))
    test_loss = as_float(get_metric(test_metrics, "loss"))
    test_cal_loss = as_float(get_metric(calibrated_test, "loss"))
    test_affine_loss = as_float(get_metric(affine_test, "loss"))
    test_temperature_loss = as_float(get_metric(temperature_test, "loss"))
    candidate_test_losses = [
        value
        for value in (test_affine_loss, test_cal_loss, test_temperature_loss, test_loss)
        if value is not None
    ]
    val_best_loss = min(candidate_test_losses) if candidate_test_losses else None

    return {
        "run": name,
        "task": task,
        "baseline": baseline.get("name", ""),
        "baseline_loss": fmt(baseline_loss, 4),
        "max_seq": args.get("max_seq_length", ""),
        "trunc": args.get("truncation_strategy", "head"),
        "bs": args.get("per_device_train_batch_size", ""),
        "accum": accum,
        "approx_step": approx_step,
        "target_step": target_steps,
        "pct": pct,
        "elapsed": fmt_duration(elapsed_seconds),
        "eta": fmt_duration(eta_seconds),
        "next_eval_step": next_eval_step,
        "steps_to_eval": steps_to_eval,
        "eta_to_eval": fmt_duration(eta_to_eval_seconds),
        "eval_progress": eval_progress_text,
        "epoch": fmt(last_train.get("epoch"), 4),
        "last_loss": fmt(last_train.get("loss"), 4),
        "recent_loss5": fmt(recent_loss5, 4),
        "recent_loss5_delta": fmt_signed(recent_loss5_delta, 4),
        "last_loss/accum": fmt(last_loss / accum_float if last_loss is not None else None, 4),
        "last_eval_loss": fmt(last_eval.get("eval_loss"), 4),
        "best_eval_loss": fmt(best_eval.get("eval_loss"), 4),
        "best_eval_vs_old2000_val": fmt_signed(
            best_eval_loss - OLD_SEQUENCE_CKPT2000_VAL_LOSS if best_eval_loss is not None else None,
            4,
        ),
        "best_eval_step": best_eval_step,
        "best_eval_auc": fmt(best_eval.get("eval_auroc"), 4),
        "best_eval_prauc": fmt(best_eval.get("eval_prauc"), 4),
        "best_eval_f1_macro": fmt(best_eval.get("eval_f1_macro"), 4),
        "best_eval_roc_auc_macro": fmt(best_eval.get("eval_roc_auc_macro_ovr"), 4),
        "best_eval_precision": fmt(best_eval.get("eval_precision"), 4),
        "best_eval_recall": fmt(best_eval.get("eval_recall"), 4),
        "best_eval_pos_true": fmt(best_eval.get("eval_positive_rate_true"), 4),
        "best_eval_pos_pred": fmt(best_eval.get("eval_positive_rate_pred"), 4),
        "best_eval_pos_gap": fmt_signed(
            best_eval_pos_pred - best_eval_pos_true
            if best_eval_pos_pred is not None and best_eval_pos_true is not None
            else None,
            4,
        ),
        "val_loss": fmt(get_metric(val_metrics, "loss"), 4),
        "val_auc": fmt(get_metric(val_metrics, "auroc"), 4),
        "val_roc_auc_macro": fmt(get_metric(val_metrics, "roc_auc_macro_ovr"), 4),
        "val_prauc": fmt(get_metric(val_metrics, "prauc"), 4),
        "val_f1": fmt(get_metric(val_metrics, "f1"), 4),
        "val_f1_macro": fmt(get_metric(val_metrics, "f1_macro"), 4),
        "val_cal_loss": fmt(get_metric(calibrated_val, "loss"), 4),
        "val_affine_loss": fmt(get_metric(affine_val, "loss"), 4),
        "val_temp_loss": fmt(get_metric(temperature_val, "loss"), 4),
        "test_loss": fmt(test_loss, 4),
        "test_vs_baseline": fmt_signed(
            test_loss - baseline_loss if test_loss is not None and baseline_loss is not None else None,
            4,
        ),
        "test_cal_vs_baseline": fmt_signed(
            test_cal_loss - baseline_loss if test_cal_loss is not None and baseline_loss is not None else None,
            4,
        ),
        "test_affine_vs_baseline": fmt_signed(
            test_affine_loss - baseline_loss
            if test_affine_loss is not None and baseline_loss is not None
            else None,
            4,
        ),
        "test_temp_vs_baseline": fmt_signed(
            test_temperature_loss - baseline_loss
            if test_temperature_loss is not None and baseline_loss is not None
            else None,
            4,
        ),
        "best_test_vs_baseline": fmt_signed(
            val_best_loss - baseline_loss if val_best_loss is not None and baseline_loss is not None else None,
            4,
        ),
        "meets_baseline_loss": "yes"
        if val_best_loss is not None and baseline_loss is not None and val_best_loss <= baseline_loss
        else ("no" if val_best_loss is not None else ""),
        "test_auc": fmt(get_metric(test_metrics, "auroc"), 4),
        "test_roc_auc_macro": fmt(get_metric(test_metrics, "roc_auc_macro_ovr"), 4),
        "test_prauc": fmt(get_metric(test_metrics, "prauc"), 4),
        "test_f1": fmt(get_metric(test_metrics, "f1"), 4),
        "test_f1_macro": fmt(get_metric(test_metrics, "f1_macro"), 4),
        "test_primary_auc": fmt(get_metric(test_metrics, primary_auc_key), 4),
        "test_primary_f1": fmt(get_metric(test_metrics, primary_f1_key), 4),
        "test_cal_loss": fmt(test_cal_loss, 4),
        "test_affine_loss": fmt(test_affine_loss, 4),
        "test_temp_loss": fmt(test_temperature_loss, 4),
    }


def print_markdown(rows: list[dict[str, Any]], *, compact: bool = False) -> None:
    compact_columns = [
        "run",
        "task",
        "baseline_loss",
        "approx_step",
        "target_step",
        "pct",
        "next_eval_step",
        "steps_to_eval",
        "eta_to_eval",
        "last_loss",
        "recent_loss5",
        "last_eval_loss",
        "best_eval_loss",
        "best_eval_step",
        "best_eval_auc",
        "best_eval_roc_auc_macro",
        "best_eval_prauc",
        "best_eval_f1_macro",
        "test_loss",
        "test_affine_loss",
        "test_temp_loss",
        "best_test_vs_baseline",
        "meets_baseline_loss",
    ]
    full_columns = [
        "run",
        "task",
        "baseline",
        "baseline_loss",
        "max_seq",
        "trunc",
        "bs",
        "accum",
        "approx_step",
        "target_step",
        "pct",
        "elapsed",
        "eta",
        "next_eval_step",
        "steps_to_eval",
        "eta_to_eval",
        "eval_progress",
        "epoch",
        "last_loss",
        "recent_loss5",
        "recent_loss5_delta",
        "last_loss/accum",
        "last_eval_loss",
        "best_eval_loss",
        "best_eval_vs_old2000_val",
        "best_eval_step",
        "best_eval_auc",
        "best_eval_prauc",
        "best_eval_f1_macro",
        "best_eval_roc_auc_macro",
        "best_eval_precision",
        "best_eval_recall",
        "best_eval_pos_true",
        "best_eval_pos_pred",
        "best_eval_pos_gap",
        "val_loss",
        "val_auc",
        "val_roc_auc_macro",
        "val_prauc",
        "val_f1",
        "val_f1_macro",
        "val_cal_loss",
        "val_affine_loss",
        "val_temp_loss",
        "test_loss",
        "test_vs_baseline",
        "test_cal_vs_baseline",
        "test_affine_vs_baseline",
        "test_temp_vs_baseline",
        "best_test_vs_baseline",
        "meets_baseline_loss",
        "test_auc",
        "test_roc_auc_macro",
        "test_prauc",
        "test_f1",
        "test_f1_macro",
        "test_primary_auc",
        "test_primary_f1",
        "test_cal_loss",
        "test_affine_loss",
        "test_temp_loss",
    ]
    columns = compact_columns if compact else full_columns
    print("| " + " | ".join(columns) + " |")
    print("| " + " | ".join(["---"] * len(columns)) + " |")
    for row in rows:
        print("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Print only the core progress, eval, and baseline-comparison columns.",
    )
    parser.add_argument("runs", nargs="+", help="Result directory, log path, or result basename.")
    args = parser.parse_args()
    rows = [summarize_one(run) for run in args.runs]
    print_markdown(rows, compact=args.compact)


if __name__ == "__main__":
    main()
