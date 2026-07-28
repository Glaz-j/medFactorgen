#!/usr/bin/env python3
"""Run PyHealth LengthOfStayPredictioneICU with RNN and/or AlphaGen."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "alphagen"))

from pyhealth.datasets import eICUDataset, get_dataloader, split_by_patient  # noqa: E402
from pyhealth.models import RNN  # noqa: E402
from pyhealth.tasks import LengthOfStayPredictioneICU  # noqa: E402
from pyhealth.trainer import Trainer  # noqa: E402

from medfactorgen.pyhealth_bridge import AlphaGenSymbolicModel, AlphaGenTrainer  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT.parent / "eicu" / "EICU 2.0"))
    parser.add_argument("--cache-dir", default=str(ROOT / "datasets" / "cache" / "pyhealth_eicu_los"))
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "pyhealth_eicu_los"))
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--model", choices=["alphagen", "rnn", "both"], default="alphagen")
    parser.add_argument("--dev", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dataset-workers", type=int, default=2)
    parser.add_argument("--task-workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--alphagen-steps", type=int, default=4096)
    parser.add_argument("--pool-capacity", type=int, default=10)
    parser.add_argument("--max-entities", type=int, default=None)
    parser.add_argument("--max-tokens-per-field", type=int, default=None)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--ppo-batch-size", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--lstm-layers", type=int, default=1)
    parser.add_argument("--print-every-rollouts", type=int, default=1)
    return parser.parse_args()


def build_dataloaders(args: argparse.Namespace):
    base_dataset = eICUDataset(
        root=args.root,
        tables=["diagnosis", "medication", "physicalexam"],
        num_workers=args.dataset_workers,
        cache_dir=args.cache_dir,
        dev=args.dev,
    )
    base_dataset.stats()
    sample_dataset = base_dataset.set_task(
        LengthOfStayPredictioneICU(),
        num_workers=args.task_workers,
    )
    train_dataset, val_dataset, test_dataset = split_by_patient(
        sample_dataset,
        [0.8, 0.1, 0.1],
        seed=args.seed,
    )
    train_loader = get_dataloader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = get_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = get_dataloader(test_dataset, batch_size=args.batch_size, shuffle=False)
    return sample_dataset, train_loader, val_loader, test_loader


def save_metrics(path: Path, scores: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {key: float(value) for key, value in scores.items()}
    path.write_text(json.dumps(serializable, indent=2) + "\n")


def run_rnn(args, sample_dataset, train_loader, val_loader, test_loader):
    model = RNN(dataset=sample_dataset, rnn_type="LSTM")
    trainer = Trainer(
        model=model,
        device=args.device,
        metrics=["accuracy", "f1_macro"],
        output_path=args.output_dir,
        exp_name=f"rnn_lstm_eicu_los_seed{args.seed}",
    )
    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        epochs=args.epochs,
        monitor="accuracy",
        load_best_model_at_last=True,
    )
    scores = trainer.evaluate(test_loader)
    save_metrics(Path(args.output_dir) / f"rnn_lstm_eicu_los_seed{args.seed}" / "test_metrics.json", scores)
    print("[rnn] test", json.dumps(scores, indent=2), flush=True)
    return scores


def run_alphagen(args, sample_dataset, train_loader, val_loader, test_loader):
    model = AlphaGenSymbolicModel(
        dataset=sample_dataset,
        steps=args.alphagen_steps,
        seed=args.seed,
        pool_capacity=args.pool_capacity,
        max_entities=args.max_entities,
        max_tokens_per_field=args.max_tokens_per_field,
        device=args.device,
        output_dir=Path(args.output_dir) / "alphagen",
        n_steps=args.n_steps,
        batch_size=args.ppo_batch_size,
        d_model=args.d_model,
        lstm_layers=args.lstm_layers,
        print_every_rollouts=args.print_every_rollouts,
    )
    trainer = AlphaGenTrainer(
        model=model,
        device=args.device,
        metrics=["accuracy", "f1_macro"],
    )
    trainer.train(train_loader, val_loader)
    scores = trainer.evaluate(test_loader)
    save_metrics(model.run_dir / "test_metrics.json", scores)
    print("[alphagen] test", json.dumps(scores, indent=2), flush=True)
    return scores


def main() -> None:
    args = parse_args()
    sample_dataset, train_loader, val_loader, test_loader = build_dataloaders(args)
    if args.model in {"rnn", "both"}:
        run_rnn(args, sample_dataset, train_loader, val_loader, test_loader)
    if args.model in {"alphagen", "both"}:
        run_alphagen(args, sample_dataset, train_loader, val_loader, test_loader)


if __name__ == "__main__":
    main()
