#!/usr/bin/env python3
"""Run AlphaGen on first-24h continuous eICU LOS features."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "alphagen"))

from pyhealth.datasets import create_sample_dataset, get_dataloader, split_by_patient  # noqa: E402

from medfactorgen.pyhealth_bridge import AlphaGenSymbolicModel, AlphaGenTrainer  # noqa: E402
from medfactorgen.pyhealth_bridge.eicu_continuous_los import build_continuous_los_samples  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT.parent / "eicu" / "EICU 2.0"))
    parser.add_argument("--cache-dir", default=str(ROOT / "datasets" / "cache" / "pyhealth_eicu_los"))
    parser.add_argument(
        "--feature-cache",
        default=str(ROOT / "datasets" / "cache" / "pyhealth_eicu_los_continuous24" / "features_dev.parquet"),
    )
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "pyhealth_eicu_los_continuous24"))
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--dev", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dataset-workers", type=int, default=2)
    parser.add_argument("--task-workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--alphagen-steps", type=int, default=200000)
    parser.add_argument("--pool-capacity", type=int, default=10)
    parser.add_argument("--max-entities", type=int, default=None)
    parser.add_argument(
        "--feature-profile",
        choices=["all", "physiology"],
        default="all",
        help="all keeps missingness/count features; physiology removes missing_* and *_count shortcuts.",
    )
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--ppo-batch-size", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--lstm-layers", type=int, default=1)
    parser.add_argument("--print-every-rollouts", type=int, default=50)
    parser.add_argument("--exp-name", default=None)
    parser.add_argument("--no-feature-cache", action="store_true")
    return parser.parse_args()


def save_metrics(path: Path, scores: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {key: float(value) for key, value in scores.items()}
    path.write_text(json.dumps(serializable, indent=2) + "\n")


def build_dataset(args: argparse.Namespace):
    samples, feature_names = build_continuous_los_samples(
        root=Path(args.root),
        cache_dir=Path(args.cache_dir),
        feature_cache_path=Path(args.feature_cache),
        dev=args.dev,
        dataset_workers=args.dataset_workers,
        task_workers=args.task_workers,
        use_cache=not args.no_feature_cache,
    )
    if args.feature_profile == "physiology":
        feature_names = [
            name
            for name in feature_names
            if not name.startswith("missing_") and not name.endswith("_count")
        ]
        keep_keys = {"patient_id", "visit_id", "record_id", "los", *feature_names}
        samples = [{key: value for key, value in sample.items() if key in keep_keys} for sample in samples]
    input_schema = {feature_name: "tensor" for feature_name in feature_names}
    output_schema = {"los": "multiclass"}
    sample_dataset = create_sample_dataset(
        samples=samples,
        input_schema=input_schema,
        output_schema=output_schema,
        dataset_name="eicu",
        task_name="LengthOfStayPredictioneICUContinuous24h",
        in_memory=True,
    )
    return sample_dataset, feature_names


def main() -> None:
    args = parse_args()
    sample_dataset, feature_names = build_dataset(args)
    train_dataset, val_dataset, test_dataset = split_by_patient(
        sample_dataset,
        [0.8, 0.1, 0.1],
        seed=args.seed,
    )
    train_loader = get_dataloader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = get_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = get_dataloader(test_dataset, batch_size=args.batch_size, shuffle=False)

    print(
        f"[continuous24] samples={len(sample_dataset)} features={len(feature_names)} "
        f"profile={args.feature_profile} "
        f"train={len(train_dataset)} val={len(val_dataset)} test={len(test_dataset)}",
        flush=True,
    )

    model = AlphaGenSymbolicModel(
        dataset=sample_dataset,
        steps=args.alphagen_steps,
        seed=args.seed,
        pool_capacity=args.pool_capacity,
        max_entities=args.max_entities,
        device=args.device,
        output_dir=Path(args.output_dir) / "alphagen",
        exp_name=args.exp_name,
        n_steps=args.n_steps,
        batch_size=args.ppo_batch_size,
        d_model=args.d_model,
        lstm_layers=args.lstm_layers,
        normalize_input_features=True,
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
    print("[continuous24][alphagen] test", json.dumps(scores, indent=2), flush=True)


if __name__ == "__main__":
    main()
