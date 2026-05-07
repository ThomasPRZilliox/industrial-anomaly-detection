"""
train.py — Train PatchCore on a MVTec category and log results to MLflow.

Usage:
    python src/train.py --category leather
    python src/train.py --category leather --backbone wide_resnet50_2 --coreset_ratio 0.1
    python src/train.py --category leather --category wood --category tile
"""

import argparse
from pathlib import Path

import mlflow
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.loggers import AnomalibMLFlowLogger
from anomalib.models import Patchcore


# ── Config ────────────────────────────────────────────────────────────────────

DATA_ROOT     = Path("data/mvtec")
RESULTS_ROOT  = Path("results")
MLFLOW_URI    = "mlruns"          # local; swap for a remote URI when on GCP
EXPERIMENT    = "patchcore-mvtec"

CATEGORIES = ["leather", "wood", "tile", "carpet", "grid", "metal_nut",
               "bottle", "cable", "capsule", "hazelnut", "pill",
               "screw", "toothbrush", "transistor", "zipper"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def build_datamodule(category: str) -> MVTecAD:
    return MVTecAD(
        root=str(DATA_ROOT),
        category=category,
        train_batch_size=32,
        eval_batch_size=32,
        num_workers=4,
    )


def build_model(backbone: str, coreset_ratio: float, num_neighbors: int) -> Patchcore:
    return Patchcore(
        backbone=backbone,
        layers=["layer2", "layer3"],
        pre_trained=True,
        coreset_sampling_ratio=coreset_ratio,
        num_neighbors=num_neighbors,
    )


def train_category(category: str, backbone: str, coreset_ratio: float,
                   num_neighbors: int) -> dict:
    """Train PatchCore on one MVTec category. Returns test metrics dict."""

    print(f"\n{'─'*60}")
    print(f"  Training on category: {category}")
    print(f"{'─'*60}")

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    logger = AnomalibMLFlowLogger(
        experiment_name=EXPERIMENT,
        run_name=f"{category}-{backbone}",
        tracking_uri=MLFLOW_URI,
    )

    datamodule = build_datamodule(category)
    model      = build_model(backbone, coreset_ratio, num_neighbors)

    engine = Engine(
        logger=logger,
        default_root_dir=str(RESULTS_ROOT / category),
    )

    # ── Train (builds the memory bank — no gradient updates) ──
    engine.fit(model=model, datamodule=datamodule)

    # ── Evaluate on the test set ──
    test_results = engine.test(model=model, datamodule=datamodule)
    metrics = test_results[0] if test_results else {}

    auroc = metrics.get("test_AUROC", metrics.get("image_AUROC", "n/a"))
    print(f"\n  ✓ {category} — AUROC: {auroc}")
    return metrics


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PatchCore on MVTec categories.")
    parser.add_argument(
        "--category", action="append", dest="categories", metavar="CATEGORY",
        help="MVTec category to train on. Repeat for multiple. Defaults to leather.",
    )
    parser.add_argument(
        "--backbone", default="wide_resnet50_2",
        choices=["resnet18", "resnet50", "wide_resnet50_2"],
        help="Feature extractor backbone (default: wide_resnet50_2).",
    )
    parser.add_argument(
        "--coreset_ratio", type=float, default=0.1,
        help="Fraction of patch features to keep in the memory bank (default: 0.1).",
    )
    parser.add_argument(
        "--num_neighbors", type=int, default=9,
        help="k-NN neighbors used at inference (default: 9).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    categories = args.categories or ["leather"]

    # Validate
    unknown = [c for c in categories if c not in CATEGORIES]
    if unknown:
        raise ValueError(f"Unknown categories: {unknown}. Valid: {CATEGORIES}")

    all_results = {}
    for category in categories:
        all_results[category] = train_category(
            category=category,
            backbone=args.backbone,
            coreset_ratio=args.coreset_ratio,
            num_neighbors=args.num_neighbors,
        )

    # ── Summary table ──
    print(f"\n{'─'*60}")
    print(f"  Summary")
    print(f"{'─'*60}")
    print(f"  {'Category':<16} {'AUROC':>8}")
    print(f"  {'─'*16} {'─'*8}")
    for cat, metrics in all_results.items():
        auroc = metrics.get("test_AUROC", metrics.get("image_AUROC", "n/a"))
        try:
            print(f"  {cat:<16} {float(auroc):>8.4f}")
        except (TypeError, ValueError):
            print(f"  {cat:<16} {'n/a':>8}")
    print()


if __name__ == "__main__":
    main()