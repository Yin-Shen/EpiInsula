#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def metric_row(metrics: dict, split: str) -> dict:
    row = metrics[split]["overall"]
    return {
        "pearson": row["pearson"],
        "spearman": row["spearman"],
        "mse": row["mse"],
        "mae": row["mae"],
        "n": row["n"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(ROOT / "configs" / "strict_loco" / "manifest.json"))
    parser.add_argument("--out", default=str(ROOT / "results" / "phase1_strict_loco_seqrc_summary.json"))
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    folds = []
    for fold in manifest["folds"]:
        exp_id = Path(fold["phase_config"]).stem
        metrics_path = ROOT / "results" / f"{exp_id}_metrics.json"
        if not metrics_path.exists():
            folds.append({"heldout": fold["heldout"], "experiment": exp_id, "status": "PENDING"})
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        item = {
            "heldout": fold["heldout"],
            "experiment": exp_id,
            "status": "DONE",
            "test_id": metric_row(metrics, "test_id"),
            "test_loco": metric_row(metrics, "test_loco"),
            "test_loco_ci": metrics["test_loco"].get("bootstrap_pearson_ci_95"),
            "test_id_per_cell": metrics["test_id"]["per_cell"],
            "test_loco_per_cell": metrics["test_loco"]["per_cell"],
            "test_loco_per_chrom": metrics["test_loco"]["per_chrom"],
        }
        folds.append(item)
    done = [fold for fold in folds if fold["status"] == "DONE"]
    summary = {"manifest": manifest, "folds": folds}
    if done:
        summary["macro"] = {
            "test_id_pearson_mean": sum(fold["test_id"]["pearson"] for fold in done) / len(done),
            "test_loco_pearson_mean": sum(fold["test_loco"]["pearson"] for fold in done) / len(done),
            "n_done": len(done),
        }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
