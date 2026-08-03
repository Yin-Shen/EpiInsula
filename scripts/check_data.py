#!/usr/bin/env python3
"""Validate local FASTA/bigWig structure without asserting remote checksums.

This command checks file presence/readability, required chromosomes and lengths,
sample shapes, and finite values. Accessions are documented in DATA_DOWNLOAD.md;
this script does not query portal metadata or compare ENCODE/4DN MD5 values.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from epiinsula.bigwig import extract_dual_scale_sample, load_cell_specs, open_bigwig
from epiinsula.config import chromosome_order, load_config, resolve_reference_fasta
from epiinsula.merge import deep_merge, load_yaml
from epiinsula.provenance import portable_path


def portable_error(exc: Exception) -> str:
    message = str(exc).replace(str(ROOT.resolve()), ".")
    message = re.sub(r"(?<![A-Za-z0-9])/(?:[^\s:;,]+/?)+", "<external-path>", message)
    return f"{type(exc).__name__}: {message}"


def read_fai(fasta: Path) -> dict[str, int]:
    fai = Path(str(fasta) + ".fai")
    if not fai.exists():
        raise FileNotFoundError(f"Missing FASTA index: {fai}")
    sizes = {}
    with fai.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 2:
                sizes[fields[0]] = int(fields[1])
    return sizes


def required_chroms(cfg: dict) -> list[str]:
    chroms = set(cfg["genome"]["chromosomes"])
    for key in ("train_chroms", "val_chroms", "test_chroms"):
        chroms.update(cfg["splits"].get(key, []))
    return chromosome_order(list(chroms))


def check_bigwig_lengths(spec, fasta_sizes: dict[str, int], chroms: list[str], strict: bool) -> list[dict]:
    issues = []
    paths = dict(spec.signals)
    paths["IS"] = spec.target
    for assay, path in paths.items():
        if not path.exists():
            issues.append({
                "cell_line": spec.name,
                "assay": assay,
                "path": portable_path(path, ROOT),
                "error": "missing_file",
            })
            continue
        try:
            bw = open_bigwig(path)
            bw_sizes = bw.chroms()
            for chrom in chroms:
                if chrom not in bw_sizes:
                    issues.append({"cell_line": spec.name, "assay": assay, "chrom": chrom, "error": "missing_chrom"})
                    continue
                if chrom not in fasta_sizes:
                    issues.append({"cell_line": spec.name, "assay": assay, "chrom": chrom, "error": "missing_fasta_chrom"})
                    continue
                if strict and int(bw_sizes[chrom]) != int(fasta_sizes[chrom]):
                    issues.append(
                        {
                            "cell_line": spec.name,
                            "assay": assay,
                            "chrom": chrom,
                            "error": "chrom_length_mismatch",
                            "bigwig": int(bw_sizes[chrom]),
                            "fasta": int(fasta_sizes[chrom]),
                        }
                    )
        except Exception as exc:
            issues.append({
                "cell_line": spec.name,
                "assay": assay,
                "path": portable_path(path, ROOT),
                "error": portable_error(exc),
            })
        finally:
            try:
                bw.close()
            except Exception:
                pass
    return issues


def check_samples(spec, cfg: dict, fasta_sizes: dict[str, int]) -> list[dict]:
    issues = []
    windows = cfg["windows"]
    signal_order = cfg["signals"]["active"]
    expected_fine = (len(signal_order), (2 * windows["fine_half_window"]) // windows["fine_step"])
    expected_coarse = (len(signal_order), (2 * windows["coarse_half_window"]) // windows["coarse_step"])
    for item in cfg["sanity"]["sample_centers"]:
        chrom = item["chrom"]
        center = int(item["center"])
        if chrom not in fasta_sizes:
            issues.append({"cell_line": spec.name, "chrom": chrom, "error": "sample_missing_fasta_chrom"})
            continue
        if center - windows["coarse_half_window"] < 0 or center + windows["coarse_half_window"] > fasta_sizes[chrom]:
            issues.append({"cell_line": spec.name, "chrom": chrom, "center": center, "error": "sample_out_of_bounds"})
            continue
        try:
            fine, coarse, target = extract_dual_scale_sample(
                spec,
                chrom,
                center,
                windows["fine_half_window"],
                windows["fine_step"],
                windows["coarse_half_window"],
                windows["coarse_step"],
                signal_order,
            )
            if fine.shape != expected_fine:
                issues.append({"cell_line": spec.name, "chrom": chrom, "error": "fine_shape", "shape": list(fine.shape)})
            if coarse.shape != expected_coarse:
                issues.append({"cell_line": spec.name, "chrom": chrom, "error": "coarse_shape", "shape": list(coarse.shape)})
            if not np.isfinite(fine).all() or not np.isfinite(coarse).all() or not np.isfinite(target):
                issues.append({"cell_line": spec.name, "chrom": chrom, "center": center, "error": "non_finite_sample"})
        except Exception as exc:
            issues.append({
                "cell_line": spec.name,
                "chrom": chrom,
                "center": center,
                "error": portable_error(exc),
            })
    return issues


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument(
        "--phase-config",
        required=True,
        help="one configs/inputs_<cell>.yaml overlay; base.yaml is not standalone",
    )
    parser.add_argument("--output", default=str(ROOT / "results" / "logs" / "sanity_check.json"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg = deep_merge(cfg, load_yaml(args.phase_config))
    cfg["_config_path"] = f"{Path(args.config).name} + {Path(args.phase_config).name}"
    try:
        fasta = resolve_reference_fasta(cfg)
        fasta_sizes = read_fai(fasta)
    except Exception as exc:
        print(
            json.dumps({"status": "FAIL", "error": portable_error(exc)}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 2
    chroms = required_chroms(cfg)
    specs = load_cell_specs(cfg)
    strict = bool(cfg["sanity"].get("require_exact_chrom_lengths", True))
    issues = []
    for spec in specs:
        issues.extend(check_bigwig_lengths(spec, fasta_sizes, chroms, strict))
        issues.extend(check_samples(spec, cfg, fasta_sizes))
    status = "PASS" if not issues else "FAIL"
    payload = {
        "status": status,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg.get("_config_path", portable_path(args.config, ROOT)),
        "hg38_fa": portable_path(fasta, ROOT),
        "cell_lines": [spec.name for spec in specs],
        "chromosomes_checked": chroms,
        "n_issues": len(issues),
        "issues": issues,
        "verification_scope": {
            "checks": [
                "local_file_presence_and_bigwig_readability",
                "required_chromosome_names_and_lengths",
                "sample_window_shapes_and_finite_values",
            ],
            "does_not_check": [
                "remote_portal_checksum_or_md5",
                "remote_accession_metadata_identity",
            ],
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(json.dumps({
        "status": status,
        "n_issues": len(issues),
        "output": portable_path(out, ROOT),
    }, ensure_ascii=False))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
