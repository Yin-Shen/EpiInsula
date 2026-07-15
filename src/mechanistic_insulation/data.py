"""Leakage-separated data construction for the mechanistic insulation model."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from torch.utils.data import Dataset

from mapping_transfer.residual_data import (
    CELLS,
    JOINT_H5,
    ResidualLOCODataset,
    apply_consensus,
    build_consensus,
    cell_key_to_id,
    chrom_name_by_id,
    concat_rows,
    load_cell_rows,
    load_maps,
    split_chrom_ids,
)
from src.canonical.consensus import locus_key
from src.der.data import MOTIF_COMPANION


ROOT = Path("/home/coder/DeepIS_v8")
SEQUENCE_COMPANION = (
    ROOT / "data/processed/borzoi_sequence_1kb_replan_20260619_v2.h5"
)
COARSE_HALF_WINDOW = 250_000
TARGET_BIN_HALF = 5_000
SEQUENCE_BIN_BP = 1_000
COARSE_LENGTH = 500


class SequenceGenomeTracks:
    """Load the ~200 MB frozen sequence companion once per process."""

    def __init__(self, path: str | Path = SEQUENCE_COMPANION):
        self.path = Path(path)
        self.by_chrom_id: dict[int, np.ndarray] = {}
        names = chrom_name_by_id()
        with h5py.File(self.path, "r") as handle:
            if int(handle.attrs["genome_bin_bp"]) != SEQUENCE_BIN_BP:
                raise ValueError("sequence companion bin size mismatch")
            for chrom_id, chrom_name in names.items():
                if chrom_name not in handle:
                    continue
                group = handle[chrom_name]
                embedding = group["embedding_projection"][:].astype(np.float16)
                ctcf = group["ctcf_prior"][:].astype(np.float16)[:, None]
                self.by_chrom_id[int(chrom_id)] = np.concatenate(
                    [embedding, ctcf], axis=1
                )
        if not self.by_chrom_id:
            raise RuntimeError(f"no chromosome tracks loaded from {self.path}")
        self.n_channels = int(next(iter(self.by_chrom_id.values())).shape[1])

    def window(self, chrom_id: int, sample_pos: int) -> np.ndarray:
        track = self.by_chrom_id[int(chrom_id)]
        center = int(sample_pos) + TARGET_BIN_HALF
        start_bp = center - COARSE_HALF_WINDOW
        if start_bp % SEQUENCE_BIN_BP:
            raise AssertionError((chrom_id, sample_pos, start_bp))
        start = start_bp // SEQUENCE_BIN_BP
        end = start + COARSE_LENGTH
        if start < 0 or end > track.shape[0]:
            raise IndexError((chrom_id, sample_pos, start, end, track.shape[0]))
        return track[start:end].T


class CoarseMotifCompanion:
    """Load only the coarse motif tensor needed by this model."""

    def __init__(self, path: str | Path = MOTIF_COMPANION):
        with h5py.File(path, "r") as handle:
            self.key = handle["key"][:].astype(np.int64)
            self.coarse = handle["coarse_motif"][:].astype(np.float32)

    def lookup(self, chrom: np.ndarray, pos: np.ndarray) -> np.ndarray:
        query = locus_key(chrom, pos)
        index = np.searchsorted(self.key, query)
        clipped = np.clip(index, 0, self.key.size - 1)
        found = self.key[clipped] == query
        if not found.all():
            raise KeyError(f"{int((~found).sum())} loci missing from motif companion")
        return self.coarse[clipped]


class MechanisticDataset(Dataset):
    def __init__(self, base: ResidualLOCODataset, sequence: SequenceGenomeTracks):
        self.base = base
        self.sequence = sequence
        for name in (
            "y", "cell", "chrom", "pos", "m0_y", "delta_y", "donor_std",
            "m0_feats",
        ):
            setattr(self, name, getattr(base, name))

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        return {
            "coarse": self.base.coarse_in[index],
            "sequence": self.sequence.window(
                int(self.base.chrom[index]), int(self.base.pos[index])
            ),
            "m0_feats": self.base.m0_feats[index],
            "delta_y": np.float32(self.base.delta_y[index]),
            "y": np.float32(self.base.y[index]),
            "m0_y": np.float32(self.base.m0_y[index]),
            "cell": np.int64(self.base.cell[index]),
            "chrom": np.int64(self.base.chrom[index]),
            "pos": np.int64(self.base.pos[index]),
        }


@dataclass
class SourceTrainVal:
    train: MechanisticDataset
    val: MechanisticDataset
    target_key: str
    source_keys: list[str]


def _with_motif(
    dataset: ResidualLOCODataset, motif: CoarseMotifCompanion
) -> ResidualLOCODataset:
    coarse = motif.lookup(dataset.chrom, dataset.pos)
    dataset.coarse_in = np.concatenate(
        [dataset.coarse_in, coarse], axis=1
    ).astype(np.float32)
    return dataset


def build_source_train_val(
    target_key: str,
    *,
    clip: float = 5.0,
    debug_max_per_chrom: int | None = None,
    h5_path: str | Path = JOINT_H5,
    motif_path: str | Path = MOTIF_COMPANION,
    sequence_path: str | Path = SEQUENCE_COMPANION,
) -> SourceTrainVal:
    """Build source-only train/val data; target labels are never loaded."""
    cell_map, _ = load_maps()
    splits = split_chrom_ids()
    source_keys = [cell for cell in CELLS if cell != target_key]
    source_ids = [cell_key_to_id(cell, cell_map) for cell in source_keys]
    with h5py.File(h5_path, "r") as handle:
        source_train = [
            load_cell_rows(
                handle, cell_id, splits["train"], clip, debug_max_per_chrom
            )
            for cell_id in source_ids
        ]
        source_val = [
            load_cell_rows(
                handle, cell_id, splits["val"], clip, debug_max_per_chrom
            )
            for cell_id in source_ids
        ]
    train_query = concat_rows(source_train)
    val_query = concat_rows(source_val)
    train_result = apply_consensus(
        train_query, build_consensus(train_query), leave_one_out=True, clip=clip
    )
    val_result = apply_consensus(
        val_query, build_consensus(val_query), leave_one_out=True, clip=clip
    )
    motif = CoarseMotifCompanion(motif_path)
    train_base = _with_motif(ResidualLOCODataset(train_query, train_result), motif)
    val_base = _with_motif(ResidualLOCODataset(val_query, val_result), motif)
    sequence = SequenceGenomeTracks(sequence_path)
    return SourceTrainVal(
        train=MechanisticDataset(train_base, sequence),
        val=MechanisticDataset(val_base, sequence),
        target_key=target_key,
        source_keys=source_keys,
    )


def build_target_test(
    target_key: str,
    *,
    clip: float = 5.0,
    h5_path: str | Path = JOINT_H5,
    motif_path: str | Path = MOTIF_COMPANION,
    sequence_path: str | Path = SEQUENCE_COMPANION,
) -> MechanisticDataset:
    """Build the held-out target test data after architecture/checkpoint freeze."""
    cell_map, _ = load_maps()
    splits = split_chrom_ids()
    target_id = cell_key_to_id(target_key, cell_map)
    source_ids = [
        cell_key_to_id(cell, cell_map) for cell in CELLS if cell != target_key
    ]
    with h5py.File(h5_path, "r") as handle:
        source = concat_rows(
            [
                load_cell_rows(handle, cell_id, splits["test"], clip)
                for cell_id in source_ids
            ]
        )
        target = load_cell_rows(handle, target_id, splits["test"], clip)
    result = apply_consensus(
        target, build_consensus(source), leave_one_out=False, clip=clip
    )
    motif = CoarseMotifCompanion(motif_path)
    base = _with_motif(ResidualLOCODataset(target, result), motif)
    return MechanisticDataset(base, SequenceGenomeTracks(sequence_path))
