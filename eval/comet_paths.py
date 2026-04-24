#!/usr/bin/env python3
"""Local path resolution for packaged SSA-COMET artifacts."""

from __future__ import annotations

from pathlib import Path


WORKSPACE = Path("/home/user")

MTL_ALIASES = {
    "McGill-NLP/ssa-comet-mtl",
    "ssa-comet-mtl",
    "ssa_comet_mtl",
    "ssa_comet_mtl_qe",
    "McGill-NLP/ssa-comet-mtl-qe",
}

QE_ALIASES = {
    "McGill-NLP/ssa-comet-qe",
    "ssa-comet-qe",
    "ssa_comet_qe",
}


def _first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def candidate_encoder_dirs() -> list[Path]:
    return [
        WORKSPACE / "data" / "downloads" / "afro_xlmr",
        WORKSPACE / "checkpoints" / "afro_xlmr",
    ]


def get_local_encoder_dir() -> Path | None:
    return _first_existing(candidate_encoder_dirs())


def candidate_mtl_checkpoints() -> list[Path]:
    return [
        WORKSPACE / "data" / "downloads" / "ssa_comet_mtl" / "checkpoints" / "model.ckpt",
        WORKSPACE / "checkpoints" / "ssa_comet_mtl" / "checkpoints" / "model.ckpt",
        WORKSPACE / "shared" / "hf_cache" / "models--McGill-NLP--ssa-comet-mtl-final"
        / "snapshots" / "9608f9d08d85ed4de1a4be5093edae6428440a1e" / "checkpoints" / "model.ckpt",
    ]


def candidate_qe_checkpoints() -> list[Path]:
    return [
        WORKSPACE / "data" / "downloads" / "ssa_comet_qe" / "checkpoints" / "model.ckpt",
        WORKSPACE / "checkpoints" / "ssa_comet_qe" / "checkpoints" / "model.ckpt",
    ]


def get_packaged_checkpoint(method_name: str) -> Path | None:
    if method_name in MTL_ALIASES:
        return _first_existing(candidate_mtl_checkpoints())
    if method_name in QE_ALIASES:
        return _first_existing(candidate_qe_checkpoints())
    return None


def infer_method_name(model_name_or_path: str, experiment: str = "mte") -> str:
    if model_name_or_path in QE_ALIASES:
        return "ssa_comet_qe"

    if model_name_or_path in MTL_ALIASES:
        return "ssa_comet_mtl_qe" if experiment == "qe" else "ssa_comet_mtl"

    path = Path(model_name_or_path)
    parent_name = path.parent.parent.name if path.name == "model.ckpt" and path.parent.name == "checkpoints" else path.stem
    normalized = parent_name.replace("-", "_")
    if normalized == "ssa_comet_qe":
        return "ssa_comet_qe"
    if normalized == "ssa_comet_mtl":
        return "ssa_comet_mtl_qe" if experiment == "qe" else "ssa_comet_mtl"
    if experiment == "qe" and not normalized.endswith("_qe"):
        return f"{normalized}_qe"
    return normalized
