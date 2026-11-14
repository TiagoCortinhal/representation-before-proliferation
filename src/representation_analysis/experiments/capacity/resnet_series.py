# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""ResNet depth-scaling series analysis across architectural capacity rungs."""

from __future__ import annotations

import gc
import hashlib
import itertools
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ...config import Config, frozen, stamp, write_json
from ...inputs.selection import frame_lists
from ...measures import ReleaseSpace
from ...measures.alignment import (
    centred_gram,
    cka_from_grams,
    cknna_sparse,
    hsic_unbiased_fast,
    mutual_knn_score,
    procrustes_similarity,
    top_k_indices,
)
from ...measures.probes import balanced_accuracy, fit_linear

PANEL_ENCODERS: tuple[str, ...] = (
    "FetalCLIP",
    "DINOv2",
    "DINOv2-B",
    "MAE-B",
    "Sup-ViT-B",
    "CLIP-LAION-B",
    "BiomedCLIP",
    "RAD-DINO",
    "ResNet50",
    "ConvNeXt-B",
    "SAM",
    "MedSAM",
    "USFM",
    "UltraSAM",
    "MOFO",
    "SD-DIFT",
)

TIMM_RESNET_SERIES: tuple[tuple[str, str], ...] = (
    ("resnet18a1", "resnet18.a1_in1k"),
    ("resnet34a1", "resnet34.a1_in1k"),
    ("resnet50", "resnet50.a1_in1k"),
    ("resnet101a1", "resnet101.a1_in1k"),
    ("resnet152a1", "resnet152.a1_in1k"),
)

LEGACY_RESNET_SERIES: tuple[tuple[str, str], ...] = (
    ("resnet10t", "resnet10t.c3_in1k"),
    ("resnet14t", "resnet14t.c3_in1k"),
    ("resnet18", "resnet18.a1_in1k"),
    ("resnet50", "resnet50.a1_in1k"),
)

MEASURES: tuple[str, ...] = (
    "debiased_cka",
    "procrustes",
    "mutual_knn",
    "cknna",
)
NEIGHBOUR_MEASURES: tuple[str, ...] = ("mutual_knn", "cknna")


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    """Normalise rows of a 2D array to unit L2 norm."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    return matrix / norms


def _sha256_file(path: str | Path) -> str:
    """Compute streaming SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_patient_fold_assignment(
    patients: np.ndarray, folds: int = 5, seed: int = 0
) -> dict[str, Any]:
    """Deterministically assign unique patients to folds and record digests."""
    pats_str = np.asarray([str(p) for p in patients])
    unique_pats = list(dict.fromkeys(pats_str.tolist()))
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(unique_pats))
    blocks = np.array_split(perm, int(folds))
    pat_to_fold: dict[str, int] = {}
    for fold_idx, block in enumerate(blocks):
        for idx in block:
            pat_to_fold[unique_pats[int(idx)]] = int(fold_idx)
    fold_of_row = np.array([pat_to_fold[p] for p in pats_str], dtype=int)
    assign_bytes = json.dumps(
        sorted(pat_to_fold.items()), separators=(",", ":")
    ).encode()
    row_bytes = fold_of_row.astype(np.int64).tobytes()
    order_bytes = json.dumps(unique_pats, separators=(",", ":")).encode()
    return {
        "n_folds": int(folds),
        "n_patients": len(unique_pats),
        "seed": int(seed),
        "assignment_sha256": hashlib.sha256(assign_bytes).hexdigest(),
        "row_membership_sha256": hashlib.sha256(row_bytes).hexdigest(),
        "patient_order_sha256": hashlib.sha256(order_bytes).hexdigest(),
        "_fold_of_row": fold_of_row,
    }


class ResNetDepthSeriesAnalyzer:
    """Evaluates representation scaling across pretrained ResNet depth ladders.

    Supports both the 4-model compact depth series (ResNet-10t to ResNet-50)
    and the 5-model standard depth ladder (ResNet-18 to ResNet-152).
    """

    def __init__(
        self,
        config: Config | None = None,
        series_spec: tuple[tuple[str, str], ...] = TIMM_RESNET_SERIES,
        panel_encoders: tuple[str, ...] = PANEL_ENCODERS,
    ) -> None:
        self.config = config or Config()
        self.series_spec = series_spec
        self.panel_encoders = panel_encoders

    @property
    def series_names(self) -> tuple[str, ...]:
        """Short identifiers of the ResNet depth series."""
        return tuple(short for short, _ in self.series_spec)

    @staticmethod
    def parameter_counts(
        series_spec: tuple[tuple[str, str], ...],
    ) -> dict[str, dict[str, int]]:
        """Query exact total and backbone parameter counts via timm on meta."""
        import timm
        import torch

        counts: dict[str, dict[str, int]] = {}
        for short, timm_name in series_spec:
            with torch.device("meta"):
                model_total = timm.create_model(timm_name, pretrained=False)
                total_params = sum(p.numel() for p in model_total.parameters())
                model_backbone = timm.create_model(
                    timm_name, pretrained=False, num_classes=0
                )
                backbone_params = sum(
                    p.numel() for p in model_backbone.parameters()
                )
            counts[short] = {
                "timm_name": timm_name,
                "total_params": int(total_params),
                "backbone_params_num_classes_0": int(backbone_params),
            }
        return counts

    def extract_series_embeddings(
        self,
        frame_list_path: str | Path,
        masks_path: str | Path,
        listing_path: str | Path,
        out_dir: str | Path,
        batch_size: int = 64,
        max_rows: int = 0,
    ) -> dict[str, Path]:
        """Extract L2-unnormalised global-pooled features for series models."""
        import timm
        import torch
        from PIL import Image
        from torchvision import transforms

        from ...experiments.frames.detector_masks import masking_transform
        from ...inputs.sources import FrameSource

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        _, paths, _, _, _ = frame_lists.read(str(frame_list_path))
        if max_rows and max_rows < len(paths):
            paths = paths[:max_rows]

        cohort_name = frozen.cohort_of(str(frame_list_path))
        source = FrameSource(self.config, condition="no-text")
        store = source.masks(Path(masks_path), cohort_name)
        index_of = source.frame_index(str(listing_path), cohort_name)
        masked_fn = masking_transform(store, index_of, "no-text")

        preprocess = transforms.Compose(
            [
                transforms.Resize(
                    (224, 224),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        saved_files: dict[str, Path] = {}
        for short, timm_name in self.series_spec:
            target_file = out_path / f"E_{short}.npy"
            if target_file.exists():
                existing = np.load(target_file, mmap_mode="r")
                if existing.shape[0] == len(paths):
                    saved_files[short] = target_file
                    continue
            model = timm.create_model(
                timm_name, pretrained=True, num_classes=0
            )
            model.eval().to(device)
            blocks: list[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, len(paths), batch_size):
                    batch_paths = paths[start : start + batch_size]
                    imgs = [
                        preprocess(
                            masked_fn(Image.open(p).convert("RGB"), str(p))
                        )
                        for p in batch_paths
                    ]
                    tensor_batch = torch.stack(imgs, dim=0).to(device)
                    feats = model(tensor_batch).float().cpu().numpy()
                    blocks.append(feats)
            full_arr = np.concatenate(blocks, axis=0).astype(np.float32)
            np.save(target_file, full_arr)
            saved_files[short] = target_file
            del model, blocks, full_arr
            if device.type == "cuda":
                torch.cuda.empty_cache()
        return saved_files

    @staticmethod
    def compute_pair_measure(
        measure: str,
        name_a: str,
        name_b: str,
        views: dict[str, np.ndarray],
        grams: dict[str, np.ndarray],
        self_hsic: dict[str, float],
        l2_views: dict[str, np.ndarray],
        k: int,
    ) -> float:
        """Compute one of the four primary alignment metrics between models."""
        if measure == "debiased_cka":
            return float(
                cka_from_grams(
                    grams[name_a],
                    grams[name_b],
                    self_hsic[name_a],
                    self_hsic[name_b],
                )
            )
        if measure == "procrustes":
            return float(procrustes_similarity(views[name_a], views[name_b]))
        if measure == "mutual_knn":
            return float(
                mutual_knn_score(
                    l2_views[name_a], l2_views[name_b], k=k, normalize=False
                )
            )
        idx_a, sim_a = top_k_indices(l2_views[name_a], k)
        idx_b, sim_b = top_k_indices(l2_views[name_b], k)
        return float(cknna_sparse(idx_a, sim_a, idx_b, sim_b))

    def evaluate_series(
        self,
        frame_list_path: str | Path,
        panel_cache_dir: str | Path,
        series_cache_dir: str | Path,
        fold_record_path: str | Path,
        out_path: str | Path,
        folds: int = 5,
        seed: int = 0,
        bootstrap_draws: int = 2000,
        max_rows: int = 0,
    ) -> dict[str, Any]:
        """Run probing and representational agreement analysis for the series."""
        self.config.apply_threads()

        spec, _, row_indices, patient_ids, plane_labels = frame_lists.read(
            str(frame_list_path)
        )
        rows = np.asarray(row_indices, dtype=int)
        patients = np.asarray(patient_ids)
        planes = np.asarray(plane_labels)
        if max_rows and max_rows < len(rows):
            rows = rows[:max_rows]
            patients = patients[:max_rows]
            planes = planes[:max_rows]

        n_samples = int(len(rows))
        components = 150
        hood = frozen.neighbourhood(n_samples)
        k_val = int(hood["k"])
        chance_val = float(k_val / max(n_samples - 1, 1))
        space_builder = ReleaseSpace(
            self.config, width=components, prescale="standardise"
        )

        # Load series embeddings and build 150-d standardised spaces
        series_raw: dict[str, np.ndarray] = {}
        series_views: dict[str, np.ndarray] = {}
        series_shas: dict[str, str] = {}
        for short in self.series_names:
            fpath = Path(series_cache_dir) / f"E_{short}.npy"
            raw_arr = np.load(fpath)
            if raw_arr.shape[0] != n_samples:
                raw_arr = raw_arr[:n_samples]
            raw_f64 = raw_arr.astype(np.float64)
            series_raw[short] = raw_f64
            series_views[short] = space_builder.build(
                short, raw_f64
            ).unwhitened
            series_shas[f"E_{short}_sha256"] = _sha256_file(fpath)

        # Load 16 panel encoders
        panel_views: dict[str, np.ndarray] = {}
        for name in self.panel_encoders:
            p_file = Path(panel_cache_dir) / f"E_{name}.npy"
            block = np.load(p_file)[rows].astype(np.float64)
            panel_views[name] = space_builder.build(name, block).unwhitened
            del block
            gc.collect()

        # Verify patient-grouped fold assignment
        fold_info = compute_patient_fold_assignment(patients, folds, seed)
        fold_of_row = fold_info.pop("_fold_of_row")
        n_folds = fold_info["n_folds"]
        if not max_rows and Path(fold_record_path).exists():
            ref_data = json.loads(Path(fold_record_path).read_text())
            ref_folds = ref_data["fold_assignment"]
            for digest_key in (
                "assignment_sha256",
                "row_membership_sha256",
                "patient_order_sha256",
            ):
                if fold_info[digest_key] != ref_folds[digest_key]:
                    raise ValueError(
                        f"Reconstructed {digest_key} does not match reference."
                    )

        # Out-of-fold linear probing on each ResNet rung
        penalty = float(self.config.probes.logistic_c)
        max_iter = int(self.config.probes.max_iter)
        labels_str = np.array([str(int(c)) for c in planes])
        probing_results: dict[str, dict[str, Any]] = {}

        for short in self.series_names:
            for space_tag, feat_mat in (
                ("150_unwhitened", series_views[short]),
                ("native_width", series_raw[short]),
            ):
                oof_preds = np.empty(n_samples, dtype=labels_str.dtype)
                for fold_idx in range(n_folds):
                    held_out = fold_of_row == fold_idx
                    if not held_out.any() or held_out.all():
                        continue
                    fitted = fit_linear(
                        feat_mat[~held_out],
                        labels_str[~held_out],
                        c_val=penalty,
                        max_iter=max_iter,
                        rescale=(space_tag == "native_width"),
                    )
                    oof_preds[held_out] = fitted.predict(feat_mat[held_out])
                bal_acc = float(balanced_accuracy(labels_str, oof_preds))
                probing_results.setdefault(short, {})[space_tag] = {
                    "balanced_accuracy": bal_acc,
                    "width": int(feat_mat.shape[1]),
                }
        del series_raw
        gc.collect()

        # Precompute centred Grams, self-HSIC, and L2-normalised views
        all_views: dict[str, np.ndarray] = dict(panel_views)
        for short, view_mat in series_views.items():
            all_views[f"series:{short}"] = view_mat

        grams: dict[str, np.ndarray] = {}
        self_hsic: dict[str, float] = {}
        l2_views: dict[str, np.ndarray] = {}
        for key, view_mat in all_views.items():
            gram = centred_gram(view_mat)
            grams[key] = gram
            self_hsic[key] = float(hsic_unbiased_fast(gram, gram))
            l2_views[key] = _l2_normalise(view_mat)

        # Within-series pairs
        series_pairs = list(itertools.combinations(self.series_names, 2))
        within_series: dict[str, Any] = {}
        for measure in MEASURES:
            pair_vals: dict[str, float] = {}
            for a_name, b_name in series_pairs:
                pair_vals[f"{a_name}|{b_name}"] = self.compute_pair_measure(
                    measure,
                    f"series:{a_name}",
                    f"series:{b_name}",
                    all_views,
                    grams,
                    self_hsic,
                    l2_views,
                    k_val,
                )
            arr_vals = np.asarray(list(pair_vals.values()), dtype=float)
            within_series[measure] = {
                "mean_over_series_pairs": float(np.mean(arr_vals)),
                "pairs": pair_vals,
                "normalised_l2": bool(measure in NEIGHBOUR_MEASURES),
            }

        # Series vs non-ResNet panel (15 encoders)
        other_panel = [enc for enc in self.panel_encoders if enc != "ResNet50"]
        against_panel: dict[str, Any] = {}
        for short in self.series_names:
            against_panel[short] = {}
            for measure in MEASURES:
                per_other: dict[str, float] = {}
                for other_enc in other_panel:
                    per_other[other_enc] = self.compute_pair_measure(
                        measure,
                        f"series:{short}",
                        other_enc,
                        all_views,
                        grams,
                        self_hsic,
                        l2_views,
                        k_val,
                    )
                arr_vals = np.asarray(list(per_other.values()), dtype=float)
                rng = np.random.default_rng(seed)
                boot_draws = np.array(
                    [
                        np.mean(
                            rng.choice(
                                arr_vals, size=len(arr_vals), replace=True
                            )
                        )
                        for _ in range(bootstrap_draws)
                    ],
                    dtype=float,
                )
                against_panel[short][measure] = {
                    "mean_over_15_other_encoders": float(np.mean(arr_vals)),
                    "ci95_bootstrap_15_encoders": [
                        float(np.quantile(boot_draws, 0.025)),
                        float(np.quantile(boot_draws, 0.975)),
                    ],
                    "per_encoder": per_other,
                }

        param_counts = self.parameter_counts(self.series_spec)
        record: dict[str, Any] = {
            "analysis": "resnet_depth_series",
            "scope": "exploratory_depth_scaling",
            "cohort": spec.get("cohort"),
            "n_rows": n_samples,
            "k": k_val,
            "chance_level": chance_val,
            "components": components,
            "series_order": list(self.series_names),
            "series_timm_names": {s: t for s, t in self.series_spec},
            "parameter_counts": param_counts,
            "linear_probing": probing_results,
            "within_series_agreement": within_series,
            "against_15_other_panel_encoders": against_panel,
            "other_panel_encoders": other_panel,
            "fold_assignment": fold_info,
            "series_sha256": series_shas,
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "rows_capped_for_smoke": bool(max_rows),
            "frozen_stamp": stamp(),
            "realised": frozen.realised(
                cohort=str(spec.get("cohort") or "FETAL_PLANES"),
                n_frames=n_samples,
                d=components,
                k_knn=k_val,
            ),
            "provenance": self.config.provenance(),
        }
        write_json(str(out_path), record)
        return record
