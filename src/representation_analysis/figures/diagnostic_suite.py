# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>
"""Master orchestration suite for generating all biometric diagnostic figures.

Combines:
- ``ModelGeometryVisualizer`` for MDS, Shepard diagnostics, and tree topology.
- ``SharedRepresentationVisualizer`` for spectrum gates and granularity.
- ``AgreementCalibrationVisualizer`` for calibration, concordance, capability.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Ensure package root is in sys.path when executed directly as a script
_SRC_ROOT = str(Path(__file__).resolve().parents[2])
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

try:
    from representation_analysis.figures.agreement_calibration import (
        AgreementCalibrationVisualizer,
    )
    from representation_analysis.figures.model_geometry import (
        ModelGeometryVisualizer,
    )
    from representation_analysis.figures.shared_representations import (
        SharedRepresentationVisualizer,
    )
except ModuleNotFoundError:
    from agreement_calibration import AgreementCalibrationVisualizer
    from model_geometry import ModelGeometryVisualizer
    from shared_representations import SharedRepresentationVisualizer


class BiometricPlotSuite:
    """Master suite that renders individual standalone diagnostic figures."""

    def __init__(self, style_font: str = "sans-serif") -> None:
        self.geometry = ModelGeometryVisualizer(style_font=style_font)
        self.shared = SharedRepresentationVisualizer(style_font=style_font)
        self.calibration = AgreementCalibrationVisualizer(style_font=style_font)

    def render_all(
        self,
        results_directory: Path | str,
        output_directory: Path | str,
    ) -> list[Path]:
        """Render all 21 standalone individual diagnostic figures."""
        results_path = Path(results_directory).expanduser().resolve()
        output_path = Path(output_directory).expanduser().resolve()
        output_path.mkdir(parents=True, exist_ok=True)
        loader = self._build_record_loader(results_path)

        generated_files: list[Path] = []
        generated_files.extend(
            self._render_invariance_and_spectrum(loader, output_path)
        )
        generated_files.extend(
            self._render_calibration_and_replication(loader, output_path)
        )
        generated_files.extend(
            self._render_capability_and_influence(loader, output_path)
        )
        generated_files.extend(
            self._render_mds_and_stability(loader, output_path)
        )
        generated_files.extend(
            self._render_tree_topology_and_diagnostics(loader, output_path)
        )
        generated_files.extend(
            self._render_audit_and_escalation(loader, output_path)
        )
        return generated_files

    def _build_record_loader(
        self, results_path: Path
    ) -> Callable[[str], dict[str, Any]]:
        """Construct record loader that searches results and data stores."""
        scratch_p = (
            Path("/Users/tiago/.gemini/antigravity/brain")
            / "7a44937f-0f40-428e-8180-a5c3d4730332"
            / "scratch/sddift_v2_results_20261109/records"
        )
        search_roots = [
            results_path,
            Path(__file__).resolve().parents[3] / "results",
            Path(__file__).resolve().parents[3] / "data" / "results",
            scratch_p,
            Path("/Volumes/2TB/backup01/hpc_scratch_archive"),
        ]

        def load_json(relative_path: str) -> dict[str, Any]:
            filename = Path(relative_path).name
            for root in search_roots:
                if not root.exists():
                    continue
                match = self._find_matching_json_file(
                    root, relative_path, filename
                )
                if match:
                    return match
            return {}

        return load_json

    @staticmethod
    def _find_matching_json_file(
        root: Path, relative_path: str, filename: str
    ) -> dict[str, Any] | None:
        """Search directly, by basename, or in child subdirectories."""
        for cand in [root / relative_path, root / filename]:
            if cand.is_file():
                try:
                    return json.loads(cand.read_text())
                except Exception:
                    pass
        try:
            for subdir in root.iterdir():
                if subdir.is_dir() and (subdir / filename).is_file():
                    try:
                        return json.loads((subdir / filename).read_text())
                    except Exception:
                        pass
        except Exception:
            pass
        return None

    def _render_invariance_and_spectrum(
        self,
        loader: Callable[[str], dict[str, Any]],
        output_path: Path,
    ) -> list[Path]:
        """Render multi-draw invariance, partner shifts, and spectrum gates."""
        rendered: list[Path] = []

        ver = loader("sddift_verify_FETAL_PLANES_16draw.json")
        fp_chk = loader("sddift_FP_checks.json")
        if ver and fp_chk:
            out_file = output_path / "multi_draw_batch_order_invariance.png"
            self.shared.plot_multi_draw_invariance(ver, fp_chk, out_file)
            rendered.append(out_file)

        trial1 = loader("trial_v1/e2_trial.json")
        trial2 = loader("trial_v2/e2_trial.json")
        if trial1 and trial2:
            out_file = output_path / "multi_draw_partner_agreement_shift.png"
            self.shared.plot_partner_agreement_shift(
                trial1, trial2, "SD-DIFT", out_file
            )
            rendered.append(out_file)

        primary_space = loader("primary_space_FP_TRIAL300_v2.json")
        if primary_space:
            out_file = output_path / "primary_space_spectrum_gate.png"
            self.shared.plot_primary_space_spectrum_gate(
                primary_space, out_file
            )
            rendered.append(out_file)

        return rendered

    def _render_calibration_and_replication(
        self,
        loader: Callable[[str], dict[str, Any]],
        output_path: Path,
    ) -> list[Path]:
        """Render cross-cohort calibration bounds and concordance."""
        rendered: list[Path] = []

        ucl_rec = loader("results_biometric_v1/external_wave2/e3_UCL.json")
        african_rec = loader(
            "results_biometric_v1/external_wave2/e3_AFRICAN.json"
        )
        if ucl_rec and african_rec:
            out_file = output_path / "calibrated_cross_cohort_concordance.png"
            self.calibration.plot_calibrated_cross_cohort_concordance(
                ucl_rec, african_rec, out_file
            )
            rendered.append(out_file)

            out_file = output_path / "calibrated_agreement_concordance.png"
            self.calibration.plot_calibrated_agreement_concordance(
                ucl_rec, african_rec, out_file
            )
            rendered.append(out_file)

        ucl_k5 = loader("results_biometric_v1/external_wave2/e2_UCL_k5.json")
        hc18_k5 = loader("results_biometric_v1/external_wave2/e2_HC18_k5.json")
        african_k5 = loader(
            "results_biometric_v1/external_wave2/e2_AFRICAN_k5.json"
        )
        if ucl_k5 and hc18_k5 and african_k5:
            out_file = output_path / "fixed_neighborhood_replication.png"
            self.calibration.plot_fixed_neighborhood_replication(
                ucl_k5, hc18_k5, african_k5, out_file
            )
            rendered.append(out_file)

        return rendered

    def _render_capability_and_influence(
        self,
        loader: Callable[[str], dict[str, Any]],
        output_path: Path,
    ) -> list[Path]:
        """Render capability-vs-agreement and encoder influence."""
        rendered: list[Path] = []

        capability_rec = (
            loader("trial_p2item2_real.json")
            or loader("capability_trend.json")
            or loader("e11_capability.json")
        )
        probe_rec = loader("p3_probes.json")
        agreement_rec = loader("e2_agreement.json")

        if capability_rec:
            out_file = output_path / "capability_vs_partner_agreement.png"
            self.calibration.plot_capability_vs_partner_agreement(
                capability_rec, out_file
            )
            rendered.append(out_file)

            out_file = (
                output_path / "capability_rank_vs_linear_correlations.png"
            )
            self.calibration.plot_capability_rank_vs_linear_correlations(
                capability_rec, out_file
            )
            rendered.append(out_file)

        if probe_rec and agreement_rec:
            out_file = (
                output_path / "encoder_influence_and_performance_audit.png"
            )
            self.calibration.plot_encoder_influence_and_performance_audit(
                probe_rec, agreement_rec, out_file
            )
            rendered.append(out_file)

        return rendered

    def _render_mds_and_stability(
        self,
        loader: Callable[[str], dict[str, Any]],
        output_path: Path,
    ) -> list[Path]:
        """Render metric MDS maps, scree, and bootstrap stability curves."""
        rendered: list[Path] = []

        mds_boot = (
            loader("trial_e18_boot.json") or loader("mds_bootstrap.json")
        )
        if mds_boot:
            out_file = output_path / "metric_multidimensional_scaling_map.png"
            self.geometry.plot_metric_multidimensional_scaling_map(
                mds_boot, out_file
            )
            rendered.append(out_file)

        cmds_rec = (
            loader("trial_e18_boot.json")
            or loader("shared_space_mds.json")
            or loader("mds_final.json")
        )
        if cmds_rec:
            out_file = (
                output_path / "classical_multidimensional_scaling_spectrum.png"
            )
            self.geometry.plot_classical_multidimensional_scaling_spectrum(
                cmds_rec, out_file
            )
            rendered.append(out_file)

        knn_rec = (
            loader("trial_e18_boot.json")
            or loader("knn_sweep_full.json")
            or loader("c5_fewshot.json")
        )
        if knn_rec:
            out_file = (
                output_path / "bootstrap_nearest_neighbor_stability.png"
            )
            self.geometry.plot_bootstrap_nearest_neighbor_stability(
                knn_rec, out_file
            )
            rendered.append(out_file)

        return rendered

    def _render_tree_topology_and_diagnostics(
        self,
        loader: Callable[[str], dict[str, Any]],
        output_path: Path,
    ) -> list[Path]:
        """Render rank-monotonic maps, Shepard plots, and 5D tree plots."""
        map_rec = (
            loader("trial_e18_boot.json")
            or loader("mds_figure_final.json")
            or loader("mds_final.json")
            or loader("mds_honest.json")
            or loader("e18b_model_map.json")
        )
        if not map_rec:
            return []

        rendered: list[Path] = []
        out_map = output_path / "rank_monotonic_uncrowded_model_map.png"
        self.geometry.plot_rank_monotonic_uncrowded_model_map(map_rec, out_map)
        rendered.append(out_map)

        out_shep = output_path / "shepard_diagram_diagnostics.png"
        self.geometry.plot_shepard_diagram_diagnostics(map_rec, out_shep)
        rendered.append(out_shep)

        agree_rec = loader("e2_agreement.json")
        if agree_rec and "measures" in agree_rec:
            measure_configs = [
                ("debiased_cka", "cka", "Debiased CKA"),
                ("cknna", "cknna", "CKNNA"),
                ("mutual_knn", "knn", "Mutual k-NN"),
            ]
            for m_key, slug, m_label in measure_configs:
                if m_key in agree_rec["measures"]:
                    m_map = (
                        output_path
                        / f"rank_monotonic_uncrowded_model_map_{slug}.png"
                    )
                    r_coords, _ = (
                        self.geometry.plot_agreement_measure_model_map(
                            agree_rec,
                            m_key,
                            m_map,
                            measure_title=(
                                f"Rank-Monotonic 2D Model Map & MST "
                                f"({m_label})"
                            ),
                        )
                    )
                    rendered.append(m_map)

                    m_shep = (
                        output_path
                        / f"shepard_diagram_diagnostics_{slug}.png"
                    )
                    self.geometry.plot_agreement_measure_shepard(
                        agree_rec,
                        m_key,
                        m_shep,
                        measure_title=(
                            f"Shepard Diagram: Rank-Monotonic Fit ({m_label})"
                        ),
                        rank_coordinates=r_coords,
                    )
                    rendered.append(m_shep)

            rendered.extend(
                self.geometry.plot_cross_measure_agreement_suite(
                    agree_rec, output_path
                )
            )

        out_scree = output_path / "stress_vs_dimension_scree.png"
        self.geometry.plot_stress_vs_dimension_scree(map_rec, out_scree)
        rendered.append(out_scree)

        rendered.extend(
            self._render_mst_and_cophenetic_planes(map_rec, output_path)
        )
        return rendered

    def _render_mst_and_cophenetic_planes(
        self, map_rec: dict[str, Any], output_path: Path
    ) -> list[Path]:
        """Render tree projections onto metric/monotonic planes and distortion."""
        rendered = []
        out_metric = output_path / "tree_topology_on_metric_plane.png"
        self.geometry.plot_tree_topology_on_metric_plane(map_rec, out_metric)
        rendered.append(out_metric)

        out_rank = output_path / "tree_topology_on_rank_monotonic_plane.png"
        self.geometry.plot_tree_topology_on_rank_monotonic_plane(
            map_rec, out_rank
        )
        rendered.append(out_rank)

        out_coph = output_path / "cophenetic_distortion_comparison.png"
        self.geometry.plot_cophenetic_distortion_comparison(map_rec, out_coph)
        rendered.append(out_coph)
        return rendered

    def _render_audit_and_escalation(
        self,
        loader: Callable[[str], dict[str, Any]],
        output_path: Path,
    ) -> list[Path]:
        """Render normalization check, granularity ladder, compute budgets."""
        rendered: list[Path] = []

        norm_l2 = (
            loader("swept/e2_norm_l2_check.json")
            or loader("normalisation_audit.json")
        )
        norm_none = loader("swept/e2_norm_none_check.json")
        node_fat = loader("det_xnode/e2_fat1.json")
        node_standard = loader("det_xnode/e2_node8.json")
        if norm_l2 and (norm_none or node_fat):
            out_file = output_path / "normalization_and_cross_node_audit.png"
            self.shared.plot_normalization_and_cross_node_audit(
                norm_l2,
                norm_none or norm_l2,
                node_fat or norm_l2,
                node_standard or norm_l2,
                out_file,
            )
            rendered.append(out_file)

        granularity_rec = (
            loader("swept/e6_allplanes_repro.json")
            or loader("granularity_hierarchy.json")
        )
        if granularity_rec:
            out_file = output_path / "granularity_hierarchy_ladder.png"
            self.shared.plot_granularity_hierarchy_ladder(
                granularity_rec, out_file
            )
            rendered.append(out_file)

        ceiling_rec = (
            loader("swept/d8_ceiling_cost.json")
            or loader("grid_ceilings.json")
        )
        if ceiling_rec:
            out_file = output_path / "augmentation_ceiling_and_compute_budget.png"
            self.shared.plot_augmentation_ceiling_and_compute_budget(
                ceiling_rec, out_file
            )
            rendered.append(out_file)

        return rendered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Path to results directory",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Path to output figures directory",
    )
    args = parser.parse_args()

    suite = BiometricPlotSuite()
    output_files = suite.render_all(args.results_dir, args.out_dir)
    print(
        f"Generated {len(output_files)} figures successfully in {args.out_dir}"
    )


if __name__ == "__main__":
    main()
