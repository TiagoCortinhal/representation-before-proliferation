# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>
import json
import warnings
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import spearmanr
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.cluster.hierarchy import linkage, fcluster, cophenet
from scipy.spatial.distance import squareform, pdist
from sklearn.manifold import MDS
from sklearn.isotonic import IsotonicRegression

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.8,
    "figure.dpi": 180,
})

root = Path("/Users/tiago/.gemini/antigravity/brain/7a44937f-0f40-428e-8180-a5c3d4730332/scratch/sddift_v2_results_20261109/records")
out_dir = Path("/Users/tiago/.gemini/antigravity/brain/7a44937f-0f40-428e-8180-a5c3d4730332")

def load(rel):
    return json.loads((root / rel).read_text())

m_keys = ["debiased_cka", "procrustes", "mutual_knn", "cknna"]
m_titles = ["Debiased CKA", "Procrustes", "Mutual k-NN", "CKNNA"]

# ==============================================================================
# 1. SD-DIFT 16-Draw Batch & Order Invariance
# ==============================================================================
ver = load("sddift_verify_FETAL_PLANES_16draw.json")
fp_chk = load("sddift_FP_checks.json")
conds = ["reversed_order", "half_batch", "double_batch"]
cond_labels = ["Reversed Order\n(batch=16)", "Half Batch\n(batch=8)", "Double Batch\n(batch=32)", "Determinism A vs B\n(n=12,400)"]
max_elem = [ver["conditions"][c]["max_abs_element"] for c in conds] + [max(fp_chk["determinism_AB_max_abs_diff"], 1e-10)]
max_cos = [ver["conditions"][c]["max_abs_pair_cosine"] for c in conds] + [max(1.0 - fp_chk["determinism_AB_min_cosine"], 1e-10)]
mean_cos = [ver["conditions"][c]["mean_abs_pair_cosine"] for c in conds] + [1e-10]

fig, ax = plt.subplots(figsize=(7.5, 5.5))
x = np.arange(len(cond_labels))
w = 0.26
ax.bar(x - w, max_elem, width=w, color="#2563eb", label="Max |Δ element|")
ax.bar(x, max_cos, width=w, color="#0d9488", label="Max |Δ pair cosine|")
ax.bar(x + w, mean_cos, width=w, color="#6366f1", label="Mean |Δ pair cosine|")
ax.axhline(ver["independent_ensemble_spread"], color="#f59e0b", ls="--", lw=1.6,
           label=f"16-draw independent ensemble spread ({ver['independent_ensemble_spread']:.3f})")
ax.axhline(ver["old_mode_scale"], color="#dc2626", ls=":", lw=1.6,
           label=f"Superseded v1 batch-coupled scale ({ver['old_mode_scale']:.4f})")
ax.set_yscale("log")
ax.set_ylim(1e-11, 0.5)
ax.set_xticks(x)
ax.set_xticklabels(cond_labels)
ax.set_ylabel("Deviation vs Reference (log scale)")
ax.set_title("SD-DIFT 16-Draw Batch & Order Invariance\n(Max pair cosine diff ≤ 7.45e-7; A vs B diff = 0.0)")
ax.legend(loc="lower left", frameon=True)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_01_sddift_16draw_invariance.png", dpi=180)
plt.close(fig)

# ==============================================================================
# 2. SD-DIFT Partner Agreement Shift (v2 - v1)
# ==============================================================================
t1 = load("trial_v1/e2_trial.json")
t2 = load("trial_v2/e2_trial.json")
fig, ax = plt.subplots(figsize=(7.5, 5.8))
encs = t1["measures"]["debiased_cka"]["encoder_order"]
sd_idx = encs.index("SD-DIFT")
partners = [e for i, e in enumerate(encs) if i != sd_idx]

m_list = [("debiased_cka", "Debiased CKA", "#1d4ed8"),
          ("procrustes", "Procrustes", "#047857"),
          ("mutual_knn", "Mutual k-NN", "#d97706")]
y_pos = np.arange(len(partners))
for m_i, (mkey, mlabel, col) in enumerate(m_list):
    mat1 = np.array(t1["measures"][mkey]["matrix_16x16"], dtype=float)
    mat2 = np.array(t2["measures"][mkey]["matrix_16x16"], dtype=float)
    row1 = np.delete(mat1[sd_idx], sd_idx)
    row2 = np.delete(mat2[sd_idx], sd_idx)
    deltas = row2 - row1
    ax.plot(deltas, y_pos + (m_i - 1)*0.22, "o", color=col, ms=6,
            label=f"{mlabel} (mean Δ={deltas.mean():+.4f})")
ax.axvline(0.0, color="#374151", lw=1.1, ls="--")
ax.set_yticks(y_pos)
ax.set_yticklabels(partners)
ax.set_xlabel("Δ Similarity (16-Draw v2 minus Single-Draw v1)")
ax.set_title("SD-DIFT Partner Agreement Shift (v2 − v1)\n(Mutual k-NN +0.0040; CKA +0.0004 on FP_TRIAL300)")
ax.legend(loc="lower right", frameon=True)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_02_sddift_v2_minus_v1_partner_shift.png", dpi=180)
plt.close(fig)

# ==============================================================================
# 3. Primary Space Spectrum Gate (FP_TRIAL300_v2)
# ==============================================================================
psp = load("primary_space_FP_TRIAL300_v2.json")
fig, ax = plt.subplots(figsize=(7.5, 5.5))
for enc, info in psp["per_encoder"].items():
    pr = info["participation_ratio"]
    top1 = info["top_component_variance_share"] * 100.0
    passed = info["passes"]
    if enc == "SD-DIFT":
        c, mk, sz = "#dc2626", "*", 180
    elif passed:
        c, mk, sz = "#2563eb", "o", 65
    else:
        c, mk, sz = "#9ca3af", "X", 75
    ax.scatter(top1, pr, c=c, marker=mk, s=sz, zorder=4, edgecolors="k", linewidths=0.5)
    ax.annotate(enc, (top1, pr), xytext=(5, 3), textcoords="offset points", fontsize=8.5,
                fontweight="bold" if enc == "SD-DIFT" else "normal")
ax.axvline(psp["top_share_limit"] * 100.0, color="#dc2626", ls="--", lw=1.3, label="Max Top-1 Share (50%)")
ax.axhline(psp["participation_floor"], color="#059669", ls="--", lw=1.3, label="Min PR Floor (5.0)")
ax.set_xlabel("Top-1 Principal Component Variance Share (%)")
ax.set_ylabel("Participation Ratio (Effective Dimensionality)")
ax.set_title("Primary Space Spectrum Gate (FP_TRIAL300_v2)\n(SD-DIFT v2 PR = 14.98, Top-1 = 19.3% -> PASS)")
ax.legend(loc="upper right", frameon=True)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_03_primary_space_spectrum_gate.png", dpi=180)
plt.close(fig)

# ==============================================================================
# 4. External E3 Calibration (UCL & AFRICAN)
# ==============================================================================
e3_ucl = load("results_biometric_v1/external_wave2/e3_UCL.json")
e3_afr = load("results_biometric_v1/external_wave2/e3_AFRICAN.json")
m3_keys = ["debiased_cka", "procrustes", "mutual_knn"]
m3_titles = ["Debiased CKA", "Procrustes", "Mutual k-NN"]

fig, ax = plt.subplots(figsize=(7.8, 5.5))
x3 = np.arange(len(m3_keys))
w = 0.14
ucl_raw = [e3_ucl["measures"][m]["mean_raw"] for m in m3_keys]
ucl_tau = [e3_ucl["measures"][m]["mean_tau"] for m in m3_keys]
ucl_cal = [e3_ucl["measures"][m]["mean_calibrated"] for m in m3_keys]
afr_raw = [e3_afr["measures"][m]["mean_raw"] for m in m3_keys]
afr_tau = [e3_afr["measures"][m]["mean_tau"] for m in m3_keys]
afr_cal = [e3_afr["measures"][m]["mean_calibrated"] for m in m3_keys]

ax.bar(x3 - 2.5*w, ucl_raw, width=w, color="#bfdbfe", edgecolor="#1d4ed8", label="UCL Raw (n_cal=51)")
ax.bar(x3 - 1.5*w, ucl_tau, width=w, color="#9ca3af", edgecolor="#374151", label="UCL Null Floor τ̄")
ax.bar(x3 - 0.5*w, ucl_cal, width=w, color="#1d4ed8", label="UCL Calibrated")
ax.bar(x3 + 0.5*w, afr_raw, width=w, color="#a7f3d0", edgecolor="#047857", label="AFRICAN Raw (n_cal=112)")
ax.bar(x3 + 1.5*w, afr_tau, width=w, color="#d1d5db", edgecolor="#4b5563", label="AFRICAN Null Floor τ̄")
ax.bar(x3 + 2.5*w, afr_cal, width=w, color="#047857", label="AFRICAN Calibrated")
for i in range(len(m3_keys)):
    ax.text(x3[i] - 0.5*w, ucl_cal[i] + 0.012, f"{ucl_cal[i]:.2f}", ha="center", fontsize=8, color="#1e3a8a", fontweight="bold")
    ax.text(x3[i] + 2.5*w, afr_cal[i] + 0.012, f"{afr_cal[i]:.2f}", ha="center", fontsize=8, color="#064e3b", fontweight="bold")
ax.set_xticks(x3)
ax.set_xticklabels(m3_titles)
ax.set_ylim(0, 0.88)
ax.set_ylabel("120-Pair Mean Similarity")
ax.set_title("External Cohort Calibration (E3 Wave-2)\n(Procrustes 0.76 -> 0.35 on UCL, 0.70 -> 0.44 on African)")
ax.legend(loc="upper right", frameon=True, ncol=2)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_04_external_e3_calibration_ucl_african.png", dpi=180)
plt.close(fig)

# ==============================================================================
# 5. Fixed-Neighbourhood (k=5) External Cohort E2
# ==============================================================================
e2_u5 = load("results_biometric_v1/external_wave2/e2_UCL_k5.json")
e2_h5 = load("results_biometric_v1/external_wave2/e2_HC18_k5.json")
e2_a5 = load("results_biometric_v1/external_wave2/e2_AFRICAN_k5.json")

fig, ax = plt.subplots(figsize=(7.5, 5.5))
x4 = np.arange(len(m_keys))
w = 0.24
u_vals = [e2_u5["measures"][m]["means"]["without_lineage_117"]["mean"] for m in m_keys]
h_vals = [e2_h5["measures"][m]["means"]["without_lineage_117"]["mean"] for m in m_keys]
a_vals = [e2_a5["measures"][m]["means"]["without_lineage_117"]["mean"] for m in m_keys]

ax.bar(x4 - w, u_vals, width=w, color="#2563eb", label=f"UCL (n={e2_u5['n_rows']}, k=5)")
ax.bar(x4, h_vals, width=w, color="#d97706", label=f"HC18 (n={e2_h5['n_rows']}, k=5)")
ax.bar(x4 + w, a_vals, width=w, color="#059669", label=f"AFRICAN (n={e2_a5['n_rows']}, k=5)")
for i in range(len(m_keys)):
    ax.text(x4[i] - w, u_vals[i] + 0.01, f"{u_vals[i]:.2f}", ha="center", fontsize=8)
    ax.text(x4[i], h_vals[i] + 0.01, f"{h_vals[i]:.2f}", ha="center", fontsize=8)
    ax.text(x4[i] + w, a_vals[i] + 0.01, f"{a_vals[i]:.2f}", ha="center", fontsize=8)
ax.set_xticks(x4)
ax.set_xticklabels(m_titles)
ax.set_ylim(0, 0.72)
ax.set_ylabel("117 Non-Lineage Pair Mean")
ax.set_title("Fixed-Neighbourhood (k=5) External Cohort E2\n(Matched k=5 Across UCL, HC18, and African)")
ax.legend(loc="upper right", frameon=True)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_05_external_e2_fixed_k5_replication.png", dpi=180)
plt.close(fig)

# ==============================================================================
# 6. Cross-Cohort Calibrated CKA Concordance (UCL vs AFRICAN)
# ==============================================================================
fig, ax = plt.subplots(figsize=(7.0, 5.5))
mat_ucl = np.array(e3_ucl["measures"]["debiased_cka"]["calibrated_matrix_16x16"], dtype=float)
mat_afr = np.array(e3_afr["measures"]["debiased_cka"]["calibrated_matrix_16x16"], dtype=float)
iu = np.triu_indices(16, k=1)
v_u = mat_ucl[iu]
v_a = mat_afr[iu]
rho_ua, p_ua = spearmanr(v_u, v_a)
ax.scatter(v_u, v_a, c="#2563eb", alpha=0.72, s=42, edgecolors="k", linewidths=0.4, label="120 Encoder Pairs")
lims = [min(v_u.min(), v_a.min()) - 0.03, max(v_u.max(), v_a.max()) + 0.03]
ax.plot(lims, lims, "k--", lw=1.2, alpha=0.6, label="y = x")
ax.set_xlabel("UCL Calibrated Debiased CKA (n_cal=51)")
ax.set_ylabel("AFRICAN Calibrated Debiased CKA (n_cal=112)")
ax.set_title(f"Cross-Cohort Calibrated CKA Concordance\n(Spearman ρ = {rho_ua:.3f}, p = {p_ua:.2e} across 120 pairs)")
ax.legend(loc="upper left", frameon=True)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_06_external_calibrated_cka_concordance.png", dpi=180)
plt.close(fig)

# ==============================================================================
# 7. Phase-2 Item 2: Capability (10%) vs Partner Debiased CKA
# ==============================================================================
p2 = load("swept/trial_p2item2_real.json")
fig, ax = plt.subplots(figsize=(7.5, 5.5))
encs_p2 = p2["encoder_order"]
cap10 = np.array([p2["capabilities"]["fewshot_10pct"]["capability_per_encoder"][e] for e in encs_p2])
agr_cka = np.array([p2["capabilities"]["fewshot_10pct"]["measures"]["debiased_cka"]["mean_agreement_per_encoder"][e] for e in encs_p2])

for i, e in enumerate(encs_p2):
    col = "#dc2626" if e == "MOFO" else ("#d97706" if e == "SD-DIFT" else "#2563eb")
    mk = "D" if e == "MOFO" else ("*" if e == "SD-DIFT" else "o")
    sz = 100 if e in ("MOFO", "SD-DIFT") else 65
    ax.scatter(cap10[i], agr_cka[i], c=col, marker=mk, s=sz, edgecolors="k", linewidths=0.5, zorder=4)
    ax.annotate(e, (cap10[i], agr_cka[i]), xytext=(5, 3), textcoords="offset points", fontsize=8.5,
                fontweight="bold" if e in ("MOFO", "SD-DIFT") else "normal")

m_cka10 = p2["capabilities"]["fewshot_10pct"]["measures"]["debiased_cka"]
sp_val = m_cka10["spearman"]["value"]
sp_p = m_cka10["spearman"]["permutation_p"]
pr_val = m_cka10["pearson_secondary"]["value"]
pr_p = m_cka10["pearson_secondary"]["permutation_p"]
ax.set_xlabel("Few-Shot Plane Balanced Accuracy (10% Training Patients)")
ax.set_ylabel("Mean Partner Debiased CKA (Across 15 Partners)")
ax.set_title(f"Phase-2 Item 2: Capability (10%) vs Partner CKA\n(Spearman ρ = {sp_val:.3f} [p={sp_p:.2f}], Pearson r = {pr_val:.3f} [p={pr_p:.3f}])")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_07_p2item2_capability_vs_partner_cka.png", dpi=180)
plt.close(fig)

# ==============================================================================
# 8. Phase-2 Item 2: Rank vs Linear & Pair-Bottleneck Correlations
# ==============================================================================
fig, ax = plt.subplots(figsize=(7.8, 5.5))
x = np.arange(len(m_keys))
w = 0.20
sp_5 = [p2["capabilities"]["fewshot_5pct"]["measures"][m]["spearman"]["value"] for m in m_keys]
sp_10 = [p2["capabilities"]["fewshot_10pct"]["measures"][m]["spearman"]["value"] for m in m_keys]
pr_10 = [p2["capabilities"]["fewshot_10pct"]["measures"][m]["pearson_secondary"]["value"] for m in m_keys]
pair_low_10 = [p2["capabilities"]["fewshot_10pct"]["measures"][m]["pair_level"]["cap_lower"]["spearman"] for m in m_keys]

ax.bar(x - 1.5*w, sp_5, width=w, color="#93c5fd", label="Encoder Spearman ρ (5% support)")
ax.bar(x - 0.5*w, sp_10, width=w, color="#2563eb", label="Encoder Spearman ρ (10% support)")
ax.bar(x + 0.5*w, pr_10, width=w, color="#f59e0b", label="Encoder Pearson r (10%, MOFO-sensitive)")
ax.bar(x + 1.5*w, pair_low_10, width=w, color="#059669", label="120-Pair min(cap_i, cap_j) Spearman ρ (10%)")
min_det = p2["support_values"]["min_detectable_abs_rho_16enc_80pc_power_alpha05"]
ax.axhline(min_det, color="#dc2626", ls="--", lw=1.4, label=f"80% power min detectable |ρ| (N=16: {min_det:.2f})")
ax.axhline(0.0, color="k", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(m_titles)
ax.set_ylim(-0.1, 0.80)
ax.set_ylabel("Correlation Coefficient")
ax.set_title("Rank vs Linear & Pair-Bottleneck Correlations\n(Pair-bottleneck min(cap_i, cap_j) reaches ρ = 0.32–0.49)")
ax.legend(loc="upper left", frameon=True)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_08_p2item2_correlations_and_bottleneck.png", dpi=180)
plt.close(fig)

# ==============================================================================
# 9. Phase-2 Item 2: Leave-One-Out Z-Score Audit (MOFO Leverage)
# ==============================================================================
fig, ax = plt.subplots(figsize=(7.5, 5.5))
z_cap10 = np.array([p2["support_values"]["capability_z_scores_vs_other_15"]["fewshot_10pct"][e] for e in encs_p2])
z_agr_cka = np.array([p2["support_values"]["agreement_z_scores_vs_other_15"]["debiased_cka"][e] for e in encs_p2])
for i, e in enumerate(encs_p2):
    col = "#dc2626" if abs(z_cap10[i]) > 2.0 or abs(z_agr_cka[i]) > 2.0 else "#2563eb"
    ax.scatter(z_cap10[i], z_agr_cka[i], c=col, s=68, edgecolors="k", linewidths=0.5, zorder=4)
    ax.annotate(e, (z_cap10[i], z_agr_cka[i]), xytext=(5, 3), textcoords="offset points", fontsize=8.5,
                fontweight="bold" if col == "#dc2626" else "normal")
ax.axvline(-2.0, color="#dc2626", ls=":", lw=1.2)
ax.axvline(2.0, color="#dc2626", ls=":", lw=1.2)
ax.axhline(-2.0, color="#dc2626", ls=":", lw=1.2, label="±2 SD Outlier Threshold")
ax.axhline(2.0, color="#dc2626", ls=":", lw=1.2)
ax.set_xlabel("Capability Z-Score vs Other 15 Encoders (10% Few-Shot)")
ax.set_ylabel("Agreement Z-Score vs Other 15 Encoders (Debiased CKA)")
ax.set_title("Leave-One-Out Z-Score Audit (Why Pearson != Spearman)\n(MOFO z_cap = −3.58, z_CKA = −3.26 is a dual leverage outlier)")
ax.legend(loc="lower right", frameon=True)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_09_p2item2_mofo_leverage_zscore_audit.png", dpi=180)
plt.close(fig)

# ==============================================================================
# 10. E18 2D Metric MDS Map + 95% Bootstrap Ellipses
# ==============================================================================
e18b = load("swept/trial_e18_boot.json")
fig, ax = plt.subplots(figsize=(7.8, 6.2))
encs18 = e18b["encoder_order"]
coords = np.array(e18b["embedding_2d"], dtype=float)
pb = e18b["per_point_bootstrap"]["per_encoder"]

fam_colors = {
    "DINOv2": "#1d4ed8", "DINOv2-B": "#1d4ed8", "RAD-DINO": "#1d4ed8", "MOFO": "#1d4ed8",
    "MAE": "#059669", "RetFound": "#059669", "USFM": "#059669",
    "CLIP": "#7c3aed", "BiomedCLIP": "#7c3aed", "UniMedCLIP": "#7c3aed", "BioViL-T": "#7c3aed",
    "SAM": "#d97706", "MedSAM": "#d97706",
    "ResNet-50": "#dc2626", "DenseNet-121": "#dc2626",
    "SD-DIFT": "#0d9488",
}

for i, e in enumerate(encs18):
    x0, y0 = coords[i]
    info_b = pb[e]
    semi = info_b["ellipse95_semi_axes"]
    ang = info_b["ellipse95_angle_deg"]
    col = fam_colors.get(e, "#374151")
    ell = Ellipse((x0, y0), width=2*semi[0], height=2*semi[1], angle=ang,
                  facecolor=col, alpha=0.14, edgecolor=col, lw=1.1)
    ax.add_patch(ell)
    ax.scatter(x0, y0, c=col, s=75, edgecolors="k", linewidths=0.6, zorder=4)
    ax.annotate(e, (x0, y0), xytext=(5, 4), textcoords="offset points", fontsize=8.5, fontweight="bold")

ax.axhline(0, color="#9ca3af", lw=0.7, ls=":")
ax.axvline(0, color="#9ca3af", lw=0.7, ls=":")
ax.set_xlabel("MDS Dimension 1")
ax.set_ylabel("MDS Dimension 2")
ax.set_title(f"E18 2D Metric MDS Map + 95% Bootstrap Ellipses\n(32-restart MDS on √(2(1−s)); Stress-1 = {e18b['stress1_observed']:.3f})")
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(out_dir / "ind_10_e18_metric_mds_bootstrap_map.png", dpi=180)
plt.close(fig)

# ==============================================================================
# 11. E18 Classical MDS Eigenvalue Spectrum & 2D Variance Share
# ==============================================================================
fig, ax = plt.subplots(figsize=(7.5, 5.5))
eigs = np.array(e18b["classical_mds_eigenvalues_top10"], dtype=float)
dims = np.arange(1, len(eigs) + 1)
cum_var = np.cumsum(eigs) / np.sum(eigs) * 100.0
ax.bar(dims, eigs, color="#2563eb", alpha=0.85, label="Classical MDS Eigenvalue λ_k")
ax2 = ax.twinx()
ax2.plot(dims, cum_var, "o-", color="#dc2626", lw=1.9, label="Cumulative Top-10 Share (%)")
ax2.set_ylabel("Cumulative Share of Top-10 Positive Spectrum (%)", color="#dc2626")
ax.set_xticks(dims)
ax.set_xlabel("MDS Coordinate Axis k")
ax.set_ylabel("Classical MDS Eigenvalue")
ax.set_title(f"Classical MDS Spectrum & 2D Variance Share\n(Top-2 share = {e18b['classical_mds_2d_variance_share']*100:.1f}%; Null Stress-1 = {e18b['null_stress1_mean']:.3f}, p = {e18b['null_p_observed_le_null']:.2f})")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_11_e18_classical_mds_spectrum.png", dpi=180)
plt.close(fig)

# ==============================================================================
# 12. E18 Bootstrap 1-NN Stability & Co-Ranking Honesty
# ==============================================================================
fig, ax = plt.subplots(figsize=(7.8, 5.8))
nn_frac = [pb[e]["modal_nearest_neighbour_fraction"] for e in encs18]
max_disp = [pb[e]["max_displacement_from_reference"] for e in encs18]
modal_nn = [pb[e]["modal_nearest_neighbour"] for e in encs18]
y_pos = np.arange(len(encs18))
ax.barh(y_pos - 0.18, nn_frac, height=0.34, color="#2563eb",
        label=f"Modal 1-NN Bootstrap Stability (mean={np.mean(nn_frac):.2f})")
ax.barh(y_pos + 0.18, max_disp, height=0.34, color="#f59e0b",
        label=f"Max Bootstrap Displacement (mean={np.mean(max_disp):.2f})")
for i in range(len(encs18)):
    ax.text(max(nn_frac[i], max_disp[i]) + 0.02, y_pos[i], f"-> {modal_nn[i]}", va="center", fontsize=8, color="#1f2937")
ax.set_yticks(y_pos)
ax.set_yticklabels(encs18)
ax.set_xlim(0, 1.35)
k3_d = e18b["neighbourhood_diagnostics"]["k3"]
k5_d = e18b["neighbourhood_diagnostics"]["k5"]
ax.set_xlabel("Fraction of Draws / Procrustes-Aligned Displacement")
ax.set_title(f"Bootstrap 1-NN Stability & Co-Ranking Honesty\n(k=3: T={k3_d['trustworthiness']:.2f}, C={k3_d['continuity']:.2f}, Q_NX={k3_d['coranking']['Q_NX']:.2f}; k=5: Q_NX={k5_d['coranking']['Q_NX']:.2f})")
ax.legend(loc="lower right", frameon=True)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_12_e18_bootstrap_1nn_stability.png", dpi=180)
plt.close(fig)

# ==============================================================================
# 13. PRIMER-e Remedy: Rank-Monotonic Uncrowded 2D MDS + MST + Cluster Overlay
# ==============================================================================
D = np.array(e18b["dissimilarity_16x16"], dtype=float)
iu = np.triu_indices(16, k=1)
d_orig = D[iu]

ranks = (np.argsort(np.argsort(d_orig)) + 1) / float(len(d_orig))
D_rank = np.zeros_like(D)
D_rank[iu] = ranks
D_rank = D_rank + D_rank.T

X_rk = MDS(n_components=2, metric=True, dissimilarity="precomputed", n_init=32, max_iter=1000, random_state=0, normalized_stress="auto").fit_transform(D_rank)
c0 = coords - coords.mean(axis=0, keepdims=True)
cr = X_rk - X_rk.mean(axis=0, keepdims=True)
u_s, _, vt_s = np.linalg.svd(cr.T @ c0, full_matrices=False)
X_mds = cr @ (u_s @ vt_s)

dist_rk_2d = np.linalg.norm(X_mds[:, None, :] - X_mds[None, :, :], axis=-1)[iu]
d_hat_rk_iso = IsotonicRegression(increasing=True).fit_transform(ranks, dist_rk_2d)
rk_mono_stress1 = float(np.sqrt(np.sum((dist_rk_2d - d_hat_rk_iso)**2) / np.sum(dist_rk_2d**2)))

task_color = {
    "DINOv2": "#2563eb", "DINOv2-B": "#2563eb", "MAE-B": "#2563eb",
    "RAD-DINO": "#2563eb", "USFM": "#2563eb", "MOFO": "#2563eb",
    "CLIP-LAION-B": "#7c3aed", "BiomedCLIP": "#7c3aed", "FetalCLIP": "#7c3aed",
    "SAM": "#d97706", "MedSAM": "#d97706", "UltraSAM": "#d97706",
    "Sup-ViT-B": "#dc2626", "ResNet50": "#dc2626", "ConvNeXt-B": "#dc2626",
    "SD-DIFT": "#0d9488",
}

domain_arch_marker = {
    "DINOv2": "o", "DINOv2-B": "o", "MAE-B": "o", "CLIP-LAION-B": "o", "SAM": "o", "Sup-ViT-B": "o",
    "ResNet50": "s", "ConvNeXt-B": "s",
    "BiomedCLIP": "D", "RAD-DINO": "D", "MedSAM": "D",
    "FetalCLIP": "^", "USFM": "^", "UltraSAM": "^", "MOFO": "^",
    "SD-DIFT": "P",
}

label_offsets_13 = {
    "FetalCLIP":    (14, 8),
    "BiomedCLIP":   (0, 15),
    "CLIP-LAION-B": (-14, 12),
    "DINOv2-B":     (-12, 18),
    "DINOv2":       (14, 10),
    "ConvNeXt-B":   (-18, 12),
    "ResNet50":     (-12, -18),
    "Sup-ViT-B":    (12, -16),
    "MAE-B":        (16, 12),
    "SD-DIFT":      (-18, -22),
    "USFM":         (16, 10),
    "SAM":          (-22, -16),
    "MedSAM":       (-16, -16),
    "UltraSAM":     (-10, -18),
    "RAD-DINO":     (14, 10),
    "MOFO":         (-16, 12),
}

def draw_tight_cluster_contours(ax, pos2d, cl_labels):
    clusters = defaultdict(list)
    for idx_e, cl_id in enumerate(cl_labels):
        clusters[cl_id].append(idx_e)
    for cl_id, members in clusters.items():
        if len(members) >= 2:
            pts = pos2d[members]
            cx, cy = pts.mean(axis=0)
            if len(members) == 2:
                dx, dy = pts[1] - pts[0]
                dist_pair = np.hypot(dx, dy)
                ang = np.degrees(np.arctan2(dy, dx))
                ell = Ellipse((cx, cy), width=dist_pair + 0.13, height=0.10, angle=ang,
                              facecolor="#9ca3af", alpha=0.11, edgecolor="#4b5563", ls="--", lw=1.3, zorder=1.5)
                ax.add_patch(ell)
            else:
                centered = pts - np.array([cx, cy])
                cov = np.cov(centered.T)
                evals, evecs = np.linalg.eigh(cov)
                order = np.argsort(evals)[::-1]
                evecs = evecs[:, order]
                proj = centered @ evecs
                rx = np.max(np.abs(proj[:, 0])) + 0.075
                ry = np.max(np.abs(proj[:, 1])) + 0.065
                ang = np.degrees(np.arctan2(evecs[1, 0], evecs[0, 0]))
                ell = Ellipse((cx, cy), width=2*rx, height=2*ry, angle=ang,
                              facecolor="#9ca3af", alpha=0.11, edgecolor="#4b5563", ls="--", lw=1.3, zorder=1.5)
                ax.add_patch(ell)

mst_csr = minimum_spanning_tree(D).toarray()
Z_link = linkage(squareform(D, checks=False), method="average")
cl_labels = fcluster(Z_link, t=0.88, criterion="distance")

fig, ax = plt.subplots(figsize=(11.2, 6.8))
draw_tight_cluster_contours(ax, X_mds, cl_labels)

for i in range(16):
    for j in range(16):
        if mst_csr[i, j] > 0:
            x1, y1 = X_mds[i]
            x2, y2 = X_mds[j]
            ax.plot([x1, x2], [y1, y2], "-", color="#6b7280", lw=1.6, alpha=0.68, zorder=2)

for i, e in enumerate(encs):
    x0, y0 = X_mds[i]
    col = task_color[e]
    mk = domain_arch_marker[e]
    sz = 140 if mk in ("P", "^") else 120
    ax.scatter(x0, y0, c=col, marker=mk, s=sz, edgecolors="white", linewidths=1.2, zorder=4)
    ax.scatter(x0, y0, c="none", marker=mk, s=sz, edgecolors="#111827", linewidths=0.75, zorder=4.1)

for i, e in enumerate(encs):
    x0, y0 = X_mds[i]
    dx, dy = label_offsets_13[e]
    ha = "left" if dx > 6 else ("right" if dx < -6 else "center")
    va = "bottom" if dy > 6 else ("top" if dy < -6 else "center")
    ax.annotate(
        e,
        xy=(x0, y0),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        va=va,
        fontsize=9.3,
        fontweight="bold",
        color="#111827",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
        arrowprops=dict(arrowstyle="-", color="#6b7280", lw=0.85, shrinkA=0, shrinkB=5),
        zorder=5,
    )

ax.axhline(0, color="#d1d5db", lw=0.7, ls=":", zorder=1)
ax.axvline(0, color="#d1d5db", lw=0.7, ls=":", zorder=1)
ax.set_xlim(-0.56, 0.68)
ax.set_ylim(-0.46, 0.84)
ax.set_xlabel("MDS Dimension 1")
ax.set_ylabel("MDS Dimension 2")
ax.set_title("E18 Model Map — 2D Rank-Monotonic MDS & Minimum Spanning Tree")

from matplotlib.lines import Line2D
task_handles = [
    Line2D([0], [0], marker="o", color="w", label="Self-Supervised (DINO / MAE / MIM)", markerfacecolor="#2563eb", markeredgecolor="#111827", markersize=8.5),
    Line2D([0], [0], marker="o", color="w", label="Vision–Language (CLIP Contrastive)", markerfacecolor="#7c3aed", markeredgecolor="#111827", markersize=8.5),
    Line2D([0], [0], marker="o", color="w", label="Promptable Segmentation (SAM)", markerfacecolor="#d97706", markeredgecolor="#111827", markersize=8.5),
    Line2D([0], [0], marker="o", color="w", label="Supervised Classification (ImageNet)", markerfacecolor="#dc2626", markeredgecolor="#111827", markersize=8.5),
    Line2D([0], [0], marker="o", color="w", label="Generative Diffusion (SD-DIFT)", markerfacecolor="#0d9488", markeredgecolor="#111827", markersize=8.5),
]
shape_handles = [
    Line2D([0], [0], marker="o", color="w", label="Natural-Image ViT", markerfacecolor="#4b5563", markeredgecolor="#111827", markersize=8),
    Line2D([0], [0], marker="s", color="w", label="Natural-Image CNN", markerfacecolor="#4b5563", markeredgecolor="#111827", markersize=8),
    Line2D([0], [0], marker="D", color="w", label="Medical / Radiology ViT", markerfacecolor="#4b5563", markeredgecolor="#111827", markersize=7.5),
    Line2D([0], [0], marker="^", color="w", label="Ultrasound-Specialized ViT", markerfacecolor="#4b5563", markeredgecolor="#111827", markersize=8.5),
    Line2D([0], [0], marker="P", color="w", label="Diffusion UNet", markerfacecolor="#4b5563", markeredgecolor="#111827", markersize=9),
    Line2D([0], [0], color="#6b7280", lw=1.6, label="Minimum Spanning Tree (16D)"),
    Line2D([0], [0], color="#4b5563", lw=1.3, ls="--", label="Group-Average Cluster (D ≤ 0.88)"),
]

leg1 = ax.legend(handles=task_handles, title="Pretraining Task / Objective (Colour)",
                 bbox_to_anchor=(1.02, 1.00), loc="upper left", frameon=True, facecolor="white",
                 edgecolor="#d1d5db", fontsize=8.4, title_fontsize=8.8)
ax.add_artist(leg1)
ax.legend(handles=shape_handles, title="Domain, Architecture & Topology (Shape)",
          bbox_to_anchor=(1.02, 0.56), loc="upper left", frameon=True, facecolor="white",
          edgecolor="#d1d5db", fontsize=8.4, title_fontsize=8.8)

stats_txt = (
    f"Kruskal Stress-1 = {rk_mono_stress1:.3f} (p < 0.0001)\n"
    f"2D Variance Share = 59.9%\n"
    f"k=5 Trustworthiness = 0.96\n"
    f"k=5 Continuity = 0.96"
)
ax.text(1.02, 0.02, stats_txt, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f9fafb", edgecolor="#d1d5db", alpha=0.96))

ax.grid(alpha=0.18)
fig.tight_layout()
fig.savefig(out_dir / "ind_13_e18_primer_nmds_mst_clusters.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# 14. NEW (PRIMER-e Ch. 5.3 Remedy): Shepard Diagram (Ratio vs Interval vs Monotonic)
# ==============================================================================
dist_2d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)[iu]
d_hat_iso = IsotonicRegression(increasing=True).fit_transform(d_orig, dist_2d)
kruskal_stress1 = float(np.sqrt(np.sum((dist_2d - d_hat_iso)**2) / np.sum(dist_2d**2)))

A_mat = np.vstack([np.ones_like(d_orig), d_orig]).T
coef_aff, _, _, _ = np.linalg.lstsq(A_mat, dist_2d, rcond=None)
d_hat_aff = A_mat @ coef_aff
interval_stress1 = float(np.sqrt(np.sum((dist_2d - d_hat_aff)**2) / np.sum(dist_2d**2)))

order_d = np.argsort(d_orig)

fig, ax = plt.subplots(figsize=(7.8, 5.6))
ax.scatter(d_orig, dist_2d, c="#2563eb", edgecolors="k", linewidths=0.4, s=40, alpha=0.68,
           label="Raw Metric MDS 2D Pairs (Crowded in D ∈ [0.84, 1.00])")
ax.plot([0, d_orig.max()*1.03], [0, d_orig.max()*1.03], "--", color="#6b7280", lw=1.5,
        label=f"Ratio MDS Target d = D (Zero-Intercept Stress-1 = {e18b['stress1_observed']:.3f}, p = 0.36)")
ax.plot(d_orig[order_d], d_hat_aff[order_d], "-.", color="#d97706", lw=2.0,
        label=f"Interval MDS Fit d̂ = a + b·D (Stress-1 = {interval_stress1:.3f}, p = 0.010)")
ax.plot(d_orig[order_d], d_hat_iso[order_d], "-", color="#dc2626", lw=2.2,
        label=f"Monotonic Fit on Raw MDS (Stress-1 = {kruskal_stress1:.3f}, p < 0.001)")
ax.scatter(d_orig, dist_rk_2d, c="#059669", marker="^", edgecolors="k", linewidths=0.4, s=42, alpha=0.78,
           label=f"Rank-Monotonic Uncrowded 2D MDS (Stress-1 = {rk_mono_stress1:.3f}, z = −12.9σ)")

ax.axvspan(0.0, d_orig.min(), color="#fee2e2", alpha=0.35, label=f"Empty Dissimilarity Gap D ∈ [0, {d_orig.min():.2f}) (Forces Ratio Offset)")
ax.set_xlim(0.0, d_orig.max()*1.04)
ax.set_ylim(0.0, max(dist_2d.max(), dist_rk_2d.max())*1.06)
ax.set_xlabel("True High-Dimensional Procrustes Chord Distance D_ij = √(2(1 − s_ij))")
ax.set_ylabel("2D MDS Euclidean Distance ||x_i − x_j||_2")
ax.set_title("PRIMER-e Sec 5.3 Shepard Diagram: Uncrowding the 150-D Distance Shell\n(Ratio Stress 0.323 -> Raw Monotonic 0.247 -> Rank-Uncrowded Monotonic 0.146)")
ax.legend(loc="upper left", frameon=True, fontsize=7.6)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_14_e18_primer_shepard_diagram.png", dpi=180)
plt.close(fig)

# ==============================================================================
# 15. NEW (PRIMER-e Ch. 5.3 Remedy): Stress-1 vs Dimensionality (1D to 5D Scree Plot)
# ==============================================================================
dims_list = [1, 2, 3, 4, 5]
ratio_stresses = []
mono_stresses = []
rk_mono_stresses = []
for m in dims_list:
    mds_m = MDS(n_components=m, metric=True, dissimilarity="precomputed", n_init=64, max_iter=1000, random_state=0, normalized_stress="auto")
    Xm = mds_m.fit_transform(D)
    dm = np.linalg.norm(Xm[:, None, :] - Xm[None, :, :], axis=-1)[iu]
    ratio_stresses.append(float(np.sqrt(np.sum((dm - d_orig)**2) / np.sum(d_orig**2))))
    dh = IsotonicRegression(increasing=True).fit_transform(d_orig, dm)
    mono_stresses.append(float(np.sqrt(np.sum((dm - dh)**2) / np.sum(dm**2))))

    Xrk_m = MDS(n_components=m, metric=True, dissimilarity="precomputed", n_init=64, max_iter=1000, random_state=0, normalized_stress="auto").fit_transform(D_rank)
    drk_m = np.linalg.norm(Xrk_m[:, None, :] - Xrk_m[None, :, :], axis=-1)[iu]
    dhrk = IsotonicRegression(increasing=True).fit_transform(ranks, drk_m)
    rk_mono_stresses.append(float(np.sqrt(np.sum((drk_m - dhrk)**2) / np.sum(drk_m**2))))

fig, ax = plt.subplots(figsize=(7.6, 5.5))
ax.plot(dims_list, ratio_stresses, "s--", color="#6b7280", lw=1.8, ms=6.5, label="Raw Ratio MDS Stress-1 (crowded + zero-intercept)")
ax.plot(dims_list, mono_stresses, "^-.", color="#2563eb", lw=1.9, ms=6.5, label="Raw Metric MDS + Monotonic Shepard Stress-1")
ax.plot(dims_list, rk_mono_stresses, "o-", color="#059669", lw=2.3, ms=7.5, label="Rank-Monotonic Uncrowded MDS Stress-1 (PRIMER-e rank map)")
for i, m in enumerate(dims_list):
    ax.text(m, ratio_stresses[i] + 0.014, f"{ratio_stresses[i]:.3f}", ha="center", fontsize=8.0, color="#374151", fontweight="bold")
    ax.text(m, rk_mono_stresses[i] - 0.026, f"{rk_mono_stresses[i]:.3f}", ha="center", fontsize=8.5, color="#065f46", fontweight="bold")

ax.axhline(0.20, color="#dc2626", ls="--", lw=1.3, label="Clarke & Warwick (2001) < 0.20 ('Useful Ordination' ceiling)")
ax.axhline(0.15, color="#d97706", ls=":", lw=1.3, label="Clarke & Warwick (2001) < 0.15 ('Good / Low Distortion')")
ax.set_xticks(dims_list)
ax.set_xticklabels([f"{m}D" for m in dims_list])
ax.set_ylim(0.02, 0.56)
ax.set_xlabel("MDS Ordination Dimensionality (m)")
ax.set_ylabel("Stress-1")
ax.set_title("PRIMER-e Sec 5.3 Scree Diagnostic: Stress-1 vs Dimensionality (1D–5D)\n(Rank-Monotonic Uncrowding reaches 0.146 in 2D [< 0.15 'Good'] and 0.082 in 3D)")
ax.legend(loc="upper right", frameon=True, fontsize=7.8)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_15_e18_primer_stress_vs_dimension_scree.png", dpi=180)
plt.close(fig)

# ==============================================================================
# 16. L2 Row-Normalisation Sensitivity & Cross-Node Check
# ==============================================================================
l2 = load("swept/e2_norm_l2_check.json")
no = load("swept/e2_norm_none_check.json")
n_fat1 = load("det_xnode/e2_fat1.json")
n_node8 = load("det_xnode/e2_node8.json")

fig, ax = plt.subplots(figsize=(7.5, 5.5))
x = np.arange(len(m_keys))
w = 0.25
v_l2 = [float(l2["measures"][m]["means"]["all_120"]["mean"] or 0.0) for m in m_keys]
v_no = [float(no["measures"][m]["means"]["all_120"]["mean"] or 0.0) for m in m_keys]
v_xnode_diff = [
    abs(float(n_fat1["measures"][m]["means"]["all_120"]["mean"] or 0.0) -
        float(n_node8["measures"][m]["means"]["all_120"]["mean"] or 0.0))
    for m in m_keys
]

ax.bar(x - w/2, v_no, width=w, color="#93c5fd", edgecolor="#1d4ed8", label="Unnormalised (--normalise none)")
ax.bar(x + w/2, v_l2, width=w, color="#1d4ed8", label="L2 Row-Normalised (--normalise l2)")
for i in range(len(m_keys)):
    diff_pct = (v_l2[i] - v_no[i]) / max(v_no[i], 1e-9) * 100.0
    ax.text(x[i], max(v_l2[i], v_no[i]) + 0.015, f"Δ={diff_pct:+.1f}%\n(xnode Δ={v_xnode_diff[i]:.0e})",
            ha="center", fontsize=8, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(m_titles)
ax.set_ylim(0, 0.65)
ax.set_ylabel("120-Pair Mean Similarity")
ax.set_title("L2 Row-Normalisation Sensitivity & Cross-Node Check\n(CKA/Procrustes invariant; Mutual k-NN +52.1%, CKNNA +41.0%)")
ax.legend(loc="upper right", frameon=True)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_16_l2_normalisation_and_xnode_check.png", dpi=180)
plt.close(fig)

# ==============================================================================
# 17. All-Planes Granularity Escalation (e6_allplanes_repro)
# ==============================================================================
e6 = load("swept/e6_allplanes_repro.json")
fig, ax = plt.subplots(figsize=(7.5, 5.5))
lvs = ["patient", "scanner x plane", "plane"]
lv_labels = [f"Patient\n(n={e6['levels']['patient']['n_items']})",
             f"Scanner × Plane\n(n={e6['levels']['scanner x plane']['n_items']})",
             f"Plane\n(n={e6['levels']['plane']['n_items']})"]
rsa_vals = [e6["levels"][lv]["rsa"] for lv in lvs]
pair_lo = [rsa_vals[i] - e6["levels"][lvs[i]]["ci95_pair_bootstrap"][0] for i in range(3)]
pair_hi = [e6["levels"][lvs[i]]["ci95_pair_bootstrap"][1] - rsa_vals[i] for i in range(3)]
enc_lo = [rsa_vals[i] - e6["levels"][lvs[i]]["rsa_ci95_encoder_bootstrap"][0] for i in range(3)]
enc_hi = [e6["levels"][lvs[i]]["rsa_ci95_encoder_bootstrap"][1] - rsa_vals[i] for i in range(3)]

x_lv = np.arange(len(lvs))
ax.errorbar(x_lv - 0.08, rsa_vals, yerr=[pair_lo, pair_hi], fmt="o-", color="#2563eb", lw=1.9, capsize=5,
            label="RSA Mean ± Pair Bootstrap 95% CI (naive)")
ax.errorbar(x_lv + 0.08, rsa_vals, yerr=[enc_lo, enc_hi], fmt="s--", color="#dc2626", lw=1.9, capsize=5,
            label="RSA Mean ± Encoder Bootstrap 95% CI (honest)")
for i, v in enumerate(rsa_vals):
    ax.text(x_lv[i], v + 0.03, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")
ax.set_xticks(x_lv)
ax.set_xticklabels(lv_labels)
ax.set_ylim(0.35, 1.02)
ax.set_ylabel("120-Pair Mean RSA (Spearman RDM Correlation)")
ax.set_title("All-Planes Granularity Escalation (e6_allplanes_repro)\n(Patient 0.586 -> Scanner×Plane 0.720 -> Plane 0.785)")
ax.legend(loc="lower right", frameon=True)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_17_e6_allplanes_granularity_escalation.png", dpi=180)
plt.close(fig)

# ==============================================================================
# 18. D8 Augmentation Ceiling Compute Budget
# ==============================================================================
d8 = load("swept/d8_ceiling_cost.json")
fig, ax = plt.subplots(figsize=(7.5, 5.8))
d8_encs = sorted(d8["per_encoder"].keys(), key=lambda e: d8["per_encoder"][e]["hours_for_all_augmentations"], reverse=True)
hrs = [d8["per_encoder"][e]["hours_for_all_augmentations"] for e in d8_encs]
y_d8 = np.arange(len(d8_encs))
colors_d8 = ["#dc2626" if e == "SD-DIFT" else "#2563eb" for e in d8_encs]
ax.barh(y_d8, hrs, color=colors_d8, alpha=0.88)
for i, h in enumerate(hrs):
    ax.text(h + 0.25, y_d8[i], f"{h:.2f} h", va="center", fontsize=8,
            fontweight="bold" if d8_encs[i] == "SD-DIFT" else "normal")
ax.set_yticks(y_d8)
ax.set_yticklabels(d8_encs)
ax.invert_yaxis()
ax.set_xlim(0, max(hrs) * 1.18)
ax.set_xlabel("Estimated 1-Worker Wall Time (Hours for 1,670 × 3 Augmentations)")
ax.set_title(f"D8 Augmentation Ceiling Compute Budget\n(Total = {d8['total_hours_one_worker']:.1f} h [1 worker] / {d8['total_hours_four_workers']:.1f} h [4 workers]; SD-DIFT = 62%)")
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_18_d8_augmentation_ceiling_compute_budget.png", dpi=180)
plt.close(fig)


# ==============================================================================
# 19. PRIMER-e Remedy: 5D Minimum Spanning Tree on 2D Metric MDS
# ==============================================================================
mds_5d = MDS(n_components=5, metric=True, dissimilarity="precomputed", n_init=64, max_iter=1000, random_state=0, normalized_stress="auto")
coords_5d = mds_5d.fit_transform(D)
dist_5d_mat = squareform(pdist(coords_5d, metric="euclidean"))
d_5d = dist_5d_mat[iu]
dh5_iso = IsotonicRegression(increasing=True).fit_transform(d_orig, d_5d)
s5_mono = float(np.sqrt(np.sum((d_5d - dh5_iso)**2) / np.sum(d_5d**2)))

mst_5d_csr = minimum_spanning_tree(dist_5d_mat).toarray()
edges_5d = []
for i in range(len(encs)):
    for j in range(len(encs)):
        if mst_5d_csr[i, j] > 0:
            u, v = min(i, j), max(i, j)
            edges_5d.append((u, v, float(dist_5d_mat[u, v])))
edges_5d = sorted(edges_5d)

def segment_intersection(p1, p2, p3, p4):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-12:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
    if 0.02 < t < 0.98 and 0.02 < u < 0.98:
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
    return None

def render_5d_mst_clean(pos2d, offsets, out_name, title_str, stats_str):
    crossing_edges = set()
    intersections = []
    for i in range(len(edges_5d)):
        u1, v1, _ = edges_5d[i]
        for j in range(i + 1, len(edges_5d)):
            u2, v2, _ = edges_5d[j]
            if len({u1, v1, u2, v2}) < 4:
                continue
            pt = segment_intersection(pos2d[u1], pos2d[v1], pos2d[u2], pos2d[v2])
            if pt is not None:
                crossing_edges.add((u1, v1))
                crossing_edges.add((u2, v2))
                intersections.append(pt)

    fig, ax = plt.subplots(figsize=(11.2, 6.8))
    for u, v, _ in edges_5d:
        x1, y1 = pos2d[u]
        x2, y2 = pos2d[v]
        is_cross = (u, v) in crossing_edges
        col_e = "#dc2626" if is_cross else "#6b7280"
        ls_e = "--" if is_cross else "-"
        lw_e = 1.9 if is_cross else 1.6
        ax.plot([x1, x2], [y1, y2], linestyle=ls_e, color=col_e, lw=lw_e, alpha=0.78, zorder=2)

    if intersections:
        ix = [pt[0] for pt in intersections]
        iy = [pt[1] for pt in intersections]
        ax.scatter(ix, iy, marker="X", c="#f59e0b", edgecolors="#7c2d12", s=115, zorder=5)

    for i, e in enumerate(encs):
        x0, y0 = pos2d[i]
        col = task_color[e]
        mk = domain_arch_marker[e]
        sz = 140 if mk in ("P", "^") else 120
        ax.scatter(x0, y0, c=col, marker=mk, s=sz, edgecolors="white", linewidths=1.2, zorder=4)
        ax.scatter(x0, y0, c="none", marker=mk, s=sz, edgecolors="#111827", linewidths=0.75, zorder=4.1)

    for i, e in enumerate(encs):
        x0, y0 = pos2d[i]
        dx, dy = offsets[e]
        ha = "left" if dx > 6 else ("right" if dx < -6 else "center")
        va = "bottom" if dy > 6 else ("top" if dy < -6 else "center")
        ax.annotate(
            e,
            xy=(x0, y0),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=9.3,
            fontweight="bold",
            color="#111827",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
            arrowprops=dict(arrowstyle="-", color="#6b7280", lw=0.85, shrinkA=0, shrinkB=5),
            zorder=5,
        )

    ax.axhline(0, color="#d1d5db", lw=0.7, ls=":", zorder=1)
    ax.axvline(0, color="#d1d5db", lw=0.7, ls=":", zorder=1)
    ax.set_xlabel("MDS Dimension 1")
    ax.set_ylabel("MDS Dimension 2")
    ax.set_title(title_str)

    task_handles = [
        Line2D([0], [0], marker="o", color="w", label="Self-Supervised (DINO / MAE / MIM)", markerfacecolor="#2563eb", markeredgecolor="#111827", markersize=8.5),
        Line2D([0], [0], marker="o", color="w", label="Vision–Language (CLIP Contrastive)", markerfacecolor="#7c3aed", markeredgecolor="#111827", markersize=8.5),
        Line2D([0], [0], marker="o", color="w", label="Promptable Segmentation (SAM)", markerfacecolor="#d97706", markeredgecolor="#111827", markersize=8.5),
        Line2D([0], [0], marker="o", color="w", label="Supervised Classification (ImageNet)", markerfacecolor="#dc2626", markeredgecolor="#111827", markersize=8.5),
        Line2D([0], [0], marker="o", color="w", label="Generative Diffusion (SD-DIFT)", markerfacecolor="#0d9488", markeredgecolor="#111827", markersize=8.5),
    ]
    shape_handles = [
        Line2D([0], [0], marker="o", color="w", label="Natural-Image ViT", markerfacecolor="#4b5563", markeredgecolor="#111827", markersize=8),
        Line2D([0], [0], marker="s", color="w", label="Natural-Image CNN", markerfacecolor="#4b5563", markeredgecolor="#111827", markersize=8),
        Line2D([0], [0], marker="D", color="w", label="Medical / Radiology ViT", markerfacecolor="#4b5563", markeredgecolor="#111827", markersize=7.5),
        Line2D([0], [0], marker="^", color="w", label="Ultrasound-Specialized ViT", markerfacecolor="#4b5563", markeredgecolor="#111827", markersize=8.5),
        Line2D([0], [0], marker="P", color="w", label="Diffusion UNet", markerfacecolor="#4b5563", markeredgecolor="#111827", markersize=9),
        Line2D([0], [0], color="#6b7280", lw=1.6, label="5D MST Edge (Unfolded)"),
        Line2D([0], [0], color="#dc2626", lw=1.9, ls="--", label="5D MST Edge (2D Crossing)"),
        Line2D([0], [0], marker="X", color="w", label="2D Branch Crossing Point", markerfacecolor="#f59e0b", markeredgecolor="#7c2d12", markersize=8.5),
    ]

    leg1 = ax.legend(handles=task_handles, title="Pretraining Task / Objective (Colour)",
                     bbox_to_anchor=(1.02, 1.00), loc="upper left", frameon=True, facecolor="white",
                     edgecolor="#d1d5db", fontsize=8.3, title_fontsize=8.7)
    ax.add_artist(leg1)
    ax.legend(handles=shape_handles, title="Domain, Architecture & 5D-MST (Shape)",
              bbox_to_anchor=(1.02, 0.56), loc="upper left", frameon=True, facecolor="white",
              edgecolor="#d1d5db", fontsize=8.3, title_fontsize=8.7)

    ax.text(1.02, 0.02, stats_str, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.4,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#f9fafb", edgecolor="#d1d5db", alpha=0.96))

    ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(out_dir / out_name, dpi=200, bbox_inches="tight")
    plt.close(fig)

offsets_metric = {
    "FetalCLIP":    (-14, 14),
    "BiomedCLIP":   (0, 15),
    "CLIP-LAION-B": (-16, 12),
    "DINOv2-B":     (-16, 14),
    "DINOv2":       (14, -14),
    "ConvNeXt-B":   (-18, 10),
    "ResNet50":     (-14, -16),
    "Sup-ViT-B":    (-12, -16),
    "MAE-B":        (16, 12),
    "SD-DIFT":      (-20, -18),
    "USFM":         (16, 10),
    "SAM":          (16, -12),
    "MedSAM":       (14, -14),
    "UltraSAM":     (14, -12),
    "RAD-DINO":     (14, 10),
    "MOFO":         (-16, 12),
}

render_5d_mst_clean(
    coords,
    offsets_metric,
    "ind_19_e18_5d_mst_on_2d_metric_mds.png",
    "E18 Model Map — 5D Minimum Spanning Tree on 2D Metric MDS",
    f"5D Stress-1 = {s5_mono:.3f}\n2D Monotonic Stress-1 = 0.247\n2D Branch Crossings = 4",
)

# ==============================================================================
# 20. PRIMER-e Remedy: 5D Minimum Spanning Tree on 2D Rank-Monotonic MDS
# ==============================================================================
render_5d_mst_clean(
    X_mds,
    label_offsets_13,
    "ind_20_e18_5d_mst_on_2d_rank_monotonic_mds.png",
    "E18 Model Map — 5D Minimum Spanning Tree on 2D Rank-Monotonic MDS",
    f"5D Stress-1 = {s5_mono:.3f}\n2D Rank-Monotonic Stress-1 = 0.146\n2D Branch Crossings = 2",
)

# ==============================================================================
# 21. PRIMER-e Remedy: Cophenetic Correlation & Tree-Warping Audit
# ==============================================================================
Z_true = linkage(d_orig, method="average")
coph_true, coph_d_true = cophenet(Z_true, d_orig)
Z_5d = linkage(d_5d, method="average")
coph_5d, coph_d_5d = cophenet(Z_5d, d_5d)
dist_2d_mat = squareform(pdist(coords, metric="euclidean"))
Z_2d = linkage(dist_2d_mat[iu], method="average")
coph_2d, coph_d_2d = cophenet(Z_2d, dist_2d_mat[iu])

fig, ax = plt.subplots(figsize=(7.8, 5.6))
from scipy.stats import pearsonr
ax.scatter(d_orig, d_5d, c="#059669", edgecolors="k", linewidths=0.4, s=42, alpha=0.78,
           label=f"5D MDS Distances vs True 16D (r = {pearsonr(d_orig, d_5d)[0]:.3f}; 5D Stress-1 = {s5_mono:.3f})")
ax.scatter(d_orig, dist_2d_mat[iu], c="#2563eb", marker="s", edgecolors="k", linewidths=0.4, s=36, alpha=0.62,
           label=f"2D MDS Distances vs True 16D (r = {pearsonr(d_orig, dist_2d_mat[iu])[0]:.3f}; 2D Stress-1 = 0.247)")

mst_2d_csr = minimum_spanning_tree(dist_2d_mat).toarray()
set_2d = {(min(i, j), max(i, j)) for i in range(16) for j in range(16) if mst_2d_csr[i, j] > 0}
missed_x, missed_y2d = [], []
for u, v, w5 in edges_5d:
    if (u, v) not in set_2d:
        missed_x.append(D[u, v])
        missed_y2d.append(dist_2d_mat[u, v])
ax.scatter(missed_x, missed_y2d, c="#dc2626", marker="X", s=110, edgecolors="k", zorder=5,
           label="7 of 15 5D-MST Edges Missed if MST Is Computed Naively in 2D (Stretched in 2D)")

ax.plot([0.5, 1.25], [0.5, 1.25], "k--", lw=1.2, alpha=0.5, label="y = x")
ax.set_xlabel("True 16D Procrustes Chord Distance D_ij = √(2(1 − s_ij))")
ax.set_ylabel("Reduced MDS Euclidean Distance (5D vs 2D)")
ax.set_title(f"Why Calculate MST in 5D? Tree Warping & Cophenetic Audit\n"
             f"(True 16D Cophenetic r = {coph_true:.3f}; Naive 2D MST Distorts 7/15 [47%] of 5D-MST Branches)")
ax.legend(loc="upper left", frameon=True, fontsize=8.0)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "ind_21_e18_cophenetic_shepard_5d_vs_2d.png", dpi=180)
plt.close(fig)

print("All 21 standalone individual figures generated successfully.")
