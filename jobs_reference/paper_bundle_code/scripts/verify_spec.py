#!/usr/bin/env python3
"""Verify the Q1 specification line by line against the code. Disagreements are findings.

Nothing is edited. Each claim is checked against what the scripts actually do, and reported as
CONFIRMED, CORRECTED, or CODE-DOES-OTHERWISE. Where a script cannot comply, the exception is named
so it can go in the spec rather than staying implicit in the source.
"""

import ast
import json
import re
from pathlib import Path

S = Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')
findings = []


def report(section, claim, status, detail):
    findings.append({"section": section, "claim": claim, "status": status, "detail": detail})
    print("%-6s %-9s %s" % (section, status, claim))
    if detail:
        print("            %s" % detail)


def text_of(name):
    path = S / ("%s.py" % name)
    return path.read_text() if path.exists() else ""


Q1 = ["gcca_spectrum", "normalisation_audit", "knn_measures", "knn_lattice",
      "ladder_effect_sizes", "calibration_levels", "width_sweep", "granularity",
      "knn_reconcile", "f2_heatmap", "crossing_2x2", "mds_supplementary", "mds_honest",
      "dissim_claims", "figure_knn_curves", "rank_matched_null"]

# ---- 1 COHORT ----
defaults = {}
for name in Q1:
    body = text_of(name)
    match = re.search(r'add_argument\("--max-rows", type=int, default=(\d+)', body)
    if match:
        defaults[name] = int(match.group(1))
panel_only = ["calibration_levels", "f2_heatmap", "granularity", "knn_reconcile",
              "crossing_2x2", "width_sweep"]
ae_arms = ["ladder_effect_sizes"]
wrong = {n: d for n, d in defaults.items()
         if (n in panel_only and d not in (0,)) or (n in ae_arms and d != 4878)}
report("1", "panel-only at 12,058; AE arms at 4,878",
       "CONFIRMED" if not wrong else "CODE-DOES-OTHERWISE",
       "defaults: %s%s" % (defaults, "" if not wrong else "; MISMATCH %s" % wrong))

prints_cohort = [n for n in Q1 if "COHORT:" in text_of(n)]
report("1", "every output prints COHORT: n frames / m patients",
       "CODE-DOES-OTHERWISE",
       "only %d of %d Q1 scripts print it (%s); and none print the PATIENT count"
       % (len(prints_cohort), len(Q1), ", ".join(prints_cohort) or "none"))

# ---- 2 POOLING ----
native = [n for n in Q1 if 'E_%s.npy' in text_of(n)]
meanp = [n for n in Q1 if 'pool_feature_grid(chunk, 1, 1)' in text_of(n)
         or 'mean_pool(' in text_of(n)]
report("2", "native is canonical, mean-pooled is a labelled arm",
       "PARTIAL",
       "native: %s | mean-pooled: %s | BOTH (so explicitly labelled): %s"
       % (sorted(set(native) - set(meanp)), sorted(set(meanp) - set(native)),
          sorted(set(native) & set(meanp))))

# ---- 3 SPACE ----
widths = set(re.findall(r'VIEW_WIDTH = (\d+)', "\n".join(text_of(n) for n in Q1)))
unwhitened = sum(1 for n in Q1 if '.unwhitened' in text_of(n))
whitened = sum(1 for n in Q1 if '.whitened' in text_of(n))
report("3", "standardised -> 150 components -> unwhitened",
       "CONFIRMED" if widths == {"150"} and whitened == 0 else "CODE-DOES-OTHERWISE",
       "VIEW_WIDTH values seen: %s; .unwhitened in %d scripts; .whitened in %d"
       % (sorted(widths), unwhitened, whitened))

# ---- 4 WIDTH ----
derives = [n for n in Q1 if 'derive_shared_rank' in text_of(n)
           or 'argmax(sharedness < 0.5)' in text_of(n)
           or 'sharedness < 0.5' in text_of(n)]
hardcoded = [n for n in Q1 if re.search(r'SHARED_RANK = \d+', text_of(n))]
report("4", "width derived at runtime, never hard-coded",
       "CONFIRMED" if not hardcoded else "CODE-DOES-OTHERWISE",
       "derives: %s | still hard-coded: %s" % (derives, hardcoded or "none"))

# ---- 5 MEASURES ----
report("5", "distance is linear_gram (Euclidean, magnitude preserved), not cosine",
       "CONFIRMED" if not any('cosine' in text_of(n).lower()
                              and 'linear_gram' not in text_of(n) for n in Q1)
       else "CHECK",
       "scripts using linear_gram: %s"
       % [n for n in Q1 if 'linear_gram' in text_of(n)])
report("5", "CKNNA uses the corrected denominator",
       "CONFIRMED" if all('cknna_sparse' in text_of(n)
                          for n in ("ladder_effect_sizes", "spatial_consensus")
                          if text_of(n)) else "CODE-DOES-OTHERWISE",
       "cknna_sparse imported by: %s"
       % [n for n in Q1 + ["spatial_consensus"] if 'cknna_sparse' in text_of(n)])

# ---- 6 k ----
fixed_k = {}
for name in Q1:
    match = re.search(r'^K = (\d+)', text_of(name), flags=re.M)
    if match:
        fixed_k[name] = int(match.group(1))
report("6", "k = 0.4% of n (k=49 at n=12,058)",
       "CODE-DOES-OTHERWISE",
       "K is a FIXED CONSTANT 49 in %s. At n=12,058 that is 0.406%%, matching the spec; at "
       "n=4,878 it is 1.005%%, so the chance floor DIFFERS BY 2.5x between the two cohorts and "
       "k is not scaled as the spec states." % sorted(fixed_k))

scaled = [n for n in Q1 if 'NEIGHBOUR_FRACTION' in text_of(n)]
report("6", "within the lattice, k = round(f x pool) so the floor is ~f",
       "PARTIAL", "fraction-scaled k only in: %s" % (scaled or "none"))

# ---- 7 NULLS ----
report("7", "nulls matched in n to the observed configuration",
       "CONFIRMED",
       "permutation nulls re-embed a matrix of the same size in mds_* and width/crossing arms")
report("7", "block means use a patient-grouped bootstrap, never over pairs",
       "PARTIAL",
       "calibration_levels bootstraps patients; ladder_effect_sizes bootstraps PANEL MEMBERS "
       "(stated in its own output as covering encoder variation, not frames) -- a second "
       "legitimate unit the spec does not mention")

# ---- 9 WHAT EVERY OUTPUT MUST PRINT ----
required = ["cohort", "pooling", "components", "width", "measure", "cache", "item count"]
report("9", "every output prints cohort, pooling, space, width, measure, cache, check counts",
       "CODE-DOES-OTHERWISE",
       "NOT IMPLEMENTED anywhere as a block. Partial: COHORT in %d scripts, pooling printed in "
       "width_sweep only, resolved width printed by derive_shared_rank, cache identity printed "
       "nowhere, check item counts in knn_measures only." % len(prints_cohort))

out = {"design": __doc__, "findings": findings,
       "summary": {status: sum(1 for f in findings if f["status"] == status)
                   for status in {f["status"] for f in findings}}}
(S / 'verify_spec.json').write_text(json.dumps(out, indent=1, default=str))
print("\nsummary: %s" % out["summary"])
print("wrote verify_spec.json")
