#!/usr/bin/env python3
"""Report the retained pair count per replicate, and its range, for the caption.

The duplicate-draw drop changes the effective denominator from replicate to replicate: a replicate
that happens to draw many duplicates contributes fewer pairs to every level mean. A reader cannot
see that from a reported interval, so the retained count travels with the result -- per replicate
in the log, and as a range in the JSON for the caption.

With 16 draws from 16 encoders the expected number of distinct encoders is 16(1-(15/16)^16) ~ 10.3,
so a typical replicate retains well under the 120 pairs of the observed matrix. That is not a defect
of the estimator, it is what resampling with replacement means; but it must be stated rather than
left for a reader to derive.

Validated before writing.
"""
import ast, pathlib

path = pathlib.Path('calibration_levels.py')
text = path.read_text()

old_ret = '''                else:
                    out["unrelated"].append(value)
        return out'''
new_ret = '''                else:
                    out["unrelated"].append(value)
        return out'''
if text.count(old_ret) != 1:
    raise SystemExit("REFUSING: resampled-levels return not unique")

old = '''    dropped_duplicate_pairs = 0
    for replicate in range(args.replicates):
        picked = rng.integers(0, n_models, n_models)
        dropped_duplicate_pairs += int(sum(
            1 for a in range(n_models) for b in range(a + 1, n_models)
            if picked[a] == picked[b]))
        for measure, matrix in (("procrustes", observed_procrustes),
                                ("mutual_knn", observed_knn)):
            for name, values in levels_of_resampled(matrix, picked).items():
                if name in draws[measure]:
                    draws[measure][name].append(
                        float(np.nanmean(values)) if len(values) else float("nan"))
    spent = _time.time() - _t0
    print("  %d encoder-bootstrap replicates in %.1f s (%.2f ms each); dropped %d "
          "duplicate-draw pairs across all replicates (diagonal, not data)"
          % (args.replicates, spent, 1000.0 * spent / max(1, args.replicates),
             dropped_duplicate_pairs), flush=True)'''
new = '''    dropped_duplicate_pairs = 0
    retained_per_replicate = []
    distinct_per_replicate = []
    total_pairs = n_models * (n_models - 1) // 2
    for replicate in range(args.replicates):
        picked = rng.integers(0, n_models, n_models)
        dropped = int(sum(1 for a in range(n_models) for b in range(a + 1, n_models)
                          if picked[a] == picked[b]))
        dropped_duplicate_pairs += dropped
        # The RETAINED count is the effective denominator of this replicate's level means. It
        # varies with how many duplicates the draw happened to produce, so it is recorded per
        # replicate and reported as a range: an interval alone cannot show a moving denominator.
        retained_per_replicate.append(total_pairs - dropped)
        distinct_per_replicate.append(int(len(set(picked.tolist()))))
        for measure, matrix in (("procrustes", observed_procrustes),
                                ("mutual_knn", observed_knn)):
            for name, values in levels_of_resampled(matrix, picked).items():
                if name in draws[measure]:
                    draws[measure][name].append(
                        float(np.nanmean(values)) if len(values) else float("nan"))
    spent = _time.time() - _t0
    retained = np.asarray(retained_per_replicate, dtype=float)
    distinct = np.asarray(distinct_per_replicate, dtype=float)
    bootstrap_pairs = {
        "pairs_in_observed_matrix": int(total_pairs),
        "retained_pairs_min": int(retained.min()), "retained_pairs_max": int(retained.max()),
        "retained_pairs_mean": float(retained.mean()),
        "retained_pairs_median": float(np.median(retained)),
        "distinct_encoders_min": int(distinct.min()),
        "distinct_encoders_max": int(distinct.max()),
        "distinct_encoders_mean": float(distinct.mean()),
        "dropped_duplicate_pairs_total": int(dropped_duplicate_pairs),
        "caption_note": "Each replicate resamples the 16 encoders with replacement; pairs whose "
                        "two draws are the same encoder are dropped as diagonal (similarity 1.0, "
                        "which no measurement produced). The effective denominator therefore "
                        "varies across replicates and is reported as a range."}
    print("  %d encoder-bootstrap replicates in %.1f s (%.2f ms each)"
          % (args.replicates, spent, 1000.0 * spent / max(1, args.replicates)), flush=True)
    print("  retained pairs per replicate: %d to %d (mean %.1f, median %.1f) of %d in the "
          "observed matrix; distinct encoders %d to %d (mean %.2f); %d duplicate-draw pairs "
          "dropped in total"
          % (retained.min(), retained.max(), retained.mean(), np.median(retained), total_pairs,
             distinct.min(), distinct.max(), distinct.mean(), dropped_duplicate_pairs), flush=True)'''
if text.count(old) != 1:
    raise SystemExit("REFUSING: encoder-bootstrap loop not found verbatim")
cand = text.replace(old, new)

cand = cand.replace('record = {"design": __doc__, "n_replicates": args.replicates,',
                    'record = {"design": __doc__, "n_replicates": args.replicates,\n'
                    '              "encoder_bootstrap_pairs": bootstrap_pairs,')
ast.parse(cand)
path.write_text(cand)
print("calibration_levels: retained pair count per replicate, range reported for the caption")
