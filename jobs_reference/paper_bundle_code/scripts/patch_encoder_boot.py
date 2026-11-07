#!/usr/bin/env python3
"""Switch the calibration interval from patient resampling to resampling the sixteen encoders.

The claim is that ENCODERS agree with each other, so the resampling unit is the encoder. Two
consequences follow, and the second is why this also unblocks the external cohorts.

1. It is free. The patient bootstrap recomputed `matrices(selected)` per replicate -- sixteen
   n x n k-NN mask sets and 120 SVDs -- so 200 replicates at 12,058 was hours and the rate was
   not knowable in advance. Resampling encoders reads the ALREADY COMPUTED 16 x 16 matrices, so
   2,000 replicates cost less than one former replicate.
2. It does not degrade on a small cohort. UCL has 51 patients, where a patient bootstrap is wide
   to the point of uselessness; the encoder unit is 16 on every cohort by construction.

**The duplicate-draw correction.** Resampling 16 encoders with replacement draws the same encoder
twice, and the pair of a model with itself sits on the diagonal at similarity 1.0. Including those
would inject perfect agreement that no measurement produced and pull every level mean upward in
proportion to the duplicate rate. Pairs whose two draws resolve to the same original encoder are
therefore dropped, which is the standard correction for bootstrapping the nodes of a similarity
matrix. Pairs between two DISTINCT encoders that happen to be drawn more than once are kept with
their multiplicity, which is what gives the interval its width.

**Honest limitation, recorded here rather than in the caption.** The resampling unit has 16 members,
so the sampling distribution is coarse and percentile intervals from 16 units are known to
under-cover. The interval describes encoder-to-encoder heterogeneity, which is the right target, but
it is not a frame-level or patient-level uncertainty and must not be read as one.

Validated before writing.
"""
import ast, pathlib

path = pathlib.Path('calibration_levels.py')
text = path.read_text()

helper = '''
    def levels_of_resampled(matrix, picked):
        """Level values after resampling ENCODERS with replacement.

        `picked` holds one original encoder index per draw slot. Pairs are taken over draw slots,
        mapped back to original indices, and any pair resolving to the same original encoder is
        DROPPED -- that cell is the diagonal at 1.0, which no measurement produced.
        """
        sam_set, dino_set = set(SAM_FAMILY), set(DINO_PAIR)
        out = {"shared_lineage": [], "shared_lineage_sam_only": [],
               "shared_lineage_dino_only": [], "unrelated": [], "all_panel": []}
        n_draw = len(picked)
        for a in range(n_draw):
            for b in range(a + 1, n_draw):
                i, j = int(picked[a]), int(picked[b])
                if i == j:
                    continue                      # same encoder drawn twice: diagonal, not data
                value = float(matrix[i, j])
                name_i, name_j = order[i], order[j]
                out["all_panel"].append(value)
                in_sam = name_i in sam_set and name_j in sam_set
                in_dino = name_i in dino_set and name_j in dino_set
                if in_sam:
                    out["shared_lineage_sam_only"].append(value)
                if in_dino:
                    out["shared_lineage_dino_only"].append(value)
                if in_sam or in_dino:
                    out["shared_lineage"].append(value)
                else:
                    out["unrelated"].append(value)
        return out

'''

anchor = '    observed_procrustes, observed_knn = matrices(np.arange(len(rows)))'
if text.count(anchor) != 1:
    raise SystemExit("REFUSING: observed-matrix anchor not unique")
cand = text.replace(anchor, helper.lstrip('\n') + anchor)

old_loop = '''    subjects = np.array(sorted(set(patient)))
    index_of = {s: np.flatnonzero(patient == s) for s in subjects}
    rng = np.random.default_rng(args.seed)
    draws = {m: {name: [] for name in observed[m]} for m in observed}
    _t0 = _time.time()
    for replicate in range(args.replicates):
        picked = rng.choice(subjects, len(subjects), replace=True)
        selected = np.concatenate([index_of[s] for s in picked])
        p_matrix, k_matrix = matrices(selected)
        for measure, matrix in (("procrustes", p_matrix), ("mutual_knn", k_matrix)):
            for name, values in levels_of(matrix).items():
                draws[measure][name].append(float(np.nanmean(values)))
        del p_matrix, k_matrix
        # EVERY replicate reports its own cost and a projected finish. The per-replicate cost
        # at this cohort is not known in advance (the mask set scales with n^2), so a rate that
        # only appears after ten replicates can hide an infeasible run for hours.
        done = replicate + 1
        spent = _time.time() - _t0
        print("  %d/%d replicates  %.1f s/replicate  elapsed %.1f min  projected total %.1f min"
              % (done, args.replicates, spent / done, spent / 60.0,
                 (spent / done) * args.replicates / 60.0), flush=True)
        gc.collect()'''
new_loop = '''    subjects = np.array(sorted(set(patient)))
    # ENCODER bootstrap, not patient. The claim is about encoders agreeing with each other, so the
    # encoder is the resampling unit; and because it reads the already-computed 16 x 16 matrices it
    # costs nothing and does not degrade on a cohort with 51 patients.
    rng = np.random.default_rng(args.seed)
    draws = {m: {name: [] for name in observed[m]} for m in observed}
    n_models = len(order)
    _t0 = _time.time()
    dropped_duplicate_pairs = 0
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
             dropped_duplicate_pairs), flush=True)
    gc.collect()'''
if cand.count(old_loop) != 1:
    raise SystemExit("REFUSING: patient-bootstrap loop not found verbatim")
cand = cand.replace(old_loop, new_loop)

cand = cand.replace('"95% CI (patient boot)"', '"95% CI (encoder boot)"')
cand = cand.replace('ap.add_argument("--replicates", type=int, default=200)',
                    'ap.add_argument("--replicates", type=int, default=2000)')
cand = cand.replace('record = {"design": __doc__, "n_replicates": args.replicates,',
                    'record = {"design": __doc__, "n_replicates": args.replicates,\n'
                    '              "interval_unit": "encoder (16 models resampled with '
                    'replacement off the observed 16x16 matrices; pairs resolving to the same '
                    'original encoder dropped as diagonal). NOT a frame- or patient-level '
                    'uncertainty: 16 units give a coarse sampling distribution and percentile '
                    'intervals from 16 units under-cover.",')

ast.parse(cand)
path.write_text(cand)
print("calibration_levels: encoder bootstrap, 2000 replicates default, duplicate draws dropped")
