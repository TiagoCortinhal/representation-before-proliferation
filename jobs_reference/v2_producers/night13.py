#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""Overnight analyses of the shared directions (Tiago, 13 November 2026, evening).

STATUS: exploratory, specified on 13 November (evening) after local calculations on a disk copy of
the embeddings. No verdicts. Nothing here changes an existing record or verdict.

Subcommands (one record each, written under results_biometric_v2/night13/):
  headtable  per-image table for the FETAL PLANES head images with a recorded pixel size, and image
             statistics for every image of the natural set (inputs to 2, 4 and 5)
  transfer   1. FETAL PLANES shared directions applied unchanged to UCL, African and HC18
  nonshared  2. what the 34 shared, the remaining 116 and all 150 directions decode
  rbfcka     3. CKA with a Gaussian kernel over bandwidths, calibrated, beside mutual k-NN and CKNNA
  content    4. what each of shared directions 1-34 carries
  local      5. records for the local calculations of 13 November

Common settings: FETAL PLANES biometric natural set (frame list FP_BIOMETRIC_natural, 4,632 images,
1,062 patients), cache fp_emb_notext_v2, standardised 150-component unwhitened space (ReleaseSpace,
prescale standardise), shared directions = top-d left singular vectors of the concatenated centred
panel (e26_v2.consensus_basis / e13_inside_share), d = 34, all 16 encoders. Probes: GroupedProbe
(penalty 0.1, as P3) for classes, ridge for continuous targets; patient-grouped 5 folds of P3
(probe_pass.fold_assignment, seed 0). No whitened computation anywhere.
"""
from __future__ import annotations

import argparse, gc, hashlib, io, json, os, socket, subprocess, sys, time, zipfile
from pathlib import Path

import numpy as np

H = Path("/mnt/beegfs/home/tiago.fernandes")
S = H / "jobs_refactor/scratch"
D = H / "PyCharmProjects/data_paper_ISBI"
DS = H / "Dataset"
LSB = DS / "dataset_ultrasound_online/Large-Scale_Fetal_Head_Biometry"
OUT = S / "results_biometric_v2/night13"
PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP", "RAD-DINO",
         "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO", "SD-DIFT")
WIDTH = 150
D_SHARED = 34
STATUS = ("exploratory, specified on 13 November (evening) after local calculations on a disk copy of the "
          "embeddings; no verdicts; does not change any existing record or verdict")
CACHES = {"FETAL_PLANES": D / "fp_emb_notext_v2", "UCL": D / "ucl_emb_notext_v2",
          "AFRICAN": H / "PyCharmProjects/data_repr_before_prolif/afr_emb_notext", "HC18": D / "hc18_emb_notext_v2"}
LISTS = {"FETAL_PLANES": S / "frame_lists/FP_BIOMETRIC_natural.npz", "UCL": S / "frame_lists/UCL_BIOMETRIC.npz",
         "AFRICAN": S / "frame_lists/AFRICAN_BIOMETRIC_unique.npz", "HC18": S / "frame_lists/HC18_BIOMETRIC.npz"}
PLANE_NAME = {"fetal brain": "brain", "fetal abdomen": "abdomen", "fetal femur": "femur",
              "brain": "brain", "abdomen": "abdomen", "femur": "femur"}

SMOKE = False
BOOT = 2000
# head mask rule. "all_labels" = the overnight run of 13-14 Nov (every labelled pixel: Brain, CSP, LV).
# "skull" = Tiago 14 Nov correction: only images whose SegmentationClass PNG carries the skull outline class
# (Brain, RGB 255,0,0); the mask is that class with its interior filled (CSP/LV are painted over it inside the
# outline). Outputs carry the suffix "_skull" and are written beside the originals; nothing is overwritten.
HEAD_RULE = "all_labels"
HEAD_RULE_TEXT = {
    "all_labels": "head mask = every labelled pixel of the release's SegmentationClass PNG (Brain, CSP, LV); images with any label kept",
    "skull": "head images kept only if the release's SegmentationClass PNG carries the skull outline class Brain (RGB 255,0,0); head mask = the Brain class with its interior filled (scipy.ndimage.binary_fill_holes), which equals the release's COCO Brain polygon; images with only CSP and/or LV are excluded (Tiago 14 Nov)"}
OLD_HEAD_TABLE = S / "superseded/night13_headtable/head_table.npz"


def suffix():
    return "_skull" if HEAD_RULE == "skull" else ""


# ----------------------------------------------------------------------------------------- utilities
def log(*a):
    print(*a, flush=True)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(S), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def provenance(extra=None):
    import run_threads
    rec = {"status": STATUS, "commit": git_commit(), "script": "night13.py", "script_sha256": sha_file(__file__),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(),
           "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
           "omp_num_threads": run_threads.value("OMP_NUM_THREADS"),
           "openblas_num_threads": run_threads.value("OPENBLAS_NUM_THREADS"),
           "threads_realised_at_write": run_threads.realised(), "smoke": SMOKE, "boot_draws": BOOT,
           "head_rule": HEAD_RULE, "head_rule_text": HEAD_RULE_TEXT[HEAD_RULE],
           "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    rec.update(extra or {})
    return rec


def _clean(o, path, nulled):
    if isinstance(o, dict):
        return {str(k): _clean(v, path + "/" + str(k), nulled) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v, path + "/%d" % i, nulled) for i, v in enumerate(o)]
    if isinstance(o, (np.floating, float)):
        if not np.isfinite(o):
            nulled.append(path); return None
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist(), path, nulled)
    return o


def write_record(name, rec):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / (name + suffix() + ("_smoke" if SMOKE else "") + ".json")
    if p.exists():
        raise SystemExit("REFUSING: %s exists (nothing is overwritten)" % p)
    nulled = []
    clean = _clean(rec, "", nulled)
    clean["non_finite_nulled"] = nulled
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(clean, indent=1, allow_nan=False))
    tmp.rename(p)
    log("WROTE", p, "sha256", sha_file(p))
    return p


def read_list(path):
    z = np.load(path, allow_pickle=True)
    spec = json.loads(str(z["spec"]))
    vocab = spec.get("plane_vocabulary")
    if isinstance(vocab, str):
        vocab = json.loads(vocab.replace("'", '"'))
    out = {"path": np.asarray(z["path"]).astype(str), "row": np.asarray(z["row"], dtype=int),
           "patient": np.asarray(z["patient"]).astype(str), "plane_code": np.asarray(z["plane"], dtype=int),
           "vocab": vocab, "spec": spec, "sha256": sha_file(path)}
    out["plane"] = np.array([PLANE_NAME.get(str(vocab[c]).lower(), str(vocab[c]).lower()) for c in out["plane_code"]])
    if "subplane" in z.files:
        out["subplane"] = np.asarray(z["subplane"])
    return out


def check_cache_rows(cohort, L):
    """The cache's own frames.npz must name the frame list's paths at the frame list's rows."""
    fz = Path(CACHES[cohort]) / "frames.npz"
    if not fz.exists():
        return {"checked": False, "reason": "no frames.npz in the cache"}
    fp = np.asarray(np.load(fz, allow_pickle=True)["path"]).astype(str)
    names_cache = np.array([Path(x).name for x in fp[L["row"]]])
    names_list = np.array([Path(x).name for x in L["path"]])
    bad = int((names_cache != names_list).sum())
    if bad:
        raise SystemExit("REFUSING: %s cache rows disagree with the frame list on %d of %d names" % (cohort, bad, len(names_list)))
    return {"checked": True, "rows_matching_by_filename": int(len(names_list))}


def load_blocks(cohort, L, encoders=PANEL):
    return {e: np.load(Path(CACHES[cohort]) / ("E_%s.npy" % e))[L["row"]].astype(np.float64) for e in encoders}


class Space150:
    """ReleaseSpace(prescale='standardise', width=150).build(...).unwhitened, kept as a fitted map so
    other cohorts can be pushed through it unchanged. Asserted equal to ReleaseSpace on the fit rows."""

    def __init__(self, block):
        b = np.asarray(block, dtype=np.float64)
        self.mu = b.mean(0, keepdims=True)
        c = b - self.mu
        self.sd = np.clip(c.std(0, keepdims=True, ddof=0), 1e-12, None)
        sc = c / self.sd
        left, values, vt = np.linalg.svd(sc, full_matrices=False)
        k = min(WIDTH, int((values > values[0] * 1e-8).sum()))
        self.vt = vt[:k]
        self.k = k
        self.fit_scores = np.ascontiguousarray(left[:, :k] * values[:k])

    def apply(self, block):
        return ((np.asarray(block, dtype=np.float64) - self.mu) / self.sd) @ self.vt.T


def release_space_check(spaces, blocks):
    from representation_analysis.config import Config
    from representation_analysis.space import ReleaseSpace
    rs = ReleaseSpace(Config(), width=WIDTH, prescale="standardise")
    worst = 0.0
    for e in list(blocks)[:3]:
        ref = rs.build(e, blocks[e]).unwhitened
        worst = max(worst, float(np.max(np.abs(ref - spaces[e].fit_scores))))
        worst = max(worst, float(np.max(np.abs(spaces[e].apply(blocks[e]) - spaces[e].fit_scores))))
    if worst > 1e-6:
        raise SystemExit("REFUSING: Space150 differs from ReleaseSpace by %.3g" % worst)
    return worst


class Panel:
    """Top-d left singular vectors of the concatenated centred panel (e26_v2.consensus_basis), kept
    with its right singular vectors so new rows can be expressed in the same directions."""

    def __init__(self, views, order=PANEL):
        cat = np.concatenate([views[x] for x in order], axis=1)
        self.mean = cat.mean(0, keepdims=True)
        left, self.s, self.vt = np.linalg.svd(cat - self.mean, full_matrices=False)
        self.u = left
        self.order = tuple(order)

    def coords(self, views, idx):
        """Coordinates of rows on panel directions idx, scaled like U (U = C V / s)."""
        cat = np.concatenate([views[x] for x in self.order], axis=1)
        idx = np.asarray(idx)
        return (cat - self.mean) @ self.vt[idx].T / self.s[idx]


def folds_of(patient, seed=0):
    from probe_pass import fold_assignment
    f = fold_assignment(np.asarray(patient), 5, seed)
    fr = f.pop("_fold_of_row")
    return fr, f


def probe():
    from representation_analysis.probing import GroupedProbe
    return GroupedProbe(width=None, penalty=0.1, max_iter=2000, seed=0, svd_solver="full")


def bal_acc(y, p):
    from representation_analysis.probing import balanced_accuracy
    return float(balanced_accuracy(np.asarray(y).astype(str), np.asarray(p).astype(str)))


def r2(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    ss = float(np.sum((y - y.mean()) ** 2))
    return float(1.0 - np.sum((y - p) ** 2) / ss) if ss > 0 else float("nan")


def ridge():
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15)))


RIDGE_METHOD = ("StandardScaler then RidgeCV(alphas = 10^-3 .. 10^4, 15 values, efficient leave-one-out "
                "inside the training fold); fitted per outer fold")


def oof_class(X, y, fold_of_row):
    pred = np.empty(len(y), dtype=object)
    for f in np.unique(fold_of_row):
        held = fold_of_row == f
        pred[held] = probe().fit(X[~held], y[~held]).predict(X[held])
    return pred


def oof_ridge(X, y, fold_of_row):
    pred = np.empty(len(y), dtype=float)
    for f in np.unique(fold_of_row):
        held = fold_of_row == f
        pred[held] = ridge().fit(X[~held], y[~held]).predict(X[held])
    return pred


def patient_boot(y, p, patient, metric, draws=None, seed=0):
    """Point value and 95% interval, bootstrap over patients (rows of a drawn patient all enter)."""
    draws = BOOT if draws is None else draws
    y = np.asarray(y); p = np.asarray(p); patient = np.asarray(patient).astype(str)
    point = metric(y, p)
    up, inv = np.unique(patient, return_inverse=True)
    rows_of = [np.flatnonzero(inv == i) for i in range(len(up))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(draws):
        pick = rng.integers(0, len(up), len(up))
        r = np.concatenate([rows_of[i] for i in pick])
        try:
            vals.append(metric(y[r], p[r]))
        except Exception:  # noqa: BLE001
            pass
    vals = np.asarray([v for v in vals if np.isfinite(v)])
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if len(vals) else (np.nan, np.nan))
    return {"value": point, "ci95_patient_bootstrap": [float(lo), float(hi)], "n_rows": int(len(y)),
            "n_patients": int(len(up))}


def orth(m):
    q, _ = np.linalg.qr(m)
    return q[:, :m.shape[1]]


def complement(W, width):
    full, _ = np.linalg.qr(np.concatenate([W, np.random.default_rng(0).standard_normal((width, width - W.shape[1]))], axis=1))
    return full[:, W.shape[1]:]


def eta2(x, groups):
    x = np.asarray(x, float); g = np.asarray(groups).astype(str)
    tot = float(np.sum((x - x.mean()) ** 2))
    if tot <= 0:
        return float("nan")
    _, inv = np.unique(g, return_inverse=True)
    cnt = np.bincount(inv); sm = np.bincount(inv, weights=x)
    between = float(np.sum(sm ** 2 / cnt) - x.sum() ** 2 / len(x))
    return float(between / tot)


def lin_r2(x, Z):
    x = np.asarray(x, float); Z = np.asarray(Z, float)
    if Z.ndim == 1:
        Z = Z[:, None]
    A = np.column_stack([np.ones(len(x)), Z])
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    return r2(x, A @ coef)


def spearman(a, b):
    from scipy.stats import spearmanr
    r, p = spearmanr(a, b)
    return float(r), float(p)


# -------------------------------------------------------------------------------- FETAL PLANES set
def fp_context(need_views=True):
    L = read_list(LISTS["FETAL_PLANES"])
    chk = check_cache_rows("FETAL_PLANES", L)
    fz = np.load(Path(CACHES["FETAL_PLANES"]) / "frames.npz", allow_pickle=True)
    meta = {k: np.asarray(fz[k]).astype(str)[L["row"]] for k in ("machine", "operator", "subplane", "plane")}
    ctx = {"L": L, "rows_check": chk, "meta": meta, "patient": L["patient"], "plane": L["plane"]}
    if need_views:
        blocks = load_blocks("FETAL_PLANES", L)
        spaces = {e: Space150(blocks[e]) for e in PANEL}
        ctx["release_space_max_abs_diff"] = release_space_check(spaces, blocks)
        ctx["spaces"] = spaces
        ctx["views"] = {e: spaces[e].fit_scores for e in PANEL}
        ctx["blocks"] = blocks
    return ctx


def head_table_path():
    return OUT / ("head_table%s%s.npz" % (suffix(), "_smoke" if SMOKE else ""))


# ======================================================================================== headtable
def ellipse_from_mask(mask, sx=1.0, sy=1.0):
    """Ellipse with the second moments of the filled mask after scaling x by sx and y by sy.
    For a filled ellipse the semi-axes are 2*sqrt(eigenvalues of the coordinate covariance).
    Returns (a, b, Ramanujan perimeter, area_px)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return (np.nan,) * 4
    P = np.column_stack([xs * sx, ys * sy])
    lam = np.sort(np.linalg.eigvalsh(np.cov(P.T)))[::-1]
    a, b = 2 * np.sqrt(lam[0]), 2 * np.sqrt(lam[1])
    h = ((a - b) / (a + b)) ** 2
    per = np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h)))
    return float(a), float(b), float(per), float(len(xs) * sx * sy)


def image_stats(path):
    from PIL import Image
    from scipy import ndimage
    g = np.asarray(Image.open(path).convert("L"), dtype=np.float64) / 255.0
    gx = ndimage.sobel(g, axis=1); gy = ndimage.sobel(g, axis=0)
    return (float(g.mean()), float(g.std()), float((g < 10 / 255.0).mean()), float(np.mean(gx ** 2 + gy ** 2))), g.shape[1], g.shape[0]


def cmd_headtable(a):
    from PIL import Image
    t0 = time.time()
    L = read_list(LISTS["FETAL_PLANES"])
    fz = np.load(Path(CACHES["FETAL_PLANES"]) / "frames.npz", allow_pickle=True)
    machine = np.asarray(fz["machine"]).astype(str)[L["row"]]
    subplane = np.asarray(fz["subplane"]).astype(str)[L["row"]]
    names = np.array([Path(p).name for p in L["path"]])
    n = len(names) if not SMOKE else 200
    stats = np.full((len(names), 4), np.nan); W = np.zeros(len(names), int); Hh = np.zeros(len(names), int)
    for i in range(n):
        stats[i], W[i], Hh[i] = image_stats(L["path"][i])
        if i % 500 == 0:
            log("  image stats %d/%d (%.0f s)" % (i, len(names), time.time() - t0))
    # pixel sizes and masks of the Large-Scale Fetal Head Biometry release
    ps = {}; src = {}
    for sub, csvname in (("Trans-thalamic", "Trans-Thalamic-Pixel-Size.csv"), ("Trans-cerebellum", "Trans-cerebellum-Pixel-Size.csv"),
                         ("Trans-ventricular", "Trans-ventricular-Pixel-Size.csv")):
        for line in (LSB / sub / csvname).read_text().splitlines()[1:]:
            if line.strip():
                nm, v = line.split(",")[:2]
                if nm.strip() in ps and abs(ps[nm.strip()] - float(v)) > 1e-9:
                    raise SystemExit("REFUSING: %s has two different pixel sizes" % nm)
                ps[nm.strip()] = float(v); src[nm.strip()] = sub
    masks = {}; segzip = {}
    for sub in ("Trans-thalamic", "Trans-cerebellum", "Trans-ventricular"):
        cand = sorted((LSB / sub).glob("*egmentation*.zip"))
        if len(cand) != 1:
            raise SystemExit("REFUSING: %s has %d segmentation zips" % (sub, len(cand)))
        segzip[sub] = cand[0]
        z = zipfile.ZipFile(cand[0])
        for info in z.infolist():
            if info.filename.startswith("SegmentationClass/") and info.filename.endswith(".png"):
                masks[Path(info.filename).name] = (sub, info.filename)
    head = np.array([nm in ps for nm in names])
    hidx = np.flatnonzero(head)
    if SMOKE:
        hidx = hidx[:40]
    cols = {k: np.full(len(names), np.nan) for k in ("pixel_size_mm", "annot_w", "annot_h", "orig_w", "orig_h", "hc_annot_px",
                                                     "hc_orig_px", "hc_model224_px", "hc_mm_annot_reading", "hc_mm_orig_reading",
                                                     "scale_model224_px_per_mm_annot_reading", "scale_model224_px_per_mm_orig_reading",
                                                     "head_area_frac", "release_original_w", "release_original_h")}
    zips = {}
    n_mask = 0
    excluded = []
    for i in hidx:
        nm = names[i]
        cols["pixel_size_mm"][i] = ps[nm]
        if nm not in masks:
            continue
        sub, member = masks[nm]
        if sub not in zips:
            zips[sub] = zipfile.ZipFile(segzip[sub])
        z = zips[sub]
        m = np.asarray(Image.open(io.BytesIO(z.read(member))).convert("RGB"))
        if HEAD_RULE == "skull":
            from scipy import ndimage
            brain = (m[..., 0] == 255) & (m[..., 1] == 0) & (m[..., 2] == 0)
            if not brain.any():
                labels = sorted({tuple(int(v) for v in c) for c in m.reshape(-1, 3)} - {(0, 0, 0)})
                excluded.append({"name": str(nm), "folder": sub, "machine": str(machine[i]), "labels_rgb_present": labels})
                continue
            mask = ndimage.binary_fill_holes(brain)
        else:
            mask = m.sum(axis=2) > 0
        ah, aw = mask.shape
        ow, oh = Image.open(L["path"][i]).size
        osz = LSB / (sub + "-orginal-size") / nm
        if osz.exists():
            rw, rh = Image.open(osz).size
            cols["release_original_w"][i], cols["release_original_h"][i] = rw, rh
        cols["annot_w"][i], cols["annot_h"][i], cols["orig_w"][i], cols["orig_h"][i] = aw, ah, ow, oh
        _, _, per_a, _ = ellipse_from_mask(mask)
        _, _, per_o, _ = ellipse_from_mask(mask, ow / aw, oh / ah)
        _, _, per_m, area_m = ellipse_from_mask(mask, 224.0 / aw, 224.0 / ah)
        cols["hc_annot_px"][i], cols["hc_orig_px"][i], cols["hc_model224_px"][i] = per_a, per_o, per_m
        cols["head_area_frac"][i] = area_m / (224.0 * 224.0)
        cols["hc_mm_annot_reading"][i] = per_a * ps[nm]
        cols["hc_mm_orig_reading"][i] = per_o * ps[nm]
        # px per mm at a 224-pixel stretched model input: one mm is 1/ps pixels of the image the size refers to,
        # and the stretch maps that image's width to 224 and its height to 224 (geometric mean of the two axes)
        cols["scale_model224_px_per_mm_annot_reading"][i] = 224.0 / np.sqrt(aw * ah) / ps[nm]
        cols["scale_model224_px_per_mm_orig_reading"][i] = 224.0 / np.sqrt(ow * oh) / ps[nm]
        n_mask += 1
    # which image the pixel size refers to: head size in mm should not depend on the machine
    verify = {}
    ok = np.isfinite(cols["hc_mm_annot_reading"])
    for reading in ("annot", "orig"):
        v = cols["hc_mm_%s_reading" % reading]
        per = {}
        for mname in np.unique(machine[ok]):
            sel = ok & (machine == mname)
            per[mname] = {"n": int(sel.sum()), "median_hc_mm": float(np.median(v[sel])),
                          "iqr_hc_mm": [float(np.percentile(v[sel], 25)), float(np.percentile(v[sel], 75))]}
        meds = [x["median_hc_mm"] for x in per.values() if x["n"] >= 10]
        verify[reading] = {"per_machine": per, "max_over_min_machine_median": float(max(meds) / min(meds)) if meds else None,
                           "eta2_machine": eta2(v[ok], machine[ok])}
    dims = {}
    for i in np.flatnonzero(ok):
        key = "annotation %dx%d <- original %dx%d" % (cols["annot_w"][i], cols["annot_h"][i], cols["orig_w"][i], cols["orig_h"][i])
        dims[key] = dims.get(key, 0) + 1
    chosen = min(verify, key=lambda r: verify[r]["max_over_min_machine_median"] or 9e9)
    ro = ok & np.isfinite(cols["release_original_w"])
    same_as_fp = int(np.sum((cols["release_original_w"][ro] == cols["orig_w"][ro]) & (cols["release_original_h"][ro] == cols["orig_h"][ro])))
    # corrected table: check that the kept rows reproduce the previous table exactly (same mask after filling)
    check_prev = None
    if HEAD_RULE == "skull" and not SMOKE:
        if not OLD_HEAD_TABLE.exists():
            raise SystemExit("REFUSING: previous head table not found at %s" % OLD_HEAD_TABLE)
        old = np.load(OLD_HEAD_TABLE, allow_pickle=True)
        assert np.array_equal(old["name"], names), "previous head table rows differ"
        old_ok = np.isfinite(old["hc_model224_px"]); new_ok = np.isfinite(cols["hc_model224_px"])
        diffs = {}
        for k in ("hc_annot_px", "hc_orig_px", "hc_model224_px", "hc_mm_annot_reading", "hc_mm_orig_reading",
                  "scale_model224_px_per_mm_annot_reading", "scale_model224_px_per_mm_orig_reading", "head_area_frac"):
            diffs[k] = float(np.max(np.abs(old[k][new_ok] - cols[k][new_ok]))) if new_ok.any() else None
        dropped = sorted(str(x) for x in names[old_ok & ~new_ok])
        check_prev = {"previous_table": str(OLD_HEAD_TABLE), "previous_table_sha256": sha_file(OLD_HEAD_TABLE),
                      "n_rows_previous": int(old_ok.sum()), "n_rows_now": int(new_ok.sum()),
                      "rows_added": int((new_ok & ~old_ok).sum()), "rows_dropped": len(dropped),
                      "dropped_equal_excluded_list": dropped == sorted(e["name"] for e in excluded),
                      "max_abs_difference_on_kept_rows": diffs,
                      "previous_hc_model224_px_of_dropped_rows": {"min": float(np.min(old["hc_model224_px"][old_ok & ~new_ok])) if dropped else None,
                                                                 "max": float(np.max(old["hc_model224_px"][old_ok & ~new_ok])) if dropped else None,
                                                                 "median_of_kept_rows": float(np.median(cols["hc_model224_px"][new_ok]))}}
        log("CHECK_PREVIOUS rows %d -> %d, dropped %d, max diff hc %.3g scale %.3g" % (old_ok.sum(), new_ok.sum(), len(dropped),
            diffs["hc_model224_px"], diffs["scale_model224_px_per_mm_annot_reading"]))
    readme = (LSB / "Readme.txt").read_text(errors="ignore")
    readme_lines = [l.strip() for l in readme.splitlines() if any(w in l.lower() for w in ("pixel", "dimension", "original", "959"))]
    np.savez(head_table_path(), name=names, row=L["row"], patient=L["patient"], plane=L["plane"], machine=machine, subplane=subplane,
             head_with_pixel_size=head, stat_brightness=stats[:, 0], stat_contrast=stats[:, 1], stat_dark_fraction=stats[:, 2],
             stat_edge_energy=stats[:, 3], image_w=W, image_h=Hh, chosen_reading=np.array(chosen), **cols)
    rec = {"item": "night13 headtable", "n_images": int(len(names)), "n_head_with_pixel_size": int(head.sum()),
           "n_head_with_mask": int(n_mask), "pixel_size_source": str(LSB),
           "pixel_size_entries": len(ps), "pixel_size_entries_by_folder": {s: sum(1 for v in src.values() if v == s) for s in set(src.values())},
           "annotation_vs_original_dimensions": dims,
           "reading_check": verify, "reading_chosen": chosen,
           "release_original_size_images": {"n_checked": int(ro.sum()), "n_same_size_as_fetal_planes_png": same_as_fp,
                                             "note": "the release's '<plane>-orginal-size' folders, compared with the FETAL PLANES PNG of the same name"},
           "release_readme_lines_on_size": readme_lines,
           "segmentation_zips": {k: str(v) for k, v in segzip.items()},
           "reading_rule": "the reading whose head circumference in mm has the smallest ratio between the largest and smallest per-machine median (machines with >= 10 head images); head size should not depend on the machine",
           "head_rule": HEAD_RULE, "head_selection_rule": HEAD_RULE_TEXT[HEAD_RULE],
           "n_excluded_no_skull_outline": len(excluded), "excluded_no_skull_outline": excluded,
           "excluded_by_machine": {mm: sum(1 for e in excluded if e["machine"] == mm) for mm in sorted({e["machine"] for e in excluded})},
           "excluded_by_folder": {ff: sum(1 for e in excluded if e["folder"] == ff) for ff in sorted({e["folder"] for e in excluded})},
           "check_against_previous_table": check_prev,
           "hc_method_previous": "head mask = every non-background pixel of the release's SegmentationClass PNG (labels Brain, CSP, LV); ellipse with the mask's second moments after mapping the pixel grid to the target image (a = 2 sqrt(lambda1), b = 2 sqrt(lambda2)); Ramanujan perimeter",
           "model_input_method": "every encoder uses the registry's STRETCH transform (representation_analysis/encoders/registry.py: Transform.STRETCH, no encoder sets SHORTER_SIDE_CROP): the WHOLE frame is resized to side x side, side 224 (512 SD-DIFT, 518 RAD-DINO, 1024 SAM/MedSAM/UltraSAM). Values are stored at side 224; another side multiplies scale and HC by a constant, which leaves R2 unchanged.",
           "scale_method": "px per mm at the model input = 224 / sqrt(W*H) / pixel_size, with W x H the image the pixel size refers to (geometric mean of the stretch's two axes)",
           "image_stats_method": "on the original FETAL PLANES PNG (grayscale, /255): mean brightness, contrast = std, dark fraction = share of pixels < 10/255, edge energy = mean squared Sobel gradient magnitude",
           "provenance": provenance(), "seconds": round(time.time() - t0, 1)}
    if HEAD_RULE == "skull":
        rec["hc_method"] = ("head mask = the skull outline class (Brain) of the release's SegmentationClass PNG, interior filled; ellipse with the mask's second moments "
                            "after mapping the pixel grid to the target image (a = 2 sqrt(lambda1), b = 2 sqrt(lambda2)); Ramanujan perimeter")
    else:
        rec["hc_method"] = rec["hc_method_previous"]
    write_record("night13_headtable", rec)
    log("HEADTABLE_DONE head %d mask %d excluded %d chosen %s" % (head.sum(), n_mask, len(excluded), chosen))


def load_head():
    z = np.load(head_table_path(), allow_pickle=True)
    return {k: z[k] for k in z.files}


# ========================================================================================= transfer
def cmd_transfer(a):
    t0 = time.time()
    fp = fp_context()
    P = Panel(fp["views"])
    U = P.u
    ks = (2, 5, 10, 34)
    fp_plane = fp["plane"]
    rng = np.random.default_rng(0)
    ndraw = 2 if SMOKE else 20
    tot = sum(fp["spaces"][e].k for e in PANEL)
    rand_dirs = {m: [orth(rng.standard_normal((tot, m))) for _ in range(ndraw)] for m in ks}
    catFP = np.concatenate([fp["views"][e] for e in PANEL], axis=1) - P.mean
    rec = {"item": "1. transfer of the shared directions across cohorts", "status": STATUS,
           "fit_cohort": "FETAL_PLANES biometric natural (%d images, %d patients)" % (len(fp_plane), len(set(fp["patient"]))),
           "d_shared": D_SHARED, "counts": ks, "random_draws": ndraw,
           "release_space_max_abs_diff": fp["release_space_max_abs_diff"],
           "method": {
               "transferred": "standardiser (FP mean/sd), 150 components (FP right singular vectors) and the shared directions (FP panel right singular vectors, coordinates scaled as U = C V / s) fitted on FETAL PLANES only and applied unchanged to the target cohort's native embeddings",
               "a_probe_from_FP": "GroupedProbe (penalty 0.1) trained on all FETAL PLANES rows' coordinates with plane names, applied to the target coordinates without refitting; balanced accuracy over the target's classes",
               "b_probe_refit": "GroupedProbe refitted in the target cohort, patient-grouped 5 folds (probe_pass.fold_assignment, seed 0), out-of-fold balanced accuracy",
               "own_shared": "the target's own shared directions: its own standardiser and 150 components (ReleaseSpace) and its own panel SVD on all its rows (label-free, as e26 arm a all-frames); (a) not defined, since a FETAL PLANES probe has no coordinates in the target's own basis",
               "random": "m orthonormal random directions (seeded Gaussian, QR) in the FETAL PLANES 16 x 150 component space, mean over draws",
               "not_shared": "FETAL PLANES panel directions 35 .. 34+m (the leading directions after the shared 34), transferred the same way; E26's per-encoder complement has no transferable panel form, so the leading non-shared panel directions stand in for it",
               "labels": "plane mapped by name (Fetal brain/abdomen/femur -> brain/abdomen/femur)"},
           "cohorts": {}}
    probes_fp = {}
    for m in ks:
        probes_fp[("shared", m)] = probe().fit(U[:, :m], fp_plane)
        probes_fp[("not_shared", m)] = probe().fit(P.coords(fp["views"], np.arange(D_SHARED, D_SHARED + m)), fp_plane)
        probes_fp[("random", m)] = [probe().fit(catFP @ Q, fp_plane) for Q in rand_dirs[m]]
    for cohort in ("UCL", "AFRICAN", "HC18"):
        Lt = read_list(LISTS[cohort])
        chk = check_cache_rows(cohort, Lt)
        blocks = load_blocks(cohort, Lt)
        tv = {e: fp["spaces"][e].apply(blocks[e]) for e in PANEL}
        catT = np.concatenate([tv[e] for e in PANEL], axis=1) - P.mean
        own_spaces = {e: Space150(blocks[e]) for e in PANEL}
        own_views = {e: own_spaces[e].fit_scores for e in PANEL}
        Pown = Panel(own_views)
        crec = {"n_images": int(len(Lt["path"])), "cache": str(CACHES[cohort]), "frame_list": str(LISTS[cohort]),
                "frame_list_sha256": Lt["sha256"], "rows_check": chk}
        # subspace overlap in FETAL PLANES components
        Vfp = P.vt[:D_SHARED].T
        ov = {}
        for m in ks:
            Wt = orth(catT.T @ Pown.u[:, :m])
            Vm = P.vt[:m].T
            real = float(np.sum((Vm.T @ Wt) ** 2) / m)
            iso = [float(np.sum((Vm.T @ orth(rng.standard_normal((tot, m)))) ** 2) / m) for _ in range(ndraw)]
            span = [float(np.sum((Vm.T @ orth(catT.T @ rng.standard_normal((len(catT), m)))) ** 2) / m) for _ in range(ndraw)]
            ov[str(m)] = {"mean_squared_cosine": real, "random_isotropic_mean": float(np.mean(iso)),
                          "random_isotropic_p95": float(np.percentile(iso, 95)),
                          "random_in_target_data_span_mean": float(np.mean(span)),
                          "random_in_target_data_span_p95": float(np.percentile(span, 95))}
        crec["overlap_fp_shared_vs_own_shared"] = ov
        crec["overlap_method"] = ("mean squared cosine of the principal angles between FP shared directions 1..m (FP panel right "
                                  "singular vectors) and the target's own shared directions 1..m expressed in the FP components "
                                  "(orth(C_T^T U_T), C_T = target embeddings pushed through the FP standardiser and components); "
                                  "references: random m-subspaces of the 16 x 150 FP component space (isotropic) and random "
                                  "m-subspaces of the span of the target's own rows in that space")
        if cohort == "HC18":
            fzh = np.load(Path(CACHES["HC18"]) / "frames.npz", allow_pickle=True)
            spacing = np.asarray(fzh["spacing"], float)[Lt["row"]]
            hc = np.asarray(fzh["published_circumference_mm"], float)[Lt["row"]]
            csv = {}
            for line in (DS / "HC18/training_set_pixel_size_and_HC.csv").read_text().splitlines()[1:]:
                f_, p_, h_ = line.split(",")
                csv[f_] = (float(p_), float(h_))
            nm = [Path(p).name for p in Lt["path"]]
            agree = max(max(abs(csv[x][0] - s), abs(csv[x][1] - h)) for x, s, h in zip(nm, spacing, hc))
            Z = P.coords(tv, np.arange(4))
            dd = {}
            for j in range(4):
                dd["direction_%d" % (j + 1)] = {
                    "pixel_size": {"spearman": spearman(Z[:, j], spacing)[0], "spearman_p": spearman(Z[:, j], spacing)[1], "r2_linear": lin_r2(spacing, Z[:, j])},
                    "head_circumference_mm": {"spearman": spearman(Z[:, j], hc)[0], "spearman_p": spearman(Z[:, j], hc)[1], "r2_linear": lin_r2(hc, Z[:, j])}}
            dd["directions_1_4_jointly"] = {"pixel_size_r2_linear_in_sample": lin_r2(spacing, Z), "head_circumference_r2_linear_in_sample": lin_r2(hc, Z)}
            crec["first_four_transferred_vs_table"] = dd
            crec["table_check"] = {"source": "HC18 training_set_pixel_size_and_HC.csv", "max_abs_difference_vs_cache_frames": float(agree)}
            crec["method_hc18"] = "Spearman and linear R2 (one direction, intercept) of each of the first four transferred directions against pixel size and head circumference; HC18 has no patient grouping and no plane labels"
        else:
            yT = Lt["plane"]
            frT, finfo = folds_of(Lt["patient"])
            crec["folds"] = finfo
            crec["classes"] = sorted(set(yT))
            res = {}
            for m in ks:
                Zs = P.coords(tv, np.arange(m))
                Zn = P.coords(tv, np.arange(D_SHARED, D_SHARED + m))
                r = {"shared_transferred": {"a_probe_from_FP": bal_acc(yT, probes_fp[("shared", m)].predict(Zs)),
                                            "b_probe_refit": bal_acc(yT, oof_class(Zs, yT, frT))},
                     "own_shared": {"a_probe_from_FP": None, "b_probe_refit": bal_acc(yT, oof_class(Pown.u[:, :m], yT, frT))},
                     "not_shared_transferred": {"a_probe_from_FP": bal_acc(yT, probes_fp[("not_shared", m)].predict(Zn)),
                                                "b_probe_refit": bal_acc(yT, oof_class(Zn, yT, frT))}}
                ra = [bal_acc(yT, pr.predict(catT @ Q)) for pr, Q in zip(probes_fp[("random", m)], rand_dirs[m])]
                rb = [bal_acc(yT, oof_class(catT @ Q, yT, frT)) for Q in rand_dirs[m]]
                r["random_transferred"] = {"a_probe_from_FP": float(np.mean(ra)), "a_p95": float(np.percentile(ra, 95)),
                                           "b_probe_refit": float(np.mean(rb)), "b_p95": float(np.percentile(rb, 95))}
                res[str(m)] = r
                log("  %s m=%2d shared a %.3f b %.3f | own b %.3f | not-shared a %.3f b %.3f | random a %.3f b %.3f"
                    % (cohort, m, r["shared_transferred"]["a_probe_from_FP"], r["shared_transferred"]["b_probe_refit"],
                       r["own_shared"]["b_probe_refit"], r["not_shared_transferred"]["a_probe_from_FP"],
                       r["not_shared_transferred"]["b_probe_refit"], r["random_transferred"]["a_probe_from_FP"],
                       r["random_transferred"]["b_probe_refit"]))
            crec["plane_balanced_accuracy"] = res
            crec["chance"] = 1.0 / len(set(yT))
        rec["cohorts"][cohort] = crec
        log("  %s overlap m=34 %.3f (iso %.3f, span %.3f)" % (cohort, ov["34"]["mean_squared_cosine"], ov["34"]["random_isotropic_mean"],
                                                               ov["34"]["random_in_target_data_span_mean"]))
        del blocks, tv, catT, own_spaces, own_views, Pown; gc.collect()
    rec["provenance"] = provenance({"seconds": round(time.time() - t0, 1)})
    write_record("night13_transfer", rec)
    log("TRANSFER_DONE")


# ======================================================================================== nonshared
def fp_targets(fp, head):
    """Targets for 2 and 4: name -> (values, row mask, kind)."""
    T = {"plane": (fp["plane"], np.ones(len(fp["plane"]), bool), "class"),
         "machine": (fp["meta"]["machine"], np.ones(len(fp["plane"]), bool), "class"),
         "operator": (fp["meta"]["operator"], np.ones(len(fp["plane"]), bool), "class")}
    rd = str(head["chosen_reading"])
    ok = np.isfinite(head["hc_model224_px"]) & np.isfinite(head["scale_model224_px_per_mm_%s_reading" % rd])
    T["scale_model_px_per_mm"] = (head["scale_model224_px_per_mm_%s_reading" % rd], ok, "cont")
    T["hc_model_px"] = (head["hc_model224_px"], ok, "cont")
    return T, rd


def cmd_nonshared(a):
    t0 = time.time()
    fp = fp_context()
    head = load_head()
    assert np.array_equal(head["row"], fp["L"]["row"]), "head table rows differ"
    fr, finfo = folds_of(fp["patient"])
    T, rd = fp_targets(fp, head)
    nfold = int(fr.max()) + 1
    names = list(PANEL) + ["panel"]
    if SMOKE:
        names = ["FetalCLIP", "MOFO", "panel"]
    # out-of-fold shared directions: consensus refitted on training rows (e26 train-only arm)
    fold_panels = {}
    for f in range(nfold):
        held = fr == f
        fold_panels[f] = Panel({e: fp["views"][e][~held] for e in PANEL})
    rec = {"item": "2. what the directions that are not shared carry", "status": STATUS, "d_shared": D_SHARED,
           "folds": finfo, "pixel_size_reading": rd,
           "method": {"per_encoder": "e26_v2 train-only arm: per fold, consensus U from the training rows; the encoder's canonical directions W = orth(F_train^T U) (34), its complement (116, e26_v2.complement) and all 150; features F W W^T etc.; probe and ridge fitted on the training rows",
                      "panel": "per fold, panel SVD on the training rows; shared = panel directions 1..34, not shared = 35..150, all = 1..150, test rows expressed in the training panel's directions (coordinates scaled as U)",
                      "classes": "GroupedProbe penalty 0.1, balanced accuracy, chance 1/classes",
                      "continuous": RIDGE_METHOD + "; R2 on pooled out-of-fold predictions, chance 0",
                      "intervals": "95%% bootstrap over patients (%d draws) of the pooled out-of-fold predictions" % BOOT,
                      "head_targets": "head images of the natural set with a recorded pixel size and a mask (night13_headtable); scale = px per mm at the model input, HC in model pixels (both at side 224; R2 unchanged for other sides)"},
           "targets": {}, "results": {}}
    for tname, (y, ok, kind) in T.items():
        rec["targets"][tname] = {"kind": kind, "n_rows": int(ok.sum()), "n_patients": int(len(set(fp["patient"][ok]))),
                                 "chance": (1.0 / len(set(y[ok]))) if kind == "class" else 0.0,
                                 "classes": sorted(set(map(str, y[ok]))) if kind == "class" else None}
    for name in names:
        preds = {t: {s: (np.empty(len(fr), dtype=object) if T[t][2] == "class" else np.full(len(fr), np.nan)) for s in ("shared_34", "not_shared_116", "all_150")} for t in T}
        for f in range(nfold):
            held = fr == f
            Pf = fold_panels[f]
            if name == "panel":
                Xtr = {"shared_34": Pf.u[:, :D_SHARED], "not_shared_116": Pf.u[:, D_SHARED:WIDTH], "all_150": Pf.u[:, :WIDTH]}
                tv = {e: fp["views"][e][held] for e in PANEL}
                Xte = {"shared_34": Pf.coords(tv, np.arange(D_SHARED)), "not_shared_116": Pf.coords(tv, np.arange(D_SHARED, WIDTH)),
                       "all_150": Pf.coords(tv, np.arange(WIDTH))}
            else:
                Fi = fp["views"][name]
                Wtr = orth(Fi[~held].T @ Pf.u[:, :D_SHARED])
                Wc = complement(Wtr, Fi.shape[1])
                # as e26_v2: the features projected onto the subspace, F W W^T, kept at width 150
                Xtr = {"shared_34": Fi[~held] @ Wtr @ Wtr.T, "not_shared_116": Fi[~held] @ Wc @ Wc.T, "all_150": Fi[~held]}
                Xte = {"shared_34": Fi[held] @ Wtr @ Wtr.T, "not_shared_116": Fi[held] @ Wc @ Wc.T, "all_150": Fi[held]}
            for t, (y, ok, kind) in T.items():
                tr = ok[~held]; te = ok[held]
                if te.sum() == 0 or tr.sum() < 10:
                    continue
                idx_te = np.flatnonzero(held)[te]
                for s in Xtr:
                    if kind == "class":
                        preds[t][s][idx_te] = probe().fit(Xtr[s][tr], y[~held][tr]).predict(Xte[s][te])
                    else:
                        preds[t][s][idx_te] = ridge().fit(Xtr[s][tr], y[~held][tr].astype(float)).predict(Xte[s][te])
        out = {}
        for t, (y, ok, kind) in T.items():
            out[t] = {}
            for s in ("shared_34", "not_shared_116", "all_150"):
                metric = bal_acc if kind == "class" else r2
                yy = y[ok] if kind == "class" else y[ok].astype(float)
                out[t][s] = patient_boot(yy, preds[t][s][ok], fp["patient"][ok], metric)
        rec["results"][name] = out
        log("  %-13s " % name + " | ".join("%s %s" % (t[:6], "/".join("%.3f" % out[t][s]["value"] for s in ("shared_34", "not_shared_116", "all_150"))) for t in T))
        gc.collect()
    rec["provenance"] = provenance({"seconds": round(time.time() - t0, 1)})
    write_record("night13_nonshared", rec)
    log("NONSHARED_DONE")


# =========================================================================================== rbfcka
def cmd_rbfcka(a):
    import torch
    import calibrated_similarity as cs
    from fast_calibrate import PermutationCapture, hsic_unbiased_fast, centred_gram
    from e3_calibration import pinned_rows
    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.space import ReleaseSpace
    import pair_sets
    t0 = time.time()
    config = Config(); config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=D / "fp_emb/fp_labels.npz")
    keep = np.asarray(cohort.keep)
    take, digest, pseed, entry = pinned_rows(str(S / "patient_subsample_20261106.json"), "FETAL_PLANES_biometric")
    builder = ReleaseSpace(config, width=WIDTH, prescale="standardise")
    views = {}
    for e in PANEL:
        block = np.load(CACHES["FETAL_PLANES"] / ("E_%s.npy" % e))[keep]
        views[e] = builder.build(e, block[take].astype(np.float64)).unwhitened
        del block
    n = len(take)
    e3 = json.loads((S / "results_biometric_v2/e3_pin1062.json").read_text())
    # acceptance: the cached-Gram linear debiased CKA reproduces e3's raw value on two pairs
    acc = {}
    for pair in ("FetalCLIP|DINOv2", "SAM|MedSAM"):
        l, r = pair.split("|")
        gl, gr = centred_gram(views[l]), centred_gram(views[r])
        v = hsic_unbiased_fast(gl, gr) / (np.sqrt(hsic_unbiased_fast(gl, gl) * hsic_unbiased_fast(gr, gr)) + 1e-6)
        acc[pair] = {"here": float(v), "e3_raw": e3["measures"]["debiased_cka"]["cells"][pair]["raw"]}
    worst = max(abs(x["here"] - x["e3_raw"]) for x in acc.values())
    if worst > 1e-6:
        raise SystemExit("REFUSING: linear CKA on these views differs from e3_pin1062 by %.3g" % worst)
    log("ACCEPTANCE linear debiased CKA reproduces e3_pin1062 (max diff %.2g)" % worst)

    def sqd(X):
        g = X @ X.T; d = np.diag(g)
        return np.clip(d[:, None] + d[None, :] - 2 * g, 0, None)

    sq_raw = {e: sqd(views[e] - views[e].mean(0)) for e in PANEL}
    l2 = {}
    for e in PANEL:
        c = views[e] - views[e].mean(0)
        u = c / np.linalg.norm(c, axis=1, keepdims=True)
        l2[e] = sqd(u)
    med = {e: float(np.median(np.sqrt(sq_raw[e][np.triu_indices(n, 1)]))) for e in PANEL}
    med_l2 = {e: float(np.median(np.sqrt(l2[e][np.triu_indices(n, 1)]))) for e in PANEL}
    grid = [("groger_sigma_%g_on_l2" % s, "l2", s, None) for s in (0.1, 0.5, 2.0, 5.0)]
    grid += [("median_x%g" % c, "raw", None, c) for c in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0)]
    if SMOKE:
        grid = [grid[1], grid[6]]
    pairs = [tuple(p) for p in pair_sets.all_120()]
    if SMOKE:
        pairs = pairs[:3]
    K = 20 if SMOKE else 200
    rec = {"item": "3. agreement on distances against agreement on neighbours", "status": STATUS, "n_rows": n,
           "rows": {"source": str(S / "patient_subsample_20261106.json"), "label": "FETAL_PLANES_biometric", "indices_sha256": digest,
                    "space": "own-rows fit as e3_calibration (standardise -> 150 -> unwhitened)"},
           "acceptance_linear_cka_vs_e3": acc, "draws_K": K, "alpha": 0.05,
           "bandwidth_grid": {"groger": "Groeger et al. arXiv:2602.14486 (v2, App. E.10) test sigma in {0.1, 0.5, 2.0, 5.0} with k(x,y) = exp(-||x-y||^2 / 2 sigma^2) on centred representations; the paper does not state a feature scale for sigma, so the grid is applied to centred, L2-normalised features (the PRH convention, and e3's 'decision A' for mutual k-NN and CKNNA). Because that scale is an assumption, the fallback grid of 0.1, 0.2, 0.5, 1, 2 and 5 times each representation's median pairwise distance (centred, unnormalised features) is run beside it.",
                              "median_pairwise_distance_raw": med, "median_pairwise_distance_l2": med_l2},
           "cka_method": "unbiased HSIC (Song et al., fast_calibrate.hsic_unbiased_fast) on the Gaussian Gram matrices; CKA = HSIC(K,L) / sqrt(HSIC(K,K) HSIC(L,L)); calibrated with calibrated_similarity.calibrate (K = %d, alpha = 0.05, smax = 1), the right Gram permuted through fast_calibrate.PermutationCapture as e3's cached route" % K,
           "bandwidths": {}}
    order = list(PANEL)
    for label, feat, sig, mult in grid:
        began = time.time()
        grams = {}
        for e in PANEL:
            if feat == "l2":
                grams[e] = np.exp(-l2[e] / (2 * sig ** 2))
            else:
                s_e = mult * med[e]
                grams[e] = np.exp(-sq_raw[e] / (2 * s_e ** 2))
        self_t = {e: hsic_unbiased_fast(grams[e], grams[e]) for e in PANEL}
        cells = {}; zero = 0
        for index, (l, r) in enumerate(pairs):
            gen = torch.Generator().manual_seed(index)
            cap = PermutationCapture(gen)
            gl, gr = grams[l], grams[r]

            def sim(_x, _y, gl=gl, gr=gr, l=l, r=r, cap=cap):
                order_ = cap.take()
                right = gr if order_ is None else gr[np.ix_(order_.numpy(), order_.numpy())]
                return float(hsic_unbiased_fast(gl, right) / (np.sqrt(self_t[l] * self_t[r]) + 1e-12))
            lt = torch.from_numpy(np.ascontiguousarray(views[l])); rt = torch.from_numpy(np.ascontiguousarray(views[r]))
            scal, pv, tau = cs.calibrate(lt, rt, sim, K=K, alpha=0.05, smax=1.0, generator=gen, perm_fn=cap)
            cap.assert_empty("%s|%s" % (l, r))
            raw = sim(None, None)
            key = "%s|%s" % (l, r)
            cells[key] = {"raw": raw, "tau": float(tau), "calibrated": float(scal), "p_value": float(pv)}
            zero += int(float(scal) <= 0)
        raws = np.array([c["raw"] for c in cells.values()]); cals = np.array([c["calibrated"] for c in cells.values()])
        rec["bandwidths"][label] = {"features": feat, "sigma": sig, "median_multiple": mult, "mean_raw": float(raws.mean()),
                                    "mean_tau": float(np.mean([c["tau"] for c in cells.values()])), "mean_calibrated": float(cals.mean()),
                                    "n_calibrating_to_zero": zero, "n_pairs": len(cells), "cells": cells, "seconds": round(time.time() - began, 1)}
        log("  %-24s raw %.4f tau %.4f calibrated %.4f zero %d/%d (%.0f s)" % (label, raws.mean(), rec["bandwidths"][label]["mean_tau"], cals.mean(), zero, len(cells), time.time() - began))
    ex = {}
    for m in ("mutual_knn", "cknna", "debiased_cka", "procrustes"):
        b = e3["measures"][m]
        ex[m] = {"mean_raw": b["mean_raw"], "mean_tau": b.get("mean_tau"), "mean_calibrated": b["mean_calibrated"],
                 "n_calibrating_to_zero": b["n_calibrating_to_zero"], "k": b.get("k")}
    rec["existing_e3_pin1062"] = {"record": str(S / "results_biometric_v2/e3_pin1062.json"),
                                  "sha256": sha_file(S / "results_biometric_v2/e3_pin1062.json"), "measures": ex}
    # per-pair agreement between measures (Spearman across the 120 pairs)
    corr = {}
    keys = list(next(iter(rec["bandwidths"].values()))["cells"].keys())
    for label, b in rec["bandwidths"].items():
        v = [b["cells"][k]["calibrated"] for k in keys]
        corr[label] = {m: spearman(v, [e3["measures"][m]["cells"][k]["calibrated"] for k in keys])[0] for m in ("mutual_knn", "cknna")}
    rec["spearman_over_pairs_vs_existing_calibrated"] = corr
    rec["provenance"] = provenance({"seconds": round(time.time() - t0, 1)})
    write_record("night13_rbfcka", rec)
    log("RBFCKA_DONE")


# ========================================================================================== content
def cmd_content(a):
    t0 = time.time()
    fp = fp_context()
    head = load_head()
    assert np.array_equal(head["row"], fp["L"]["row"])
    P = Panel(fp["views"])
    U = P.u[:, :D_SHARED]
    rng = np.random.default_rng(0)
    nperm = 20 if SMOKE else 200
    pat = fp["patient"]
    rd = str(head["chosen_reading"])
    hok = np.isfinite(head["hc_model224_px"]) & np.isfinite(head["scale_model224_px_per_mm_%s_reading" % rd])
    brain = fp["plane"] == "brain"
    stats = np.column_stack([head["stat_brightness"], head["stat_contrast"], head["stat_dark_fraction"], head["stat_edge_energy"]])
    sok = np.all(np.isfinite(stats), axis=1)
    perms = [rng.permutation(len(pat)) for _ in range(nperm)]
    rows = []
    for j in range(D_SHARED):
        x = U[:, j]
        pe = eta2(x, pat); pnull = [eta2(x, pat[pp]) for pp in perms]
        r = {"direction": j + 1, "singular_value": float(P.s[j]),
             "eta2_plane": eta2(x, fp["plane"]), "eta2_machine": eta2(x, fp["meta"]["machine"]),
             "eta2_operator": eta2(x, fp["meta"]["operator"]), "eta2_patient": pe,
             "eta2_patient_permutation_mean": float(np.mean(pnull)), "eta2_patient_permutation_p95": float(np.percentile(pnull, 95)),
             "head_eta2_brain_subplane": eta2(x[brain], fp["meta"]["subplane"][brain]),
             "head_r2_scale": lin_r2(x[hok], head["scale_model224_px_per_mm_%s_reading" % rd][hok]),
             "head_r2_log_scale": lin_r2(x[hok], np.log(head["scale_model224_px_per_mm_%s_reading" % rd][hok])),
             "head_r2_hc_model_px": lin_r2(x[hok], head["hc_model224_px"][hok]),
             "r2_image_stats_joint": lin_r2(x[sok], stats[sok]),
             "r2_brightness": lin_r2(x[sok], stats[sok, 0]), "r2_contrast": lin_r2(x[sok], stats[sok, 1]),
             "r2_dark_fraction": lin_r2(x[sok], stats[sok, 2]), "r2_edge_energy": lin_r2(x[sok], stats[sok, 3])}
        rows.append(r)
        log("  dir %2d plane %.3f machine %.3f operator %.3f patient %.3f (null %.3f) | subplane %.3f scale %.3f hc %.3f | stats %.3f"
            % (j + 1, r["eta2_plane"], r["eta2_machine"], r["eta2_operator"], pe, r["eta2_patient_permutation_mean"],
               r["head_eta2_brain_subplane"], r["head_r2_scale"], r["head_r2_hc_model_px"], r["r2_image_stats_joint"]))
    rec = {"item": "4. content of shared directions 1 to 34", "status": STATUS, "d_shared": D_SHARED,
           "fetal_planes": {"n_images": int(len(pat)), "n_head_rows": int(hok.sum()), "n_brain_rows": int(brain.sum()),
                            "n_image_stat_rows": int(sok.sum()), "pixel_size_reading": rd, "per_direction": rows,
                            "method": "U = panel SVD on all 4,632 rows (label-free; e26 arm a all-frames). eta2 = between-group sum of squares / total of the direction's values (one-way decomposition); patient eta2 beside its permutation reference (patient labels permuted over images, %d draws). Within head images: sub-plane eta2 over brain rows; scale and HC as linear R2 over head rows with a pixel size and mask. Image statistics: linear R2, jointly and one at a time." % nperm}}
    # other cohorts' own shared directions
    for cohort in ("HC18", "UCL", "AFRICAN"):
        Lt = read_list(LISTS[cohort]); check_cache_rows(cohort, Lt)
        blocks = load_blocks(cohort, Lt)
        Pown = Panel({e: Space150(blocks[e]).fit_scores for e in PANEL})
        out = []
        if cohort == "HC18":
            fzh = np.load(Path(CACHES["HC18"]) / "frames.npz", allow_pickle=True)
            spacing = np.asarray(fzh["spacing"], float)[Lt["row"]]; hc = np.asarray(fzh["published_circumference_mm"], float)[Lt["row"]]
            for j in range(10):
                x = Pown.u[:, j]
                out.append({"direction": j + 1, "pixel_size_spearman": spearman(x, spacing)[0], "pixel_size_r2": lin_r2(spacing, x),
                            "hc_mm_spearman": spearman(x, hc)[0], "hc_mm_r2": lin_r2(hc, x)})
        else:
            pt = Lt["patient"]; pp = [rng.permutation(len(pt)) for _ in range(nperm)]
            for j in range(10):
                x = Pown.u[:, j]
                nul = [eta2(x, pt[q]) for q in pp]
                out.append({"direction": j + 1, "eta2_plane": eta2(x, Lt["plane"]), "eta2_patient": eta2(x, pt),
                            "eta2_patient_permutation_mean": float(np.mean(nul)), "eta2_patient_permutation_p95": float(np.percentile(nul, 95))})
        rec[cohort.lower()] = {"n_images": int(len(Lt["path"])), "cache": str(CACHES[cohort]), "own_shared_first_ten": out,
                               "method": "the cohort's own shared directions (own standardiser, 150 components and panel SVD on all its rows)"}
        log("  %s first ten: %s" % (cohort, "; ".join(",".join("%.2f" % v for k, v in r.items() if k != "direction" and "permutation" not in k) for r in out[:4])))
        del blocks, Pown; gc.collect()
    rec["provenance"] = provenance({"seconds": round(time.time() - t0, 1)})
    write_record("night13_content", rec)
    log("CONTENT_DONE")


# ============================================================================================ local
def cmd_local(a):
    t0 = time.time()
    fp = fp_context()
    head = load_head()
    assert np.array_equal(head["row"], fp["L"]["row"])
    fr, finfo = folds_of(fp["patient"])
    nfold = int(fr.max()) + 1
    names = list(PANEL) if not SMOKE else ["FetalCLIP", "MOFO"]
    rec = {"item": "5. records for the local calculations of 13 November", "status": STATUS, "folds": finfo}
    # (a) out-of-fold reproduction of the first two directions shared by the other fifteen
    repro = {}
    for e in names:
        others = [x for x in PANEL if x != e]
        pred = np.full((len(fr), 2), np.nan); targ = np.full((len(fr), 2), np.nan)
        for f in range(nfold):
            held = fr == f
            Pf = Panel({x: fp["views"][x][~held] for x in others}, order=others)
            ytr = Pf.u[:, :2]
            yte = Pf.coords({x: fp["views"][x][held] for x in others}, np.arange(2))
            # the sign of an SVD direction is arbitrary per fold; it is fixed by the fold's own fit, and
            # train and test coordinates share it, so no alignment across folds is needed for a correlation per fold
            for j in range(2):
                m = ridge().fit(fp["views"][e][~held], ytr[:, j])
                pred[held, j] = m.predict(fp["views"][e][held]); targ[held, j] = yte[:, j]
        per_fold = {"direction_%d" % (j + 1): [float(np.corrcoef(pred[fr == f, j], targ[fr == f, j])[0, 1]) for f in range(nfold)] for j in range(2)}
        repro[e] = {k: {"mean_over_folds": float(np.mean(v)), "per_fold": v} for k, v in per_fold.items()}
        log("  %-13s reproduces shared-by-others dir1 r %.3f dir2 r %.3f" % (e, repro[e]["direction_1"]["mean_over_folds"], repro[e]["direction_2"]["mean_over_folds"]))
    rec["a_reproduction_of_directions_shared_by_the_other_15"] = {
        "per_encoder": repro,
        "method": "per fold: panel SVD of the other 15 on the training rows (leave-one-out consensus); the test rows expressed in its directions 1 and 2 (scaled as U); ridge from the held-out encoder's 150 components to each direction on the training rows; Pearson correlation of prediction and target on the test rows, per fold, then the mean over folds (the SVD sign is fixed within a fold)"}
    # (b) head circumference in mm: via model pixels and the recorded scale, against direct
    rd = str(head["chosen_reading"])
    ok = np.isfinite(head["hc_model224_px"]) & np.isfinite(head["scale_model224_px_per_mm_%s_reading" % rd])
    scale = head["scale_model224_px_per_mm_%s_reading" % rd]
    hc_px = head["hc_model224_px"]; hc_mm = hc_px / scale
    hc_res = {}
    fold_panels = {f: Panel({x: fp["views"][x][fr != f] for x in PANEL}) for f in range(nfold)}
    for e in names + ["shared_34_panel"]:
        p_px = np.full(len(fr), np.nan); p_mm = np.full(len(fr), np.nan)
        for f in range(nfold):
            held = fr == f; tr = ok & ~held; te = ok & held
            if e == "shared_34_panel":
                Pf = fold_panels[f]
                Xall = Pf.coords(fp["views"], np.arange(D_SHARED))
            else:
                Xall = fp["views"][e]
            p_px[te] = ridge().fit(Xall[tr], hc_px[tr]).predict(Xall[te])
            p_mm[te] = ridge().fit(Xall[tr], hc_mm[tr]).predict(Xall[te])
        via = p_px / scale
        hc_res[e] = {"hc_model_px_r2": patient_boot(hc_px[ok], p_px[ok], fp["patient"][ok], r2),
                     "hc_mm_via_model_px_and_scale_r2": patient_boot(hc_mm[ok], via[ok], fp["patient"][ok], r2),
                     "hc_mm_direct_r2": patient_boot(hc_mm[ok], p_mm[ok], fp["patient"][ok], r2)}
        log("  %-15s HC px %.3f | mm via px %.3f | mm direct %.3f" % (e, hc_res[e]["hc_model_px_r2"]["value"], hc_res[e]["hc_mm_via_model_px_and_scale_r2"]["value"], hc_res[e]["hc_mm_direct_r2"]["value"]))
    rec["b_head_circumference_mm_via_pixels_vs_direct"] = {
        "results": hc_res, "n_rows": int(ok.sum()), "pixel_size_reading": rd,
        "method": "head images with a recorded pixel size and mask; target HC in model pixels (side 224) and HC in mm = HC px / scale; ridge (%s) out of fold; 'via' converts the pixel prediction to mm with the recorded scale; shared_34_panel = the fold's training-panel directions 1..34" % RIDGE_METHOD}
    # (c) agreement of the 120 pairs by objective and by pretraining domain
    from representation_analysis.encoders import registry
    obj = {e: registry.get(e).objective for e in PANEL}; dom = {e: registry.get(e).domain for e in PANEL}
    e3 = json.loads((S / "results_biometric_v2/e3_pin1062.json").read_text())
    rng = np.random.default_rng(0)
    tab = {}
    for grouping, lab in (("objective", obj), ("domain", dom)):
        tab[grouping] = {}
        for m in ("debiased_cka", "procrustes", "mutual_knn", "cknna"):
            cells = e3["measures"][m]["cells"]
            keys = list(cells); vals = np.array([cells[k]["calibrated"] for k in keys])
            same = np.array([lab[k.split("|")[0]] == lab[k.split("|")[1]] for k in keys])
            diff = float(vals[same].mean() - vals[~same].mean())
            null = []
            enc = list(PANEL)
            for _ in range(2000):
                perm = dict(zip(enc, rng.permutation([lab[x] for x in enc])))
                s2 = np.array([perm[k.split("|")[0]] == perm[k.split("|")[1]] for k in keys])
                if s2.all() or (~s2).all():
                    continue
                null.append(vals[s2].mean() - vals[~s2].mean())
            null = np.array(null)
            tab[grouping][m] = {"n_same": int(same.sum()), "n_different": int((~same).sum()),
                                "mean_calibrated_same": float(vals[same].mean()), "mean_calibrated_different": float(vals[~same].mean()),
                                "difference": diff, "permutation_p_two_sided": float((np.abs(null) >= abs(diff)).mean()),
                                "raw_same": float(np.mean([cells[k]["raw"] for k, s in zip(keys, same) if s])),
                                "raw_different": float(np.mean([cells[k]["raw"] for k, s in zip(keys, same) if not s]))}
            log("  %s %-13s same %.3f (%d) diff %.3f (%d) p %.3f" % (grouping, m, tab[grouping][m]["mean_calibrated_same"], same.sum(),
                                                                tab[grouping][m]["mean_calibrated_different"], (~same).sum(), tab[grouping][m]["permutation_p_two_sided"]))
    rec["c_agreement_by_objective_and_domain"] = {
        "table": tab, "labels_objective": obj, "labels_domain": dom, "source": "results_biometric_v2/e3_pin1062.json",
        "source_sha256": sha_file(S / "results_biometric_v2/e3_pin1062.json"),
        "method": "labels from representation_analysis/encoders/registry.py (objective, domain); mean calibrated value over same-label and different-label pairs; two-sided permutation p over 2,000 relabellings of the 16 encoders (labels shuffled across encoders, keeping the label counts)"}
    rec["provenance"] = provenance({"seconds": round(time.time() - t0, 1)})
    write_record("night13_local", rec)
    log("LOCAL_DONE")


def main():
    global SMOKE, BOOT
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("headtable", "transfer", "nonshared", "rbfcka", "content", "local"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--head-rule", choices=("all_labels", "skull"), default="all_labels")
    a = ap.parse_args()
    SMOKE = a.smoke
    globals()["HEAD_RULE"] = a.head_rule
    if a.head_rule == "skull" and a.cmd not in ("headtable", "nonshared", "content", "local"):
        raise SystemExit("REFUSING: %s does not use the head table" % a.cmd)
    BOOT = 50 if SMOKE else 2000
    from representation_analysis.config import Config
    Config().apply_threads()
    log("night13 %s head_rule=%s smoke=%s host=%s job=%s commit=%s" % (a.cmd, HEAD_RULE, SMOKE, socket.gethostname(), os.environ.get("SLURM_JOB_ID"), git_commit()))
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
