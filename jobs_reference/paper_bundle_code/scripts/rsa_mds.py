#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Second-order RSA over forty representations, and an MDS on it.

**Why RSA is a different question from the three measures already on the map.** CKA is a centred
kernel alignment dominated by the top-variance directions; mutual k-NN counts shared NEAREST
NEIGHBOURS and is purely local; Procrustes measures shape after an optimal rotation. RSA compares
the FULL stimulus-by-stimulus distance structure through a RANK correlation, so it is invariant to
any monotonic rescaling of distance and weights near and far pairs alike. If the populations fail
to separate under the other three but separate under RSA, the difference is the global rank
structure -- and if they fail under RSA too, the weak clustering is a property of the data.

**The construction, which is the standard one.** Per model, an RDM over a sample of stimuli:
`1 - Pearson correlation` between each pair of stimulus representation vectors. Then the model-by-
model similarity is the SPEARMAN correlation between the upper triangles of two RDMs. This is the
second-order RSA of Kriegeskorte et al. 2008 and it is what the model-comparison MDS in that
literature is built on.

**Why the project's existing RSA could not be reused.** `Similarity.rdm_upper` builds an RDM
between CATEGORY CENTROIDS -- six planes give fifteen entries, which is far too few to correlate
forty models against each other without enormous noise. A stimulus-level RDM at the default sample
gives over a million entries per model.

**The representations are CACHED on first build.** Pooling thirty-two dense maps takes the better
part of an hour, and every future measure over the same forty models should cost seconds rather
than repeating it. The cache records the row set it was built on and REFUSES to be reused against
a different one.

**Metric MDS, not non-metric.** Measured on this data: non-metric SMACOF reached a Shepard rank
correlation of 0.135 where metric SMACOF reached 0.902 on the identical dissimilarity. The
rank-only objective collapses here. Classical PCoA is reported beside it because it states how much
variance two dimensions actually capture.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
from pathlib import Path

import numpy as np

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
VIEW_WIDTH = 150
TRUNCATION_RANKS = (2, 4, 8)
OBJECTIVE_COLOUR = {
    "self-distillation": "#1f4e79", "language-image": "#2e7d32",
    "supervised-classification": "#c0504d", "masked-image": "#7b4fa0",
    "segmentation": "#e08214", "denoising": "#555555", "pixel-reconstruction": "#1f4e79"}
MARKER = {"panel": "o", "autoencoder": "D", "twin": "v", "truncated": "*"}


def resolve_twin(dense: Path, name: str) -> Path:
    matches = sorted(dense.glob("%s-random_s*_final.npy" % name))
    if len(matches) != 1:
        raise SystemExit("REFUSING: %d twin cells for %s" % (len(matches), name))
    return matches[0]


def mean_pool(path: Path, rows: np.ndarray, batch: int = 512) -> np.ndarray:
    block = np.load(path, mmap_mode="r")
    out = np.zeros((len(rows), block.shape[3]), dtype=np.float32)
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        out[start:start + batch] = np.asarray(block[chunk], dtype=np.float32).mean(axis=(1, 2))
    del block
    return out


def rdm_upper(matrix: np.ndarray) -> np.ndarray:
    """Upper triangle of the 1 - Pearson correlation RDM over stimuli."""
    centred = matrix - matrix.mean(axis=1, keepdims=True)
    norms = np.clip(np.linalg.norm(centred, axis=1, keepdims=True), 1e-12, None)
    unit = centred / norms
    correlation = unit @ unit.T
    return (1.0 - correlation)[np.triu_indices(len(matrix), k=1)].astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--ladder", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--cache", default=None,
                    help="npz of the forty pooled representations. Built if absent, reused if "
                         "present, and REFUSED if it was built on a different row set.")
    ap.add_argument("--stimuli", type=int, default=1500,
                    help="stimuli sampled for the RDM. 1500 gives 1,124,250 RDM entries per "
                         "model, which is ample; the full 4,878 would give 11.9 million and buy "
                         "nothing but time.")
    ap.add_argument("--truncate", nargs="*", default=["DINOv2", "SAM"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.encoders import registry
    from representation_analysis.space import ReleaseSpace

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    stored = np.load(Path(args.labels), allow_pickle=True)
    patient = stored["patient"][keep]
    dense = Path(args.dense)
    ladder = json.loads(Path(args.ladder).read_text())
    ladder_dir = Path(args.ladder).parent
    rungs = sorted(int(key) for key in ladder["rungs"])

    rng_split = np.random.default_rng(0)
    patients = np.unique(patient)
    shuffled = rng_split.permutation(patients)
    cut = int(round(ladder.get("train_share", 0.6) * len(shuffled)))
    train_patients = set(shuffled[:cut].tolist())
    analysis = np.flatnonzero(np.array([p not in train_patients for p in patient]))
    if len(analysis) != ladder["n_analysis_frames"]:
        raise SystemExit("REFUSING: rebuilt %d analysis rows, the ladder recorded %d"
                         % (len(analysis), ladder["n_analysis_frames"]))

    builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
    cache_path = Path(args.cache) if args.cache else None
    models: dict = {}
    meta: dict = {}

    def objective_of(name: str) -> str | None:
        try:
            return str(registry.get(name).objective)
        except Exception:  # noqa: BLE001
            return None

    if cache_path is not None and cache_path.exists():
        with np.load(cache_path, allow_pickle=True) as store:
            cached_rows = np.asarray(store["analysis_rows"])
            if not np.array_equal(cached_rows, analysis):
                raise SystemExit("REFUSING: %s was built on a different row set (%d rows against "
                                 "%d); reusing it would silently compare two populations"
                                 % (cache_path, len(cached_rows), len(analysis)))
            for key in store.files:
                if key.startswith("model/"):
                    models[key[6:]] = np.asarray(store[key])
            meta = json.loads(str(store["meta"]))
        print("reused %d pooled representations from %s" % (len(models), cache_path), flush=True)
    else:
        for name in ENCODERS:
            for population in ("panel", "twin"):
                path = (dense / ("%s_final.npy" % name) if population == "panel"
                        else resolve_twin(dense, name))
                label = name if population == "panel" else "%s~" % name
                pooled = mean_pool(path, analysis)
                models[label] = builder.build(path.name[:-len("_final.npy")],
                                              pooled).unwhitened.astype(np.float32)
                meta[label] = {"population": population, "encoder": name,
                               "objective": objective_of(name)}
                del pooled
                gc.collect()
            print("  pooled %s and its twin" % name, flush=True)
        for rung in rungs:
            label = "AE%d" % rung
            models[label] = builder.build(
                label, np.load(ladder_dir / ("E_AE%d.npy" % rung))[analysis]
            ).unwhitened.astype(np.float32)
            meta[label] = {"population": "autoencoder", "encoder": label,
                           "objective": "pixel-reconstruction"}
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, analysis_rows=analysis,
                                meta=json.dumps(meta),
                                **{("model/%s" % k): v for k, v in models.items()})
            print("  cached %d representations to %s" % (len(models), cache_path), flush=True)

    # ---- the rank-truncated reference series, as on the Procrustes map ----
    for name in args.truncate:
        matrix = models[name]
        centred = matrix - matrix.mean(0, keepdims=True)
        left, singular, _ = np.linalg.svd(centred, full_matrices=False)
        for rank in TRUNCATION_RANKS:
            if rank >= matrix.shape[1]:
                continue
            label = "%s|%d" % (name, rank)
            models[label] = (left[:, :rank] * singular[:rank]).astype(np.float32)
            meta[label] = {"population": "truncated", "encoder": name,
                           "objective": meta[name]["objective"], "truncated_rank": rank}

    labels = list(models)
    rng = np.random.default_rng(args.seed)
    sample = np.sort(rng.choice(len(analysis), size=min(args.stimuli, len(analysis)),
                                replace=False))
    entries = len(sample) * (len(sample) - 1) // 2
    print("\n%d models; RDMs over %d stimuli = %d entries each"
          % (len(labels), len(sample), entries), flush=True)

    # ---- RDMs, then RANKED once per model: Spearman is then a Pearson on the ranks ----
    #
    # Ranking inside the pair loop would sort a million-entry vector 780 times over instead of 40.
    from scipy.stats import rankdata
    ranked: dict = {}
    for label in labels:
        upper = rdm_upper(models[label][sample])
        values = rankdata(upper).astype(np.float32)
        values -= values.mean()
        values /= np.clip(np.linalg.norm(values), 1e-12, None)
        ranked[label] = values
        del upper
        gc.collect()
    print("  ranked %d RDMs" % len(ranked), flush=True)

    size = len(labels)
    index = {label: position for position, label in enumerate(labels)}
    similarity = np.eye(size)
    for first, second in itertools.combinations(labels, 2):
        value = float(np.dot(ranked[first], ranked[second]))
        similarity[index[first], index[second]] = value
        similarity[index[second], index[first]] = value
    dissimilarity = 1.0 - similarity
    np.fill_diagonal(dissimilarity, 0.0)

    record = {"design": __doc__, "labels": labels, "meta": meta,
              "n_models": size, "n_stimuli": int(len(sample)), "rdm_entries": int(entries),
              "similarity": similarity.tolist(),
              "construction": "RDM = 1 - Pearson correlation between stimulus representation "
                              "vectors; model-by-model similarity = Spearman between RDM upper "
                              "triangles (second-order RSA, Kriegeskorte et al. 2008)"}

    # ---- embeddings ----
    from sklearn.manifold import MDS
    from scipy.stats import spearmanr

    def score(coordinates: np.ndarray) -> dict:
        upper = np.triu_indices(size, 1)
        embedded = np.linalg.norm(coordinates[upper[0]] - coordinates[upper[1]], axis=1)
        target = dissimilarity[upper]
        scale = float((target * embedded).sum() / (embedded ** 2).sum())
        return {"stress_1": float(np.sqrt(((target - scale * embedded) ** 2).sum()
                                          / (target ** 2).sum())),
                "shepard": float(spearmanr(target, embedded)[0])}

    squared = dissimilarity ** 2
    centring = np.eye(size) - np.ones((size, size)) / size
    gram = -0.5 * centring @ squared @ centring
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    positive = values[values > 0]
    pcoa = vectors[:, :2] * np.sqrt(values[:2].clip(min=0))
    embeddings = {"classical": {"coordinates": pcoa,
                                "variance_explained": float(values[:2].clip(min=0).sum()
                                                            / positive.sum())}}
    for method, metric in (("metric_smacof", True), ("nonmetric", False)):
        model = MDS(n_components=2, dissimilarity="precomputed", random_state=args.seed,
                    n_init=8, max_iter=600, metric=metric, normalized_stress=not metric)
        embeddings[method] = {"coordinates": model.fit_transform(dissimilarity)}
    for method, block in embeddings.items():
        block.update(score(block["coordinates"]))
        print("  %-14s stress-1 %.4f  Shepard %+.4f%s"
              % (method, block["stress_1"], block["shepard"],
                 "  variance explained %.3f" % block["variance_explained"]
                 if "variance_explained" in block else ""), flush=True)
    record["embeddings"] = {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv)
                                for kk, vv in v.items()} for k, v in embeddings.items()}

    # ---- does RSA separate the populations better than the earlier measures? ----
    groups = {}
    for population in ("panel", "autoencoder", "twin"):
        members = [index[label] for label in labels if meta[label]["population"] == population]
        if len(members) > 1:
            within = [similarity[i, j] for i, j in itertools.combinations(members, 2)]
            others = [index[label] for label in labels
                      if meta[label]["population"] != population
                      and meta[label]["population"] != "truncated"]
            between = [similarity[i, j] for i in members for j in others]
            groups[population] = {"within_mean": float(np.mean(within)),
                                  "between_mean": float(np.mean(between)),
                                  "separation": float(np.mean(within) - np.mean(between)),
                                  "n_within": len(within), "n_between": len(between)}
    record["population_separation"] = groups
    print("\n  population separation in RSA similarity (within minus between):")
    for population, block in groups.items():
        print("    %-12s within %.4f  between %.4f  separation %+.4f"
              % (population, block["within_mean"], block["between_mean"], block["separation"]))

    best = max(("classical", "metric_smacof", "nonmetric"),
               key=lambda m: embeddings[m]["shepard"])
    record["best_method"] = best

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    figure, axis = plt.subplots(figsize=(6.6, 5.6), constrained_layout=True)
    coordinates = np.asarray(embeddings[best]["coordinates"])
    for position, label in enumerate(labels):
        info = meta[label]
        colour = OBJECTIVE_COLOUR.get(info.get("objective"), "0.45")
        filled = info["population"] != "twin"
        axis.scatter(coordinates[position, 0], coordinates[position, 1],
                     marker=MARKER[info["population"]], s=58 if filled else 42,
                     facecolor=colour if filled else "white", edgecolor=colour,
                     linewidth=1.0, zorder=3)
        if info["population"] in ("autoencoder", "truncated"):
            axis.annotate(label, xy=coordinates[position], xytext=(4, 4),
                          textcoords="offset points", fontsize=5.8, color="0.25")
    axis.set_title("second-order RSA\nstress-1 %.3f, Shepard rho %.3f"
                   % (embeddings[best]["stress_1"], embeddings[best]["shepard"]), fontsize=9)
    axis.set_xticks([])
    axis.set_yticks([])
    out = Path(args.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_mds_rsa.%s" % extension), bbox_inches="tight")
    plt.close(figure)

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s and fig_mds_rsa" % args.out)
    print("RSA_MDS_DONE")


if __name__ == "__main__":
    main()
