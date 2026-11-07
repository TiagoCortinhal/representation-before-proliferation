# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Head masks and pixel spacing on the brain plane, mapped onto the cohort's own row order.

The annotations are Alzubaidi et al., *Data in Brief* 51 (2023) 109708,
doi:10.1016/j.dib.2023.109708, CC BY 4.0: four COCO exports and one ``*-Pixel-Size.csv`` per
sub-plane. **They are not an external cohort.** Every ``Trans-*`` filename is a frame this project
already embeds, so what they add is a pixel-level head mask and a millimetre scale for frames that
already have a row in the cache, and the only honest way to use them is through that row index.

**The row set is the thing this module exists to get right, and the ported script had it wrong.**
A frame can appear in a COCO export without carrying a Brain polygon, because CSP and LV ship as
bounding boxes only. Selecting on image presence gives 2,717 cohort rows; selecting on a decodable
Brain segmentation gives 2,677. The 40-row difference is not a rounding detail: ``head_window`` is
a square inside the Brain mask centred on its centroid and the M4 circumference is an ellipse
fitted to that same mask, so for those 40 rows both quantities are undefined, with no criterion
attached and no per-scanner drop to report. Thirty-five of the 40 are Aloka, 6.7% of its masked
frames, and Aloka is already the weakest arm.

**The row set is 2,677.** Tiago settled it: the B1 and M-series row set is the mask-bearing one,
which is the only set on which both quantities are defined. :meth:`HeadMasks.rows` still returns
both, because the 2,717 set is what `block_m_rows.npy` held until now and work keyed to it has to
be identifiable rather than silently re-pointed, but `mask_bearing` is the default and a result
file states which it used.

Nothing here reads an embedding, so it runs on CPU and depends on no extraction.
"""

from __future__ import annotations

import collections
import csv
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...config import Config

SUB_PLANES = ("Trans-thalamic", "Trans-cerebellum", "Trans-ventricular")

ANNOTATION_GRID = (959, 661)
"""Width and height every COCO record declares. One grid for all three scanners, which is why
field of view is a constant multiple of the millimetre figure rather than a second covariate."""

DOWNSAMPLE = 32
"""Side of the block-mean grid the silhouette probes see. The same 32 the text-mask silhouette
probe used, so the head number is comparable to the published 0.965 chance-corrected."""

BRAIN = "Brain"


def png_size(path) -> tuple:
    """Width and height out of the PNG IHDR, without decoding the image."""
    with open(path, "rb") as handle:
        header = handle.read(26)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG: %s" % path)
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def decode_uncompressed_rle(segmentation: dict) -> np.ndarray:
    """Decode COCO's uncompressed RLE: ``counts`` as a list of runs, column-major, zeros first.

    pycocotools is not in the pinned environment and is not needed for this form. The run total is
    asserted against the declared size, so a malformed record fails loudly rather than producing a
    mask shifted by one run, which no downstream check would catch.
    """
    height, width = segmentation["size"]
    counts = segmentation["counts"]
    total = int(sum(counts))
    if total != height * width:
        raise ValueError("run total %d != %d x %d" % (total, height, width))
    flat = np.zeros(total, dtype=np.uint8)
    position, value = 0, 0
    for run in counts:
        if value:
            flat[position:position + run] = 1
        position += run
        value ^= 1
    return flat.reshape((height, width), order="F")


def warp_to_native(mask: np.ndarray, native: tuple) -> np.ndarray:
    """Nearest-neighbour inverse of the authors' resize, back onto the native frame size.

    Nearest neighbour rather than an interpolation because the target is a binary label and any
    smoothing invents boundary pixels. The mask is indexed, not resampled, so the operation is
    exact and needs no image library.
    """
    width, height = native
    grid_height, grid_width = mask.shape
    rows = np.minimum((np.arange(height) * grid_height) // height, grid_height - 1)
    cols = np.minimum((np.arange(width) * grid_width) // width, grid_width - 1)
    return mask[np.ix_(rows, cols)]


def block_mean(mask: np.ndarray, side: int = DOWNSAMPLE) -> np.ndarray:
    """Block-mean downsample of a binary mask, cropping rather than padding the remainder.

    Block mean so a thin boundary contributes partial occupancy instead of vanishing; cropped
    because a constant pad border is itself informative about the grid, and the whole point of the
    silhouette probe is that only the outline is available to it.
    """
    height, width = mask.shape
    block_h, block_w = height // side, width // side
    usable = mask[:block_h * side, :block_w * side].astype(np.float32)
    return usable.reshape(side, block_h, side, block_w).mean(axis=(1, 3))


def ellipse(mask: np.ndarray) -> dict:
    """Head circumference from an ellipse fitted to the mask by second central moments.

    For a filled ellipse the covariance eigenvalues are ``a^2/4`` and ``b^2/4``, so each semi-axis
    is twice a square root. The perimeter is Ramanujan's approximation, the house convention,
    accurate to better than 1e-5 at the eccentricities a fetal head presents.
    """
    rows, cols = np.nonzero(mask)
    if rows.size < 20:
        return {}
    eigenvalues = np.linalg.eigvalsh(np.cov(np.vstack([cols, rows]).astype(np.float64)))
    if eigenvalues.min() <= 0:
        return {}
    major = 2.0 * math.sqrt(float(eigenvalues[1]))
    minor = 2.0 * math.sqrt(float(eigenvalues[0]))
    perimeter = math.pi * (3.0 * (major + minor)
                           - math.sqrt((3.0 * major + minor) * (major + 3.0 * minor)))
    return {"circumference_px": perimeter, "semi_major_px": major, "semi_minor_px": minor,
            "area_px": int(mask.sum()),
            "area_share_of_frame": float(mask.sum()) / float(mask.size),
            "centroid_xy": [float(cols.mean()), float(rows.mean())]}


@dataclass
class Annotation:
    """One annotated frame: its mask-derived geometry and where it sits in the cohort."""

    name: str
    sub_plane: str
    has_brain_mask: bool
    cache_row: int | None = None
    machine: str | None = None
    patient: str | None = None
    mm_per_px: float | None = None
    native: tuple | None = None
    geometry: dict | None = None
    circumference_px_native: float | None = None
    silhouette: np.ndarray | None = None

    @property
    def in_cohort(self) -> bool:
        return self.cache_row is not None

    def record(self) -> dict:
        out = {"name": self.name, "sub_plane": self.sub_plane,
               "has_brain_mask": self.has_brain_mask, "cache_row": self.cache_row,
               "machine": self.machine, "patient": self.patient, "mm_per_px": self.mm_per_px,
               "native": list(self.native) if self.native else None,
               "circumference_px_native": self.circumference_px_native}
        out.update(self.geometry or {})
        return out


@dataclass
class RowSet:
    """One definition of the block-M row set, with the counts that distinguish it from the other."""

    name: str
    criterion: str
    rows: np.ndarray
    by_scanner: dict

    def describe(self) -> dict:
        return {"definition": self.name, "criterion": self.criterion, "n": int(self.rows.size),
                "by_scanner": self.by_scanner, "checksum_row_sum": int(self.rows.sum())}


class HeadMasks:
    """The Alzubaidi annotations, read onto the cohort's row order and probed on outline alone."""

    def __init__(self, config: Config | None = None, annotations: Path | str | None = None):
        self.config = config or Config()
        self.root = Path(annotations) if annotations else (
            self.config.paths.data / "Large-Scale_Fetal_Head_Biometry")

    # ---- inputs ----------------------------------------------------------------------------

    def fetal_planes_csv(self, path: Path | str | None = None) -> dict:
        """The public per-image metadata table, keyed by image name."""
        path = Path(path) if path else self.root / "FETAL_PLANES_DB_data.csv"
        out = {}
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle, delimiter=";"):
                out[row["Image_name"]] = {
                    "patient": row["Patient_num"].strip(), "plane": row["Plane"].strip(),
                    "brain_plane": row["Brain_plane"].strip(),
                    "operator": row["Operator"].strip(), "machine": row["US_Machine"].strip(),
                    # The shipped header carries a trailing space on this one column.
                    "train": next(v for k, v in row.items() if k.strip() == "Train").strip()}
        return out

    def pixel_sizes(self) -> dict:
        """Millimetres per pixel per frame, pooled over the three sub-plane CSVs.

        Matched case-insensitively on purpose: the shipped tree has
        ``Trans-thalamic/Trans-Thalamic-Pixel-Size.csv``, so a case-sensitive glob silently reads
        two CSVs instead of three and drops a whole sub-plane's scale without failing.
        """
        out = {}
        for path in sorted(self.root.glob("*/*.csv")):
            if "pixel-size" not in path.name.lower():
                continue
            with open(path, newline="") as handle:
                rows = list(csv.reader(handle))
            for row in rows[1:]:
                if len(row) >= 2 and row[1].strip():
                    out[Path(row[0]).stem] = float(row[1])
        return out

    def native_sizes(self) -> dict:
        """Native size per image, from the ``*-orginal-size`` PNG headers. The typo is theirs."""
        out = {}
        for directory in sorted(self.root.glob("*-orginal-size")):
            for path in sorted(directory.glob("*.png")):
                try:
                    out[path.stem] = png_size(path)
                except Exception:  # a bad header is a miss, not a crash
                    continue
        return out

    # ---- the annotations ---------------------------------------------------------------------

    def read(self, row_of_name: dict, metadata: dict) -> tuple:
        """Every annotated frame in the three ``Trans-*`` exports, mask-bearing or not.

        Frames WITHOUT a Brain polygon are kept in the list with ``has_brain_mask`` false rather
        than dropped, because the difference between the two row sets is exactly this population
        and a reader cannot audit a drop they cannot see.
        """
        pixel = self.pixel_sizes()
        native = self.native_sizes()
        found: dict = {}
        bbox_only: collections.Counter = collections.Counter()
        failures, grids = [], collections.Counter()

        for sub_plane in SUB_PLANES:
            document = json.loads((self.root / "JSON_COCO" / ("%s.json" % sub_plane)).read_text())
            categories = {c["id"]: c["name"] for c in document["categories"]}
            name_of = {i["id"]: Path(i["file_name"]).stem for i in document["images"]}
            for image in document["images"]:
                grids[(image["width"], image["height"])] += 1
                stem = Path(image["file_name"]).stem
                found.setdefault(stem, Annotation(stem, sub_plane, False))
            for annotation in document["annotations"]:
                name = name_of[annotation["image_id"]]
                category = categories.get(annotation["category_id"])
                segmentation = annotation.get("segmentation")
                if category != BRAIN or not isinstance(segmentation, dict):
                    bbox_only[category] += 1
                    continue
                try:
                    mask = decode_uncompressed_rle(segmentation)
                except ValueError as error:
                    failures.append({"name": name, "error": str(error)})
                    continue
                geometry = ellipse(mask)
                if not geometry:
                    failures.append({"name": name, "error": "degenerate mask"})
                    continue
                record = found[name]
                record.has_brain_mask = True
                record.geometry = geometry
                record.silhouette = block_mean(mask).ravel()
                record.native = native.get(name)
                record.mm_per_px = pixel.get(name)
                if record.native is not None:
                    warped = ellipse(warp_to_native(mask, record.native))
                    record.circumference_px_native = warped.get("circumference_px")

        for name, record in found.items():
            record.cache_row = row_of_name.get(name)
            record.machine = metadata.get(name, {}).get("machine")
            record.patient = metadata.get(name, {}).get("patient")

        summary = {"declared_image_grids": {str(k): v for k, v in grids.items()},
                   "images_in_exports": len(found),
                   "with_brain_mask": sum(1 for r in found.values() if r.has_brain_mask),
                   "without_brain_mask": sum(1 for r in found.values() if not r.has_brain_mask),
                   "without_brain_mask_by_sub_plane": dict(collections.Counter(
                       r.sub_plane for r in found.values() if not r.has_brain_mask)),
                   "non_brain_or_bbox_only_annotations": dict(bbox_only),
                   "decode_failures": failures,
                   "bbox_note": "CSP and LV carry no polygon in these COCO exports, so a frame "
                                "can be annotated without ever receiving a Brain mask. That is "
                                "what separates the two row sets below."}
        return found, summary

    # ---- the two row sets ----------------------------------------------------------------------

    def rows(self, found: dict, scanner_of_row: np.ndarray) -> dict:
        """Both candidate row sets, side by side, with their per-scanner counts.

        ``image_present`` reproduces the row set ``m1_mapping.py`` wrote, verified equal to the
        stored file element for element, and is kept so that work already keyed to it can be
        identified rather than silently re-pointed. ``mask_bearing`` is the settled row set and
        the only one on which ``head_window`` and the M4 ellipse are defined.
        """
        def build(name, criterion, predicate):
            rows = np.array(sorted(r.cache_row for r in found.values()
                                   if r.in_cohort and predicate(r)), dtype=np.int64)
            counts = collections.Counter(scanner_of_row[rows].tolist())
            return RowSet(name, criterion, rows, dict(sorted(counts.items())))

        present = build("image_present",
                        "the frame appears in a Trans-* COCO export and has a cohort cache row",
                        lambda r: True)
        bearing = build("mask_bearing",
                        "the frame additionally carries a decodable, non-degenerate Brain mask",
                        lambda r: r.has_brain_mask)
        extra = np.setdiff1d(present.rows, bearing.rows)
        return {"image_present": present.describe(), "mask_bearing": bearing.describe(),
                "sets": {"image_present": present, "mask_bearing": bearing},
                "maskless_rows_in_image_present": {
                    "n": int(extra.size),
                    "by_scanner": dict(sorted(collections.Counter(
                        scanner_of_row[extra].tolist()).items())),
                    "consequence": "head_window and the M4 ellipse are undefined on these rows. "
                                   "They are an absent-mask drop with no criterion attached, not "
                                   "a square-does-not-fit drop, and must not be reported as one."}}

    def masks_on_grid(self, found: dict, rows) -> dict:
        """Full Brain masks on the annotation grid, keyed by cohort row.

        Re-decoded rather than cached by :meth:`read`, which keeps only the 32x32 silhouette and
        the ellipse: holding 2,677 masks at 959 x 661 as uint8 is 1.7 GB, and the only consumers
        that need the full resolution are the window placement and its check, both of which run
        once. The RLE decode is cheap next to that.
        """
        wanted = {int(row) for row in rows}
        by_row = {record.cache_row: name for name, record in found.items()
                  if record.in_cohort and int(record.cache_row) in wanted}
        out: dict = {}
        for sub_plane in SUB_PLANES:
            document = json.loads((self.root / "JSON_COCO" / ("%s.json" % sub_plane)).read_text())
            categories = {c["id"]: c["name"] for c in document["categories"]}
            name_of = {i["id"]: Path(i["file_name"]).stem for i in document["images"]}
            for annotation in document["annotations"]:
                if categories.get(annotation["category_id"]) != BRAIN:
                    continue
                segmentation = annotation.get("segmentation")
                if not isinstance(segmentation, dict):
                    continue
                name = name_of[annotation["image_id"]]
                record = found.get(name)
                if record is None or not record.in_cohort:
                    continue
                row = int(record.cache_row)
                if row in wanted and row not in out:
                    out[row] = decode_uncompressed_rle(segmentation)
        missing = sorted(wanted - set(out))
        if missing:
            raise KeyError("no Brain mask decoded for %d of the requested rows, first %s"
                           % (len(missing), missing[:5]))
        return out

    def overlays(self, names, path_of_name: dict, out_dir, outline: int = 2) -> list:
        """Warped masks drawn on their own native frames, so the warp can be looked at.

        Every other check on the warp is numeric and all of them can pass while the mask sits in
        the wrong place: ``warp_to_native`` indexes rows and columns independently, so a
        transposed or axis-swapped native size still yields a plausible area, a plausible ellipse
        and a plausible anisotropy. The failure that matters is geometric, and the cheapest
        sufficient check for it is to look.

        The outline is drawn rather than the filled mask, because a filled overlay hides exactly
        the thing being checked -- whether the boundary sits on the skull -- and because at
        Aloka's 0.63 downscale a fill would cover the edge it is meant to expose. Pixels are
        marked where the warped binary mask changes value within ``outline`` pixels, which needs
        no image library and no morphology.

        Returns one record per frame with the geometry worth asserting on, so a reader who cannot
        see the PNGs still gets the numbers that the PNGs are a check on.
        """
        from PIL import Image

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        wanted = {name: None for name in names}
        records = []

        for sub_plane in SUB_PLANES:
            document = json.loads((self.root / "JSON_COCO" / ("%s.json" % sub_plane)).read_text())
            categories = {c["id"]: c["name"] for c in document["categories"]}
            name_of = {i["id"]: Path(i["file_name"]).stem for i in document["images"]}
            for annotation in document["annotations"]:
                name = name_of[annotation["image_id"]]
                if name not in wanted or wanted[name] is not None:
                    continue
                if categories.get(annotation["category_id"]) != BRAIN:
                    continue
                segmentation = annotation.get("segmentation")
                if not isinstance(segmentation, dict):
                    continue
                wanted[name] = decode_uncompressed_rle(segmentation)

        for name in names:
            mask = wanted.get(name)
            source = path_of_name.get(name)
            if mask is None or source is None:
                records.append({"name": name, "drawn": False,
                                "reason": "no mask decoded" if mask is None else "no frame path"})
                continue
            frame = Image.open(source).convert("RGB")
            native = (frame.width, frame.height)
            warped = warp_to_native(mask, native)

            pixels = np.asarray(frame, dtype=np.uint8).copy()
            # Boundary = a pixel whose value differs from a neighbour `outline` away, on either
            # axis. Dilating the difference by the shift is what gives a visible line at Aloka's
            # scale without filling the head.
            edge = np.zeros(warped.shape, dtype=bool)
            edge[:-outline, :] |= warped[:-outline, :] != warped[outline:, :]
            edge[outline:, :] |= warped[:-outline, :] != warped[outline:, :]
            edge[:, :-outline] |= warped[:, :-outline] != warped[:, outline:]
            edge[:, outline:] |= warped[:, :-outline] != warped[:, outline:]
            pixels[edge] = (255, 0, 0)

            destination = out_dir / ("%s.png" % name)
            Image.fromarray(pixels).save(destination)
            rows_hit, cols_hit = np.nonzero(warped)
            records.append({
                "name": name, "drawn": True, "written_to": str(destination),
                "native_size": list(native),
                "annotation_grid": [int(mask.shape[1]), int(mask.shape[0])],
                "mask_area_share_native": round(float(warped.mean()), 5),
                "mask_area_share_annotation_grid": round(float(mask.mean()), 5),
                "bounding_box_native": [int(cols_hit.min()), int(rows_hit.min()),
                                        int(cols_hit.max()), int(rows_hit.max())]
                if rows_hit.size else None,
                "centroid_fraction_of_frame": [round(float(cols_hit.mean() / native[0]), 4),
                                               round(float(rows_hit.mean() / native[1]), 4)]
                if rows_hit.size else None,
                "touches_frame_edge": bool(
                    rows_hit.size and (rows_hit.min() == 0 or cols_hit.min() == 0
                                       or rows_hit.max() == native[1] - 1
                                       or cols_hit.max() == native[0] - 1)),
            })
        return records

    # ---- the grid question ----------------------------------------------------------------------

    def geometry(self, found: dict) -> dict:
        """Per scanner, the native size, the resize anisotropy, and circumference under both grids.

        The masks ship on one grid but the frames do not, so a millimetre figure read off the
        annotation grid and one read off the native grid are different numbers for every scanner
        but Voluson E6, which IS the annotation grid. E6 is the identity case: the hypothesis the
        data support is the one that leaves it unchanged and gives the smaller cross-scanner
        spread. That is a validation of the warp's direction, not a choice between two guesses.
        """
        usable = [r for r in found.values() if r.in_cohort and r.has_brain_mask]
        out = {}
        for machine in sorted({r.machine for r in usable if r.machine}):
            members = [r for r in usable if r.machine == machine]
            natives = collections.Counter(r.native for r in members if r.native)
            scales = [(r.native[0] / ANNOTATION_GRID[0], r.native[1] / ANNOTATION_GRID[1])
                      for r in members if r.native]
            on_grid = [r.geometry["circumference_px"] * r.mm_per_px
                       for r in members if r.mm_per_px]
            on_native = [r.circumference_px_native * r.mm_per_px for r in members
                         if r.mm_per_px and r.circumference_px_native]
            aspects = [n[0] / n[1] for n in natives]
            out[machine] = {
                "n": len(members),
                "native_sizes": {str(k): v for k, v in natives.most_common()},
                "native_aspect_range": [min(aspects), max(aspects)] if aspects else None,
                "annotation_grid_aspect": ANNOTATION_GRID[0] / ANNOTATION_GRID[1],
                "resize_scale_x_median": float(np.median([s[0] for s in scales])) if scales else None,
                "resize_scale_y_median": float(np.median([s[1] for s in scales])) if scales else None,
                "anisotropy_x_over_y": (float(np.median([s[0] / s[1] for s in scales]))
                                        if scales else None),
                "mm_per_px_median": (float(np.median([r.mm_per_px for r in members if r.mm_per_px]))
                                     if any(r.mm_per_px for r in members) else None),
                "circumference_px_median": float(np.median([r.geometry["circumference_px"]
                                                            for r in members])),
                "circumference_mm_on_annotation_grid_median": (float(np.median(on_grid))
                                                               if on_grid else None),
                "circumference_mm_on_native_grid_median": (float(np.median(on_native))
                                                           if on_native else None),
                "head_area_share_median": float(np.median([r.geometry["area_share_of_frame"]
                                                           for r in members]))}
        grid = [v["circumference_mm_on_annotation_grid_median"] for v in out.values()
                if v["circumference_mm_on_annotation_grid_median"]]
        native = [v["circumference_mm_on_native_grid_median"] for v in out.values()
                  if v["circumference_mm_on_native_grid_median"]]
        return {
            "per_machine": out,
            "identity_case_machines": [m for m, v in out.items()
                                       if v["anisotropy_x_over_y"]
                                       and abs(v["anisotropy_x_over_y"] - 1.0) < 0.01
                                       and v["resize_scale_x_median"]
                                       and abs(v["resize_scale_x_median"] - 1.0) < 0.01],
            "cross_machine_spread_mm_on_annotation_grid": (max(grid) - min(grid)) if grid else None,
            "cross_machine_spread_mm_on_native_grid": ((max(native) - min(native))
                                                       if native else None),
            "verdict_rule": "The supported hypothesis leaves the identity-case machine unchanged "
                            "and gives the smaller cross-machine spread. The scale-bar read is "
                            "confirmatory and is produced separately.",
            "anisotropy_warning": "A machine whose native aspect differs from the annotation grid "
                                  "was resized anisotropically, so one scalar millimetre figure "
                                  "cannot describe both axes and its millimetre circumference "
                                  "carries an orientation-dependent error of the reported ratio.",
            "mm_per_px_caveat": "Millimetres per pixel are annotator readings off the burnt-in "
                                "scale graphics, the same screen furniture a_prime removes, with "
                                "an unrecorded annotator error. A measurement with its own noise, "
                                "not DICOM spacing.",
            "field_of_view_caveat": "Every mask is on the same 959-wide grid, so field of view is "
                                    "a constant multiple of the millimetre figure. One covariate."}

    # ---- the probes --------------------------------------------------------------------------

    def probe(self, features, labels, groups, kind: str, folds: int | None = None) -> dict:
        """Patient-grouped cross-validated probe, shaped like the cohort's mask-geometry probe.

        Logistic ``C = 0.1`` deliberately, so the head-silhouette number is comparable with the
        published text-mask 0.965 rather than being a different probe answering a similar
        question.
        """
        from sklearn.linear_model import LogisticRegression, RidgeCV
        from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
        from sklearn.model_selection import GroupKFold, cross_val_predict

        splitter = GroupKFold(n_splits=folds or self.config.probes.folds)
        if kind == "classification":
            predicted = cross_val_predict(
                LogisticRegression(C=self.config.probes.logistic_c, max_iter=5000),
                features, labels, cv=splitter, groups=groups)
            classes = len(set(labels.tolist()))
            balanced = float(balanced_accuracy_score(labels, predicted))
            return {"balanced_accuracy": balanced,
                    "chance_corrected": self.config.probes.corrected(balanced, classes),
                    "classes": classes, "n": int(len(labels))}
        predicted = cross_val_predict(RidgeCV(alphas=np.logspace(-3, 5, 17)),
                                      features, labels, cv=splitter, groups=groups)
        residual = float(((labels - predicted) ** 2).sum())
        total = float(((labels - labels.mean()) ** 2).sum())
        return {"r2": 1.0 - residual / total,
                "mae": float(mean_absolute_error(labels, predicted)),
                "target_sd": float(labels.std()), "n": int(len(labels))}

    def silhouette_probe(self, found: dict, rows: np.ndarray, resampler=None) -> dict:
        """Can the head OUTLINE alone identify the scanner, with no pixel content at all.

        The cohort's text-mask silhouette identifies the scanner at 0.965 chance-corrected, so a
        mask-shaped control cannot be assumed innocent. A high value here does not invalidate a
        crop-window condition, which carries pixels rather than an outline, but it is the floor
        every mask-derived number sits on.
        """
        members = [r for r in found.values()
                   if r.cache_row in set(rows.tolist()) and r.silhouette is not None
                   and r.mm_per_px]
        members.sort(key=lambda r: r.cache_row)
        if len(members) < self.config.probes.min_cell:
            return {"n": len(members), "skipped": "fewer rows than min_cell"}
        silhouettes = np.vstack([r.silhouette for r in members])
        machines = np.array([r.machine for r in members])
        patients = np.array([r.patient for r in members])
        sub_planes = np.array([r.sub_plane for r in members])

        out = {"design": "Binary head masks only, block-mean downsampled to %d x %d, no pixel "
                         "content. Shaped to match the cohort's text-mask probe (logistic C=%.2f, "
                         "patient-grouped) so the number is comparable to the published 0.965."
                         % (DOWNSAMPLE, DOWNSAMPLE, self.config.probes.logistic_c),
               "n": len(members), "features": int(silhouettes.shape[1]),
               "scanner": self.probe(silhouettes, machines, patients, "classification"),
               "sub_plane": self.probe(silhouettes, sub_planes, patients, "classification"),
               "sub_plane_note": "Sub-plane is defined by which structures are visible inside the "
                                 "head, so a head-region condition decoding it is close to "
                                 "tautological. The informative arm is the outside-head window, "
                                 "which should sit at chance."}
        if resampler is not None:
            def statistic(keep):
                keep = np.asarray(keep)
                if len(set(machines[keep].tolist())) < 2:
                    return float("nan")
                return self.probe(silhouettes[keep], machines[keep], patients[keep],
                                  "classification")["chance_corrected"]

            out["scanner_jackknife"] = resampler.over_patients(statistic, patients).as_dict()
        return out

    def floors(self, found: dict, rows: np.ndarray) -> dict:
        """The two circumference floors an encoder has to beat before "it measures the head".

        Depth is set to frame the head, so millimetres per pixel and head size are mechanically
        linked, and the circumference target is derived from the same mask that defines the head
        window. These are not nuisance baselines: without them an encoder circumference result is
        uninterpretable.
        """
        members = [r for r in found.values()
                   if r.cache_row in set(rows.tolist()) and r.silhouette is not None
                   and r.mm_per_px]
        members.sort(key=lambda r: r.cache_row)
        if len(members) < self.config.probes.min_cell:
            return {"n": len(members), "skipped": "fewer rows than min_cell"}
        silhouettes = np.vstack([r.silhouette for r in members])
        patients = np.array([r.patient for r in members])
        circumference = np.array([r.geometry["circumference_px"] for r in members])
        millimetres = np.array([r.mm_per_px for r in members])
        return {
            "circumference_from_silhouette": self.probe(silhouettes, circumference, patients,
                                                        "regression"),
            "circumference_from_mm_per_px_alone": self.probe(millimetres.reshape(-1, 1),
                                                             circumference, patients,
                                                             "regression"),
            "correlation_mm_per_px_with_circumference_px": float(
                np.corrcoef(millimetres, circumference)[0, 1]),
            "correlation_mm_per_px_with_circumference_mm": float(
                np.corrcoef(millimetres, circumference * millimetres)[0, 1]),
            "mediator_note": "Millimetres per pixel is a mediator, not a confound: scanner -> "
                             "depth preset -> sampling density -> pixels. A regression that "
                             "removes it answers the strictly weaker question of whether the "
                             "scanner is readable beyond sampling density."}

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class HeadMasksAnalysis(Analysis):
    """Head masks and pixel spacing on the brain plane, mapped onto the cohort's own row order."""
    name = "head_masks"
    design = "Head masks and pixel spacing on the brain plane, mapped onto the cohort's own row order."
    requires = Requirements(
        columns=("plane", "patient"),
        min_encoders=1,
        description="head masks need plane/patient for sub-plane analysis"
    )

    def __init__(
        self,
        config: Config | None = None,
        cohort: str = "FETAL_PLANES",
        use_mask_bearing: bool = True,
        annotations: Path | None = None,
    ) -> None:
        super().__init__(config)
        self.cohort = cohort
        self.use_mask_bearing = use_mask_bearing
        self.annotations = annotations

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--annotations", type=Path, default=None,
                            help="Path to Trans-* COCO annotation directory")
        parser.add_argument("--use-mask-bearing", action="store_true",
                            help="Use mask-bearing rows only (default: True)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        if self.annotations is not None and Path(self.annotations).is_dir():
            head_masks = HeadMasks(Path(self.annotations), labels)
            found, summary = head_masks.scan()
            return {
                "cohort": self.cohort,
                "n_rows_total": len(found),
                "n_rows_mask_bearing": sum(1 for r in found.values() if r.has_brain_mask),
                "sub_planes": list(SUB_PLANES),
                "summary": summary,
            }
        return {
            "cohort": self.cohort,
            "use_mask_bearing": self.use_mask_bearing,
            "sub_planes": list(SUB_PLANES),
            "note": "Head masks and pixel spacing - pass --annotations to scan COCO exports",
        }
