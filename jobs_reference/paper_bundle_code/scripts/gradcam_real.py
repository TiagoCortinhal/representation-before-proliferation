#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Grad-CAM on the PLANE classifier with real backpropagation through the encoder, all sixteen.

This is not the probe's prediction map. The probe map is what Grad-CAM degenerates to when the
hooked layer IS the tensor the probe reads: the gradient of a linear probe with respect to its own
input is the weight vector, constant across space, so the channel weights carry no spatial
information and the map reduces to the forward prediction. That is why the F6/F8 footnote says the
probe map IS Grad-CAM at the output grid -- true, and the reason a deeper hook is a different
measurement rather than the same one dressed up.

**Why a spatially flat gradient is the thing to watch, and a correction to my own reading of it.**
The earlier reachability probe reported a gradient spatial SD of EXACTLY 0.000 for SAM, MedSAM and
UltraSAM at ``neck.conv2``, with RAD-DINO (1e-4) and USFM (4e-4) within rounding. I first read that
as those layers being degenerate. That reading was wrong: the probe's target was a random head on
the SPATIALLY POOLED output, and pooling makes every position enter the scalar identically, so the
gradient is constant across space BY SYMMETRY whatever layer is hooked. The zero was a property of
that target, not of the layer.

The degeneracy that is real sits one step further in. This probe applies its classifier PER
LOCATION and the frame-level score is the mean over locations, so at the dense tensor the probe
reads, the gradient with respect to each position is just the probe's weight vector -- constant
across space again, and the map collapses to the forward prediction. One layer earlier it need not
be: a per-position normalisation like SAM's ``neck.layer_norm2`` mixes channels within a position,
so the gradient arriving at ``conv2`` is position-dependent. Hence the rule below, and hence
``grad_spatial_sd`` is recorded per encoder per frame so a flat gradient is caught by measurement
rather than assumed absent.

**The layer rule, measured rather than guessed.** Enumerate every leaf module, record each output's
spatial shape in execution order, keep those matching the recorded dense grid, then EXCLUDE any
candidate whose output is numerically equal to the dense tensor the probe consumes, and take the
deepest of what remains. "Numerically equal" is tested against the extracted map, not inferred from
a module name, so the rule does not depend on knowing that a SAM's neck is called ``neck`` or that
timm's final norm is called ``norm``. The excluded layer and the chosen layer are both recorded per
encoder so the choice is auditable.

**The per-architecture residue is real and is not designed away.** The rule above is uniform, but
the layer it lands on is a different depth and a different kind of tensor in a ViT, a ConvNet, a SAM
neck and a diffusion U-Net. Grad-CAM across this panel therefore compares explanations computed at
non-equivalent places, which is exactly the objection that got the deeper Grad-CAM cancelled. It is
run here because it was asked for; the caveat travels with every number and the maps must not be
ranked across encoders.

**SD-DIFT's exclusion was a calling-convention bug, not a structural fact.** The reach probe failed
with ``UNet2DConditionModel.forward() missing 2 required positional arguments: 'timestep' and
'encoder_hidden_states'`` because it called the raw U-Net. The dense path never does: it goes through
the DIFT extractor, which supplies both. Routed the same way, SD-DIFT is attempted here like the
other fifteen. Its own defect remains and is asserted rather than hoped away: a DIFT row is a
function of its position in its batch, so ``set_row_ids`` pins the row index and every frame is run
alone. If gradients still cannot reach through the extractor, that is recorded as a measured failure
for that encoder and the other fifteen are unaffected.

**The target is the real classifier, not a random head.** My first reachability attempt
differentiated ``activation.sum()``, whose gradient is exactly ones -- a check with no power
returning a confident wrong answer. Here the scalar is the trained plane probe's logit for the
frame's TRUE class, summed over the 49 locations, with the probe taken from the fold in which that
frame was held out. The whole chain is differentiable and is rebuilt in torch: pool to 7x7, centre
and scale by the stored column statistics, project onto the stored right singular vectors, then the
probe's own coefficients. Any of those omitted and the gradient would be of a different function
than the one whose numbers we report.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
VIEW_WIDTH = 150
GRID = 7
TARGET = 224
FOLDS = 5
EQUAL_TOLERANCE = 1e-3


def pool_grid_torch(maps, rows: int = GRID, cols: int = GRID):
    """Torch mirror of `pool_feature_grid`: linspace integer edges, mean over each cell.

    Deliberately not `adaptive_avg_pool2d`. That places its own edges and would silently disagree
    with the pooling the cached features and the fitted reduction were built with, so the logit
    would be of a slightly different function than the one the reported numbers come from.
    """
    import torch

    _, native_rows, native_cols, _ = maps.shape
    row_edges = np.linspace(0, native_rows, rows + 1).astype(int)
    col_edges = np.linspace(0, native_cols, cols + 1).astype(int)
    columns = []
    for r in range(rows):
        row_block = []
        for c in range(cols):
            cell = maps[:, row_edges[r]:row_edges[r + 1], col_edges[c]:col_edges[c + 1], :]
            row_block.append(cell.mean(dim=(1, 2)))
        columns.append(torch.stack(row_block, dim=1))
    return torch.stack(columns, dim=1)


def upsample(values: np.ndarray, size: int = TARGET) -> np.ndarray:
    rows = np.minimum((np.arange(size) * values.shape[0]) // size, values.shape[0] - 1)
    cols = np.minimum((np.arange(size) * values.shape[1]) // size, values.shape[1] - 1)
    return values[np.ix_(rows, cols)]


def spatial_shape(output) -> tuple:
    """(rows, cols, channels) if this output is a spatial map, else None.

    Handles both conventions: NCHW for a convolutional stage and (N, tokens, C) for a transformer
    block, where a square token count plus a small prefix is unambiguous at these patch counts.
    """
    import torch

    if not isinstance(output, torch.Tensor):
        return None
    if output.ndim == 4:
        return (int(output.shape[2]), int(output.shape[3]), int(output.shape[1]), "conv")
    if output.ndim == 3:
        count = int(output.shape[1])
        side = int(round(count ** 0.5))
        for prefix in range(0, 9):
            side = int(round((count - prefix) ** 0.5))
            if side >= 1 and side * side + prefix == count:
                return (side, side, int(output.shape[2]), "tokens:%d" % prefix)
    return None


def as_map(output, shape: tuple):
    """Reshape a captured activation to (N, rows, cols, channels), prefix tokens dropped."""
    rows, cols, channels, kind = shape
    if kind == "conv":
        return output.permute(0, 2, 3, 1)
    prefix = int(kind.split(":")[1])
    return output[:, prefix:, :].reshape(output.shape[0], rows, cols, output.shape[2])


class Forward:
    """Grad-enabled mirror of `SpatialMaps.dense`'s per-branch forward, for ONE image.

    Every branch in the project's own extractor wraps its forward in `torch.no_grad()`, which is
    correct there and fatal here. Rather than monkey-patching that out, each branch is reproduced
    with the same inputs, the same transform and the same grid convention, so the dense tensor this
    produces can be checked against the cached one rather than assumed to match.
    """

    def __init__(self, spec, loaded, branch, device):
        self.spec, self.loaded, self.branch, self.device = spec, loaded, branch, device
        self.module = loaded.module
        self.processor, self.transform, self.canvas = None, None, 0
        if branch == "sam":
            from transformers import SamProcessor
            self.processor = SamProcessor.from_pretrained(
                spec.options.get("architecture", spec.identifier))
            self.canvas = int(self.processor.image_processor.size["longest_edge"])
        else:
            from representation_analysis.encoders import loading
            self.transform = (getattr(loaded, "transform", None)
                              or loading.build_transform(spec))

    def __call__(self, image, row_id: int):
        """Returns (dense_map (1, R, C, D) with grad, description)."""
        import torch

        branch = self.branch
        if branch == "sam":
            inputs = self.processor(images=[image], return_tensors="pt").to(self.device)
            maps = self.module(inputs["pixel_values"]).last_hidden_state
            return maps.permute(0, 2, 3, 1).float(), "SAM neck output"

        if branch == "pre_pool":
            extractor = self.loaded.embed
            if hasattr(extractor, "dense"):
                # A DIFT row is a function of its position in its batch, so the row index is
                # pinned and the frame is run alone. Without this the map -- and therefore the
                # gradient -- would be a function of the batching as well as the image.
                if hasattr(extractor, "set_row_ids"):
                    extractor.set_row_ids([int(row_id)])
                maps = extractor.dense([image])
                if not isinstance(maps, torch.Tensor):
                    raise RuntimeError(
                        "the DIFT extractor returned %s rather than a torch tensor, so the graph "
                        "is already broken before any hook: gradients cannot reach the U-Net "
                        "through it" % type(maps).__name__)
                if not maps.requires_grad:
                    raise RuntimeError(
                        "the DIFT extractor returned a tensor with requires_grad=False, so its "
                        "forward runs under no_grad internally and real backpropagation is not "
                        "available through this code path")
                return maps.float(), "DIFT hooked block output before the spatial mean"
            stacked = torch.stack([self.transform(image)]).to(self.device)
            inner = getattr(self.module, "inner", None)
            encoder = getattr(inner, "_backbone_encoder", None)
            if encoder is None:
                raise RuntimeError("%s is neither a DIFT extractor nor a PooledMofo"
                                   % type(self.module).__name__)
            stages = encoder(stacked)
            return (stages[-1].permute(0, 2, 3, 1).float(),
                    "MOFO last backbone stage before the spatial mean")

        stacked = torch.stack([self.transform(image)]).to(self.device)

        if branch == "hf_tokens":
            out = self.module(pixel_values=stacked).last_hidden_state
            count = int(out.shape[1])
            side = int(round(count ** 0.5))
            prefix = count - side * side
            while prefix < 0 or side * side + prefix != count:
                side -= 1
                prefix = count - side * side
            tokens = out[:, prefix:, :]
            return (tokens.reshape(1, side, side, tokens.shape[2]).float(),
                    "patch tokens from last_hidden_state, %d prefix dropped" % prefix)

        if branch == "open_clip_tokens":
            previous = bool(getattr(self.module, "output_tokens", False))
            self.module.output_tokens = True
            try:
                out = self.module(stacked)
            finally:
                self.module.output_tokens = previous
            tokens = out[1]
            side = int(round(int(tokens.shape[1]) ** 0.5))
            return (tokens.reshape(1, side, side, tokens.shape[2]).float(),
                    "open_clip visual tokens via output_tokens")

        target = self.module.trunk if branch == "open_clip_trunk" else self.module
        out = target.forward_features(stacked)
        if out.ndim == 4:
            return out.permute(0, 2, 3, 1).float(), "final stage map"
        prefix = int(getattr(target, "num_prefix_tokens", 1))
        tokens = out[:, prefix:, :]
        count = int(tokens.shape[1])
        grid = getattr(getattr(target, "patch_embed", None), "grid_size", None)
        if grid is None or int(grid[0]) * int(grid[1]) != count:
            side = int(round(float(count) ** 0.5))
            grid = (side, side)
        return (tokens.reshape(1, int(grid[0]), int(grid[1]), tokens.shape[2]).float(),
                "patch tokens before the head, %d prefix dropped" % prefix)


def fit_chain(name, dense_dir, position_in_dense, n, plane, patient, builder, folds, export_rows):
    """The reduction and the per-fold probe, from the CACHED features: the exact reported chain.

    Returns the column statistics, the projection, and for each export frame the probe fitted on
    the folds that did NOT contain it. Refitting here rather than reusing a stored object is
    deliberate: the stored run kept no model, and a probe fitted on different folds would explain
    a different classifier than the one whose accuracy we quote.
    """
    from sklearn.linear_model import LogisticRegression

    block = np.load(Path(dense_dir) / ("%s_final.npy" % name), mmap_mode="r")
    chunk = np.asarray(block[np.array([position_in_dense[int(r)] for r in range(n)])],
                       dtype=np.float32)
    del block
    from dense_mask_probe import pool_feature_grid
    chunk = pool_feature_grid(chunk, GRID, GRID)
    flat = chunk.reshape(-1, chunk.shape[3]).astype(np.float64)

    centre = flat.mean(0)
    scale = np.clip(flat.std(0, ddof=0), 1e-12, None)
    scaled = (flat - centre) / scale
    _, values, right = np.linalg.svd(scaled, full_matrices=False)
    k = min(VIEW_WIDTH, int((values > values[0] * 1e-8).sum()))
    projection = right[:k].T
    reduced = (scaled @ projection).reshape(n, GRID, GRID, k)
    del chunk, flat, scaled
    gc.collect()

    probes = {}
    for fold_index, (train_idx, test_idx) in enumerate(folds):
        wanted = [row for row in export_rows if row in set(test_idx.tolist())]
        if not wanted:
            continue
        model = LogisticRegression(C=0.1, max_iter=400, random_state=0,
                                   multi_class="multinomial")
        model.fit(reduced[train_idx].reshape(-1, k),
                  np.repeat(plane[train_idx], GRID * GRID))
        for row in wanted:
            probes[row] = {"coef": model.coef_.copy(), "intercept": model.intercept_.copy(),
                           "classes": model.classes_.copy(), "fold": fold_index + 1}
    missing = [row for row in export_rows if row not in probes]
    if missing:
        raise SystemExit("REFUSING: %s has no held-out fold for rows %s" % (name, missing))
    del reduced
    gc.collect()
    return {"centre": centre, "scale": scale, "projection": projection, "k": k,
            "probes": probes}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--classification", required=True)
    ap.add_argument("--plane-maps", required=True)
    ap.add_argument("--native-maps", required=True)
    ap.add_argument("--encoders", default="", help="comma list; empty means all sixteen")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--export-maps", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    import torch
    from PIL import Image
    from scipy.stats import pearsonr
    from sklearn.model_selection import GroupKFold

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.encoders import loading, registry
    from representation_analysis.experiments.detector_masks import masking_transform
    from representation_analysis.experiments.spatial import Spatial

    config = Config()
    config.apply_threads()
    wanted = ([n.strip() for n in args.encoders.split(",") if n.strip()]
              if args.encoders else list(ENCODERS))

    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    stored = np.load(Path(args.labels), allow_pickle=True)
    plane = stored["plane"][keep].astype(int)
    patient = stored["patient"][keep]
    n = int(keep.sum())
    with np.load(Path(args.cache) / "frames.npz", allow_pickle=True) as frames_store:
        paths = np.array([str(p) for p in frames_store["path"]])[keep]

    classification = json.loads(Path(args.classification).read_text())
    export_rows = [int(r) for r in classification["exported_frames"]["rows"]]
    print("export rows %s -> %s" % (export_rows, [Path(paths[r]).name for r in export_rows]))

    dense_rows = np.load(args.rows)
    position_in_dense = {int(row): index for index, row in enumerate(dense_rows.tolist())}

    # The same folds the reported probe used, so "held out" means the same thing here.
    from representation_analysis.experiments.head_masks import HeadMasks
    names = np.array([Path(p).stem for p in paths])
    row_of_name = {name: index for index, name in enumerate(names.tolist())}
    scanner_of_row = np.array([cohort.machine_names[m] for m in cohort.machine])
    heads = HeadMasks(config, args.annotations)
    found, _ = heads.read(row_of_name, heads.fetal_planes_csv())
    mask_rows = np.asarray(heads.rows(found, scanner_of_row)["sets"]["mask_bearing"].rows)
    patient_of_mask = patient[np.array([int(r) for r in mask_rows])]
    mask_folds = list(GroupKFold(FOLDS).split(np.zeros(len(mask_rows)),
                                              groups=patient_of_mask))
    folds = list(GroupKFold(FOLDS).split(np.zeros(n), groups=patient))

    with np.load(Path(args.native_maps) / "ground_truth.npz") as store:
        truth_rows = [int(r) for r in store["rows"]]
        truth = {index: np.asarray(store["frame%d" % r]).astype(bool)
                 for index, r in zip(export_rows, truth_rows)}

    # The SAME masking the cached features were built with. Reading raw pixels here would make
    # the gradient one of a different input than the one the probe was fitted on.
    store = source.masks(Path(args.masks))
    index_of = source.frame_index(args.listing)
    masked = masking_transform(store, index_of, "no-text")

    destination = Path(args.export_maps)
    destination.mkdir(parents=True, exist_ok=True)
    record = {"design": __doc__, "device": args.device, "export_rows": export_rows,
              "encoders": {}, "failed": {}}

    for name in wanted:
        print("\n================ %s" % name, flush=True)
        try:
            spec = registry.get(name)
            chain = fit_chain(name, args.dense, position_in_dense, n, plane, patient,
                              None, folds, export_rows)
            loaded = loading.load(spec, args.device)
            branch = Spatial.dense_branch(spec, loaded.module)
            forward = Forward(spec, loaded, branch, args.device)
            module = loaded.module
            module.eval()
            # Parameters are left as loaded. Freezing them all removed every leaf that required a
            # gradient, so no activation required one either and `retain_grad` refused outright:
            # "can't retain_grad on Tensor that has requires_grad=False". The parameter gradients
            # are never materialised anyway -- `torch.autograd.grad` below asks only for the
            # activation's -- so nothing is paid for leaving them on.
            print("  branch %s, reduction k=%d" % (branch, chain["k"]), flush=True)

            entry = {"branch": branch, "k": chain["k"], "frames": {}}

            # ---------------- pass 1: choose the layer, measured ----------------
            image = masked(Image.open(paths[export_rows[0]]).convert("RGB"),
                           paths[export_rows[0]])
            captured, order = {}, []
            handles = []

            def make_hook(path):
                def hook(_module, _inputs, output):
                    shape = spatial_shape(output)
                    if shape is not None:
                        captured[path] = (output.detach(), shape)
                        order.append(path)
                return hook

            # NOT restricted to leaf modules, and that single word was the bug. Hooking only
            # leaves gave DINOv2 `blocks.11.drop_path2` -- the MLP RESIDUAL BRANCH, whose output
            # is that branch's contribution rather than the representation at that depth. The
            # resulting CAM anti-correlated with both the prediction (-0.71) and the ground truth
            # (-0.52) and put 90% of its mass outside the head.
            #
            # Including containers fixes it for free, because of hook ORDER: a parent's forward
            # hook fires AFTER all of its children's. So the last candidate to fire at the dense
            # grid is the highest-level module that is not the probe's own input -- `blocks.11`,
            # the block output, which is the conventional Grad-CAM target. A ModuleList has no
            # forward and so never fires, which is why this lands on the block and not on the list.
            for path, child in module.named_modules():
                if path:
                    handles.append(child.register_forward_hook(make_hook(path)))
            try:
                with torch.no_grad():
                    reference, description = forward(image, export_rows[0])
            finally:
                for handle in handles:
                    handle.remove()

            grid = (int(reference.shape[1]), int(reference.shape[2]))
            print("  dense grid %s from %s; %d spatial candidates"
                  % (grid, description, len(order)), flush=True)

            matching, excluded = [], []
            reference_map = reference.detach().float()
            for path in order:
                output, shape = captured[path]
                if (shape[0], shape[1]) != grid:
                    continue
                try:
                    candidate = as_map(output.float(), shape)
                except Exception:
                    continue
                if candidate.shape == reference_map.shape:
                    delta = float((candidate - reference_map).abs().max())
                    scale = float(reference_map.abs().max()) + 1e-12
                    if delta / scale < EQUAL_TOLERANCE:
                        excluded.append({"path": path, "relative_delta": delta / scale})
                        continue
                matching.append(path)
            captured.clear()
            gc.collect()
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()

            if not matching:
                raise RuntimeError(
                    "every layer at the dense grid is numerically the probe's own input "
                    "(%d excluded), so there is no deeper layer at this grid to hook and real "
                    "Grad-CAM would reduce to the prediction map"
                    % len(excluded))
            chosen = matching[-1]
            entry["chosen_layer"] = chosen
            entry["n_candidates_at_grid"] = len(matching)
            entry["excluded_as_probe_input"] = excluded
            entry["dense_grid"] = list(grid)
            entry["dense_description"] = description
            print("  chose %s (deepest of %d at the grid); excluded %s as the probe's own input"
                  % (chosen, len(matching), [e["path"] for e in excluded]), flush=True)

            target_module = dict(module.named_modules())[chosen]

            # ---------------- pass 2: real backprop, per frame ----------------
            for row in export_rows:
                image = masked(Image.open(paths[row]).convert("RGB"), paths[row])
                probe = chain["probes"][row]
                held = {"activation": None}

                def grab(_module, _inputs, output):
                    held["activation"] = output

                # ---- the EMPIRICAL half of the methods point ----
                # The analytic claim is that at the tensor the probe READS, the gradient is the
                # probe's weight vector and therefore constant across space, so the CAM is
                # algebraically the prediction map. Measuring it on this probe turns the claim
                # from an assertion into a number. The read layer is the module the exclusion rule
                # identified as numerically equal to the dense tensor.
                read_held = {"activation": None}

                def grab_read(_module, _inputs, output):
                    read_held["activation"] = output

                read_handle = None
                if excluded:
                    read_path = excluded[-1]["path"]
                    read_handle = dict(module.named_modules())[read_path] \
                        .register_forward_hook(grab_read)

                handle = target_module.register_forward_hook(grab)
                try:
                    with torch.enable_grad():
                        maps, _ = forward(image, row)
                        pooled = pool_grid_torch(maps)
                        centre = torch.as_tensor(chain["centre"], dtype=pooled.dtype,
                                                 device=pooled.device)
                        scale = torch.as_tensor(chain["scale"], dtype=pooled.dtype,
                                                device=pooled.device)
                        projection = torch.as_tensor(chain["projection"], dtype=pooled.dtype,
                                                     device=pooled.device)
                        reduced = ((pooled - centre) / scale) @ projection
                        coefficient = torch.as_tensor(
                            probe["coef"], dtype=reduced.dtype, device=reduced.device)
                        intercept = torch.as_tensor(
                            probe["intercept"], dtype=reduced.dtype, device=reduced.device)
                        logits = reduced.reshape(-1, chain["k"]) @ coefficient.T + intercept
                        true_class = int(np.where(probe["classes"] == plane[row])[0][0])
                        scalar = logits[:, true_class].sum()
                        activation = held["activation"]
                        if activation is None:
                            raise RuntimeError(
                                "%s produced no activation, so the hooked layer is not on the "
                                "forward path this branch takes" % chosen)
                        if not activation.requires_grad:
                            raise RuntimeError(
                                "the activation at %s does not require a gradient, so this "
                                "branch's forward detaches somewhere before it and real "
                                "backpropagation is not available through this code path"
                                % chosen)
                        # Only the activation's gradient is requested, so no parameter .grad
                        # buffer is allocated anywhere in the encoder.
                        wanted = [activation]
                        read_activation = read_held["activation"]
                        if read_activation is not None and read_activation.requires_grad:
                            wanted.append(read_activation)
                        grads = torch.autograd.grad(scalar, wanted, retain_graph=False)
                        gradient = grads[0]
                        read_gradient = grads[1] if len(grads) > 1 else None
                finally:
                    handle.remove()
                    if read_handle is not None:
                        read_handle.remove()

                shape = spatial_shape(activation)
                values = as_map(activation.detach().float(), shape)[0]
                gradients = as_map(gradient.detach().float(), shape)[0]

                read_collapse = None
                if read_gradient is not None:
                    read_shape = spatial_shape(read_held["activation"])
                    if read_shape is not None:
                        read_grads = as_map(read_gradient.detach().float(), read_shape)[0]
                        read_norms = read_grads.norm(dim=2)
                        read_collapse = {
                            "path": excluded[-1]["path"],
                            "grad_spatial_cv": float(
                                read_norms.std() / torch.clamp(read_norms.mean(), min=1e-30)),
                            "max_abs_deviation_from_constant": float(
                                (read_grads - read_grads.mean(dim=(0, 1))).abs().max()),
                            "relative_deviation": float(
                                (read_grads - read_grads.mean(dim=(0, 1))).abs().max()
                                / torch.clamp(read_grads.abs().max(), min=1e-30))}
                # Grad-CAM proper: channel weights are the SPATIALLY POOLED gradient, then a
                # positive-part sum. Not |grad| * activation, which is a saliency map and a
                # different quantity.
                weights = gradients.mean(dim=(0, 1))
                cam = torch.relu((values * weights).sum(dim=2)).cpu().numpy()
                raw = (values * weights).sum(dim=2).cpu().numpy()

                grad_sd = float(gradients.std(dim=(0, 1)).mean())
                # The CHANNEL-MEAN gradient has no power next to a LayerNorm: LN's backward
                # projects out the constant-channel direction, so this mean is identically ~0 and
                # its spatial std is ~0 whatever the layer. Measured 3.07e-10 on DINOv2, which I
                # first misread as a flat gradient. Kept only so the artefact is on the record.
                grad_channel_mean_spatial_sd = float(gradients.mean(dim=2).std())
                # The statistic with power: how much the gradient's MAGNITUDE varies across
                # positions, as a coefficient of variation so it is scale-free and comparable
                # across encoders whose feature scales differ by orders of magnitude.
                norms = gradients.norm(dim=2)
                grad_spatial_sd = float(norms.std() / torch.clamp(norms.mean(), min=1e-30))
                probe_grid = None
                with np.load(Path(args.plane_maps) / ("%s__plane.npz" % name)) as store:
                    key = "frame%d_grid" % row
                    if key in store:
                        probe_grid = np.asarray(store[key], dtype=np.float64)

                cam224 = upsample(cam, TARGET)
                mask = truth[row]
                from scipy.ndimage import zoom  # noqa: F401  (kept for parity of imports)

                def pooled7(values_224):
                    edges = np.linspace(0, values_224.shape[0], GRID + 1).astype(int)
                    cols = np.linspace(0, values_224.shape[1], GRID + 1).astype(int)
                    return np.array([[values_224[edges[r]:edges[r + 1],
                                                 cols[c]:cols[c + 1]].mean()
                                      for c in range(GRID)] for r in range(GRID)])

                cam7 = pooled7(cam224)
                mask7 = pooled7(mask.astype(float))
                block = {
                    "fold": probe["fold"], "true_class": int(plane[row]),
                    "activation_grid": [int(values.shape[0]), int(values.shape[1])],
                    "channels": int(values.shape[2]),
                    "grad_channel_sd_mean": grad_sd,
                    "grad_spatial_cv": grad_spatial_sd,
                    "grad_channel_mean_spatial_sd": grad_channel_mean_spatial_sd,
                    "gradient_varies_spatially": bool(grad_spatial_sd > 1e-6),
                    "cam_all_zero": bool(float(np.abs(cam).max()) == 0.0),
                    "positive_fraction": float((raw > 0).mean()),
                    "cam_vs_truth": float(pearsonr(cam7.ravel(), mask7.ravel())[0]),
                    "mass_inside": float(cam224[mask].mean()),
                    "mass_outside": float(cam224[~mask].mean())}
                block["inside_over_outside"] = (block["mass_inside"] / block["mass_outside"]
                                                if block["mass_outside"] else float("nan"))
                if probe_grid is not None:
                    block["cam_vs_probe_map"] = float(
                        pearsonr(cam7.ravel(), probe_grid.ravel())[0])
                block["read_layer_collapse"] = read_collapse
                entry["frames"][str(row)] = block
                np.savez_compressed(
                    destination / ("%s__gradcam_frame%d.npz" % (name, row)),
                    cam=cam.astype(np.float32), cam224=cam224.astype(np.float32),
                    raw=raw.astype(np.float32), fold=np.array([probe["fold"]]))
                if read_collapse is not None:
                    print("    frame %d read layer %s: gradient spatial CV %.3e, relative "
                          "deviation from constant %.3e  <-- the collapse, measured"
                          % (row, read_collapse["path"], read_collapse["grad_spatial_cv"],
                             read_collapse["relative_deviation"]), flush=True)
                print("    frame %d fold %d: grad spatial CV %.3e, cam~truth %+.3f, "
                      "in/out %.3fx, cam~probe %s"
                      % (row, probe["fold"], grad_spatial_sd, block["cam_vs_truth"],
                         block["inside_over_outside"],
                         ("%+.3f" % block["cam_vs_probe_map"])
                         if "cam_vs_probe_map" in block else "n/a"), flush=True)

                del activation, gradient, values, gradients
                gc.collect()
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()

            record["encoders"][name] = entry
            del loaded, module, forward
            gc.collect()
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
        except Exception as error:  # recorded per encoder: one failure must not lose fifteen
            record["failed"][name] = "%s: %s" % (type(error).__name__, error)
            print("  FAILED %s: %s" % (type(error).__name__, error), flush=True)
            gc.collect()
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()

    done = sorted(record["encoders"])
    record["n_reachable"] = len(done)
    record["reachable"] = done
    print("\n%d of %d encoders produced a real-backprop Grad-CAM" % (len(done), len(wanted)))
    if record["failed"]:
        print("  failures: %s" % json.dumps(record["failed"], indent=1))

    degenerate = [name for name in done
                  if not all(block["gradient_varies_spatially"]
                             for block in record["encoders"][name]["frames"].values())]
    record["degenerate"] = degenerate
    if degenerate:
        print("  SPATIALLY FLAT GRADIENT (not a real explanation): %s" % degenerate)

    if done:
        primary = str(export_rows[0])
        against_probe = [record["encoders"][n]["frames"][primary].get("cam_vs_probe_map")
                         for n in done
                         if record["encoders"][n]["frames"][primary].get("cam_vs_probe_map")
                         is not None]
        if against_probe:
            record["cam_vs_probe_mean"] = float(np.mean(against_probe))
            record["cam_vs_probe_range"] = [float(np.min(against_probe)),
                                            float(np.max(against_probe))]
            print("  Grad-CAM against the probe prediction map: mean r %.3f, range [%.3f, %.3f]"
                  % (record["cam_vs_probe_mean"], record["cam_vs_probe_range"][0],
                     record["cam_vs_probe_range"][1]))
            record["is_it_a_new_measurement"] = (
                "mean r %.3f against the probe prediction map. %s"
                % (record["cam_vs_probe_mean"],
                   "Near 1 means the deeper hook bought nothing and the degenerate case was the "
                   "whole story." if record["cam_vs_probe_mean"] > 0.9 else
                   "The deeper hook is measuring something the prediction map does not."))

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("GRADCAM_REAL_DONE")


if __name__ == "__main__":
    main()
