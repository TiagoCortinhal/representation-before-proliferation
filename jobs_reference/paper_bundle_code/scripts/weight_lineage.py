#!/usr/bin/env python3
"""Shared initialisation, established from the WEIGHTS rather than from names or configs.

The configs do not record it. `microsoft/rad-dino` says `architectures: [Dinov2Model]` and
`flaviagiammarino/medsam-vit-base` says `[SamModel]`; neither carries a `_name_or_path` pointing at
a parent, and `facebook/sam-vit-base`'s points at `/tmp/facebook/sam-vit-base`, which records where
it was packaged. Architecture is not provenance.

What IS decisive and is on disk: a fine-tune of another model's weights stays CLOSE to them. Two
models with the same architecture trained independently have essentially uncorrelated parameters --
cosine near zero per tensor, because high-dimensional random vectors are orthogonal. A fine-tune
keeps cosine near one on most tensors. So per-tensor cosine similarity over commonly-named,
commonly-shaped parameters separates "initialised from" from "same architecture, trained
independently" without needing a training log.

Reported per pair: the share of comparable tensors above 0.9, the median cosine, and the count of
tensors that are bitwise identical (frozen, never updated). A pair with a high median and some
identical tensors is a fine-tune; a pair with a median near zero is not.
"""
import json, os
import numpy as np
from pathlib import Path

def load_state(path):
    path = Path(path)
    if path.is_dir():
        for name in ("model.safetensors", "pytorch_model.bin"):
            for found in path.rglob(name):
                return load_state(found)
        return None
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path))
    import torch
    blob = torch.load(str(path), map_location="cpu", weights_only=False)
    for key in ("state_dict", "model", "module"):
        if isinstance(blob, dict) and key in blob and isinstance(blob[key], dict):
            return blob[key]
    return blob if isinstance(blob, dict) else None

def compare(a, b, label):
    if a is None or b is None:
        return {"label": label, "status": "UNVERIFIED", "reason": "a checkpoint could not be read"}
    import torch
    shared, cosines, identical = 0, [], 0
    for key in a:
        if key not in b:
            continue
        x, y = a[key], b[key]
        # RESTRICTED TO MULTI-DIMENSIONAL WEIGHT TENSORS. LayerNorm gammas initialise at 1 and
        # stay near 1, and biases stay near 0, so those correlate highly between ANY two trained
        # models and would manufacture a high median with no shared initialisation behind it.
        # Only weight matrices, where the permutation symmetry of neurons makes a high cosine
        # impossible without a shared starting point, can speak to provenance.
        if not hasattr(x, "shape") or x.shape != y.shape or x.numel() < 64:
            continue
        if x.ndim < 2:
            continue
        xv = x.detach().float().flatten()
        yv = y.detach().float().flatten()
        denominator = float(xv.norm() * yv.norm())
        if denominator == 0:
            continue
        shared += 1
        cosines.append(float(torch.dot(xv, yv) / denominator))
        if torch.equal(x, y):
            identical += 1
    if not shared:
        return {"label": label, "status": "UNVERIFIED",
                "reason": "no commonly named and shaped tensors; the two checkpoints use "
                          "different key conventions, so this test cannot speak"}
    cosines = np.array(cosines)
    share = float((cosines > 0.9).mean())
    median = float(np.median(cosines))
    # The threshold that matters is the MEDIAN against zero, not a share above 0.9. Independent
    # training of the same architecture gives cosine ~ 0 on weight matrices, because neurons are
    # free to permute; anything far above zero needs a shared starting point. A share-above-0.9
    # rule called RAD-DINO "not a fine-tune" at a median of 0.875, which is absurd for independent
    # training -- the rule was wrong, not the data.
    if median > 0.6:
        verdict = ("SHARED INITIALISATION: median cosine %.3f over %d weight matrices, %.0f%% "
                   "above 0.9, %d bitwise identical. Independent training gives ~0."
                   % (median, shared, 100 * share, identical))
    elif median > 0.2:
        verdict = ("AMBIGUOUS: median cosine %.3f over %d weight matrices -- too high for "
                   "independent training, too low for a light fine-tune. Report as unresolved."
                   % (median, shared))
    else:
        verdict = ("INDEPENDENT: median cosine %.3f over %d weight matrices, consistent with "
                   "training the same architecture from scratch." % (median, shared))
    return {"label": label, "status": "VERIFIED", "n_comparable": shared,
            "share_above_0.9": share, "median_cosine": float(np.median(cosines)),
            "min_cosine": float(cosines.min()), "max_cosine": float(cosines.max()),
            "bitwise_identical": identical, "verdict": verdict}

H = Path('/mnt/beegfs/home/tiago.fernandes')
C = H / '.cache/huggingface/hub'
def hub(name):
    base = C / name / 'snapshots'
    if not base.exists():
        return None
    for snap in sorted(base.iterdir()):
        state = load_state(snap)
        if state:
            return state
    return None

def anyload(path):
    """Read a checkpoint whatever wrapper it uses; report the failure rather than returning None
    silently, because an unread file and an unrelated file look identical downstream."""
    try:
        state = load_state(path)
        if state:
            return {k: v for k, v in state.items() if hasattr(v, "shape")}
    except Exception as error:
        print("   could not read %s: %s: %s" % (path, type(error).__name__, error), flush=True)
    return None

print("loading checkpoints ...", flush=True)
sam = hub('models--facebook--sam-vit-base')
medsam = hub('models--flaviagiammarino--medsam-vit-base')
raddino = hub('models--microsoft--rad-dino')
dinob = hub('models--timm--vit_base_patch14_dinov2.lvd142m')
# facebook/dinov2-base is cached in the SAME HF convention as rad-dino, so this pair needs no
# key remapping and the comparison is exact rather than heuristic.
dino_hf = hub('models--facebook--dinov2-base')
ultrasam = load_state(os.environ.get('ULTRASAM_WEIGHTS', ''))

def restrip(state, drops=("vision_encoder.", "image_encoder.", "module.", "model.", "backbone.")):
    """Strip a leading container prefix so two conventions can meet. Renaming only -- no tensor
    is reordered or reshaped, so a match still has to agree on name AND shape underneath."""
    if not state:
        return state
    out = {}
    for key, value in state.items():
        name = key
        for drop in drops:
            if name.startswith(drop):
                name = name[len(drop):]
        out[name] = value
    return out

ultrasam_flat = restrip(ultrasam)
sam_flat = restrip(sam)
fetalclip = anyload(os.environ.get('FETALCLIP_WEIGHTS', ''))
clip_l14 = hub('models--laion--CLIP-ViT-L-14-laion2B-s32B-b82K')
clip_b16 = hub('models--laion--CLIP-ViT-B-16-laion2B-s34B-b88K')
biomedclip = hub('models--microsoft--BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
# INDEPENDENT-TRAINING NULL: same architecture, no plausible shared start.
mae_b = hub('models--timm--vit_base_patch16_224.mae')
sup_b = hub('models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k')
dino_s = hub('models--timm--vit_small_patch14_dinov2.lvd142m')
dino_l = hub('models--timm--vit_large_patch14_dinov2.lvd142m')

out = {"design": __doc__, "pairs": []}
for a, b, label in ((medsam, sam, "MedSAM vs SAM"),
                    (ultrasam, sam, "UltraSAM vs SAM"),
                    (ultrasam_flat, sam_flat, "UltraSAM vs SAM, prefixes stripped"),
                    (raddino, dinob, "RAD-DINO vs DINOv2-B (timm convention)"),
                    (raddino, dino_hf, "RAD-DINO vs facebook/dinov2-base (same convention)"),
                    (restrip(medsam), restrip(ultrasam),
                     "SIBLING: MedSAM vs UltraSAM (both from SAM)"),
                    (restrip(biomedclip), restrip(clip_b16),
                     "BiomedCLIP vs LAION CLIP-ViT-B-16"),
                    (restrip(fetalclip), restrip(clip_l14),
                     "FetalCLIP vs LAION CLIP-ViT-L-14"),
                    (sup_b, mae_b, "NULL: Sup-ViT-B vs MAE-B (independent, same arch)"),
                    (dino_l, dino_s, "DINOv2-L vs DINOv2-S (distillation? shapes differ)")):
    result = compare(a, b, label)
    out["pairs"].append(result)
    print("\n%-34s %s" % (label, result.get("verdict", result.get("reason"))))
    if result["status"] == "VERIFIED":
        print("   comparable %d, median cos %.4f, range [%.3f, %.3f], bitwise identical %d"
              % (result["n_comparable"], result["median_cosine"], result["min_cosine"],
                 result["max_cosine"], result["bitwise_identical"]))
Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/weight_lineage.json').write_text(
    json.dumps(out, indent=1, default=str))
print("\nwrote weight_lineage.json")
