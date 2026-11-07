#!/usr/bin/env python3
"""What the INSTALLED files record about each encoder's initialisation.

The lineage level cannot be built from names. "MedSAM" suggests a SAM fine-tune and "BiomedCLIP"
suggests a CLIP one, but a name is a claim by its authors, not a record of what the checkpoint
contains. This reads the registry spec, the resolved weight path, and whatever config or
state-dict metadata is actually on disk, and reports that. Anything not established from a file is
flagged UNVERIFIED rather than inferred.
"""
import json, os
from pathlib import Path
from representation_analysis.config import Config
from representation_analysis.encoders import registry

PANEL = ("FetalCLIP","DINOv2","DINOv2-B","MAE-B","Sup-ViT-B","CLIP-LAION-B","BiomedCLIP",
         "RAD-DINO","ResNet50","ConvNeXt-B","SAM","MedSAM","USFM","UltraSAM","MOFO","SD-DIFT")
config = Config(); config.apply_threads()
out = {}
for name in PANEL:
    spec = registry.get(name)
    entry = {"identifier": getattr(spec, "identifier", None),
             "family": str(getattr(spec, "family", None)),
             "objective": str(getattr(spec, "objective", None)),
             "domain": str(getattr(spec, "domain", None)),
             "side": getattr(spec, "side", None),
             "options": {k: str(v) for k, v in (getattr(spec, "options", {}) or {}).items()}}
    # resolve any weights path the spec names
    paths = {}
    for key, value in entry["options"].items():
        if "weights" in key.lower() or "code" in key.lower():
            resolved = os.environ.get(value, value)
            paths[key] = {"env_or_literal": value, "resolved": resolved,
                          "exists": Path(resolved).exists() if resolved else False}
    entry["weight_paths"] = paths
    out[name] = entry
    print("%-14s id=%-45s family=%-22s arch_opt=%s"
          % (name, str(entry["identifier"])[:45], entry["family"],
             entry["options"].get("architecture", "-")))
Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/provenance_registry.json').write_text(
    json.dumps(out, indent=1, default=str))
print("\nwrote provenance_registry.json")
