# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>
#!/usr/bin/env python3
"""Point 1 root fix. The pin space (and its exact bases, C8-3b, A1 TwoNN, pin E1) were built on a
NON-canonical 1,062 subset (sorted-index hash 19fd5b58) inherited from the Nov-8 pin npz. The
canonical subset is patient_subsample_20261106 cohorts.FETAL_PLANES_biometric.subsample (sorted-hash
d3ec802d = E3 pin = image export). Supersede the non-canonical pin spaces, rebuild them on the
canonical subsample via space_store.build, certify. The dependent reruns (exact bases, pin E1, C8,
A1 TwoNN) follow afterok. Guarded; commit; no push."""
import json, hashlib, subprocess, numpy as np
from pathlib import Path
H=Path("/mnt/beegfs/home/tiago.fernandes"); S=H/"jobs_refactor/scratch"; D=H/"PyCharmProjects/data_paper_ISBI"
def sh(c): return subprocess.run(c,shell=True,capture_output=True,text=True)
def sha(p): p=Path(p); return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
# canonical rows
ps=json.load(open(S/"patient_subsample_20261106.json"))
rows=np.asarray(ps["cohorts"]["FETAL_PLANES_biometric"]["subsample"]).astype(int)
canon=hashlib.sha256(np.ascontiguousarray(np.sort(np.unique(rows))).tobytes()).hexdigest()[:12]
print("canonical rows n=%d sorted-hash=%s"%(len(rows),canon))
# supersede the non-canonical pin spaces
SUP=S/"superseded"/"pin_space_noncanonical_19fd5b58_20261109"; SUP.mkdir(parents=True,exist_ok=True)
for f in ["FETAL_PLANES_biometric__standardise.npz","FETAL_PLANES_biometric__standardise.json",
          "FETAL_PLANES_biometric__covariance.npz","FETAL_PLANES_biometric__covariance.json",
          "FETAL_PLANES_biometric__standardise.v2meta.json"]:
    src=S/"spaces"/f
    if src.exists(): sh("mv %s %s"%(src, SUP/src.name))
(SUP/"WHY.txt").write_text("The pin space was on a non-canonical 1062 subset (sorted frame-index hash 19fd5b58), "
 "inherited from the Nov-8 pin npz, NOT patient_subsample_20261106 (canonical hash d3ec802d = E3 pin = image "
 "export). Rebuilt on the canonical subsample. Dependents (exact bases, pin E1, C8-3b, A1 TwoNN) rerun on canonical.\n")
# save the canonical rows for the rebuild job
np.savez(S/"pin_canonical_rows.npz", rows=rows)
(S/"rebuild_pin_canon.py").write_text(
 'import numpy as np, space_store, json, hashlib, os\n'
 'from pathlib import Path\n'
 'S=Path("%s"); D=Path("%s")\n'%(S,D)+
 'rows=np.asarray(np.load(S/"pin_canonical_rows.npz")["rows"]).astype(int)\n'
 'sp=np.load(S/"superseded"/"pin_space_noncanonical_19fd5b58_20261109"/"FETAL_PLANES_biometric__standardise.npz",allow_pickle=True)\n'
 'panel=[str(x) for x in sp["encoder_order"]]\n'
 'built={}\n'
 'for v in ("covariance","standardise"):\n'
 '    built[v]=space_store.build("FETAL_PLANES_biometric", v, rows, D/"fp_emb_notext_v2", panel, components=150)\n'
 '    print("built",v,built[v]["file_sha256"][:16],flush=True)\n'
 'rec={"item":"pin space CANONICAL rebuild","label":"FETAL_PLANES_biometric","embedding_folder":"fp_emb_notext_v2",'
 '"sd_dift_sha256":hashlib.sha256(open(D/"fp_emb_notext_v2"/"E_SD-DIFT.npy","rb").read()).hexdigest(),'
 '"n_rows":int(len(rows)),"canonical_subset":"patient_subsample_20261106","sorted_index_hash":hashlib.sha256(np.ascontiguousarray(np.sort(np.unique(rows))).tobytes()).hexdigest(),'
 '"variants":{v:built[v]["file_sha256"] for v in built},"slurm_job_id":os.environ.get("SLURM_JOB_ID","nojob")}\n'
 'json.dump(rec,open(S/"results_biometric_v2"/"primary_space_pin_canonical.json","w"),indent=1)\n'
 'print("REBUILD_PIN_CANON_DONE")\n')
sh("git -C %s add -A"%S); sh('git -C %s commit -q -m "Point1: supersede non-canonical pin space (19fd5b58); rebuild on canonical patient_subsample subset (d3ec802d); no push"'%S)
COMMIT=sh("git -C %s rev-parse HEAD"%S).stdout.strip()
sb=("#!/bin/bash\n#SBATCH --job-name=rb_pincan\n#SBATCH --time=00:30:00\n#SBATCH --mem=32G\n#SBATCH --cpus-per-task=8\n"
    "#SBATCH --output=%s/jobs_refactor/logs/rb_pincan_%%j.out\nset -uo pipefail\n"
    "H=/mnt/beegfs/home/tiago.fernandes; S=$H/jobs_refactor/scratch; D=$H/PyCharmProjects/data_paper_ISBI; TREE=$H/jobs_refactor/wt_floorarray_20261030\n"
    'source "$H/miniconda3/etc/profile.d/conda.sh"; conda activate midl_refactor 2>/dev/null\n'
    'export ACQAUDIT_DATA=$D ACQAUDIT_CACHE=$D PYTHONPATH="$TREE/src:$S" CUDA_VISIBLE_DEVICES=""\ncd $S\n'
    'python rebuild_pin_canon.py || { echo PRODUCER_FAILED; exit 1; }\n'
    'python assert_record.py "$S/results_biometric_v2/primary_space_pin_canonical.json" || { echo GUARD_FAILED; exit 1; }\n'
    'python cert_space.py --space "$S/spaces/FETAL_PLANES_biometric__standardise.npz" --label FP_pin_canonical --out "$S/results_biometric_v2/cert_space_pin_canonical.json" || { echo NOT_V2; exit 1; }\necho rb_pincan_DONE\n'%H)
(S/"rb_pincan.sbatch").write_text(sb)
jid=sh("cd %s && sbatch --parsable rb_pincan.sbatch"%S).stdout.strip()
sh("git -C %s add -A"%S); sh('git -C %s commit -q -m "launch canonical pin-space rebuild; no push"'%S)
print(json.dumps({"commit":COMMIT,"canonical_hash":canon,"rb_pincan":jid},indent=1))
