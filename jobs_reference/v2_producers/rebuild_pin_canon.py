# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>
import numpy as np, space_store, json, hashlib, os
from pathlib import Path
S=Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch"); D=Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")
rows=np.asarray(np.load(S/"pin_canonical_rows.npz")["rows"]).astype(int)
sp=np.load(S/"superseded"/"pin_space_noncanonical_19fd5b58_20261109"/"FETAL_PLANES_biometric__standardise.npz",allow_pickle=True)
panel=[str(x) for x in sp["encoder_order"]]
built={}
for v in ("covariance","standardise"):
    built[v]=space_store.build("FETAL_PLANES_biometric", v, rows, D/"fp_emb_notext_v2", panel, components=150)
    print("built",v,built[v]["file_sha256"][:16],flush=True)
rec={"item":"pin space CANONICAL rebuild","label":"FETAL_PLANES_biometric","embedding_folder":"fp_emb_notext_v2","sd_dift_sha256":hashlib.sha256(open(D/"fp_emb_notext_v2"/"E_SD-DIFT.npy","rb").read()).hexdigest(),"n_rows":int(len(rows)),"canonical_subset":"patient_subsample_20261106","sorted_index_hash":hashlib.sha256(np.ascontiguousarray(np.sort(np.unique(rows))).tobytes()).hexdigest(),"variants":{v:built[v]["file_sha256"] for v in built},"slurm_job_id":os.environ.get("SLURM_JOB_ID","nojob")}
json.dump(rec,open(S/"results_biometric_v2"/"primary_space_pin_canonical.json","w"),indent=1)
print("REBUILD_PIN_CANON_DONE")
