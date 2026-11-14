# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>
#!/usr/bin/env python3
"""Corrected canonical cascade launch (supersede already done): write cx_bases.py (exact bases from
the canonical pin space) then chain bases -> pin E1 -> C8(3b) -> RTD, afterok+guarded. No push."""
import json, hashlib, subprocess
from pathlib import Path
H=Path("/mnt/beegfs/home/tiago.fernandes"); S=H/"jobs_refactor/scratch"; D=H/"PyCharmProjects/data_paper_ISBI"
def sh(c): return subprocess.run(c,shell=True,capture_output=True,text=True)
EXACT=S/"e1_bases_1062_biometric_v2_canonical_20261109.npz"
(S/"cx_bases.py").write_text(
 "import numpy as np, hashlib\n"
 "S='%s'\n" % S +
 "sp=np.load(S+'/spaces/FETAL_PLANES_biometric__standardise.npz',allow_pickle=True)\n"
 "order=[str(x) for x in sp['encoder_order']]; rows=np.asarray(sp['rows']).astype(int)\n"
 "pay={'encoder_order':np.array(order),'rows':rows,'row_index_in_cohort':rows,"
 "'subsample_sha256':np.array(hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest())}\n"
 "for e in order: pay['B_'+e]=np.asarray(sp['B_'+e])\n"
 "np.savez_compressed(S+'/e1_bases_1062_biometric_v2_canonical_20261109.npz', **pay)\n"
 "print('canon bases', len(order), 'encoders, rows', len(rows))\n")
R2=S/"results_biometric_v2"; P3=S/"results_biometric_v2_p3split"; SMK=R2/"smoke"
ENVX=('source "$H/miniconda3/etc/profile.d/conda.sh"; conda activate midl_refactor 2>/dev/null\n'
 'export ACQAUDIT_DATA=$D ACQAUDIT_CACHE=$D PYTHONPATH="$TREE/src:$S" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""\n'
 'export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK\nmkdir -p %s\n'%SMK)
def head(name,t,mem,cpus,dep=""):
    d=("#SBATCH --dependency=%s\n"%dep) if dep else ""
    return ("#!/bin/bash\n#SBATCH --job-name=%s\n#SBATCH --time=%s\n#SBATCH --mem=%s\n#SBATCH --cpus-per-task=%d\n%s"
            "#SBATCH --output=%s/jobs_refactor/logs/%s_%%j.out\nset -uo pipefail\n"
            "H=/mnt/beegfs/home/tiago.fernandes; S=$H/jobs_refactor/scratch; D=$H/PyCharmProjects/data_paper_ISBI; TREE=$H/jobs_refactor/wt_floorarray_20261030\n%scd $S\n"%(name,t,mem,cpus,d,H,name,ENVX))
jb=head("cx_bases","00:15:00","16G",4)+'python cx_bases.py || { echo BASES_FAILED; exit 1; }\n[ -s "%s" ] || { echo BASES_MISSING; exit 1; }\necho cx_bases_DONE\n'%EXACT
(S/"cx_bases.sbatch").write_text(jb); jid_b=sh("cd %s && sbatch --parsable cx_bases.sbatch"%S).stdout.strip()
e1=head("cx_e1pin","01:00:00","48G",8,"afterok:%s"%jid_b)+'python gcca_spectrum.py --frame-list "$S/frame_lists/FETAL_PLANES.npz" --cache "$D/fp_emb_notext_v2" --space-label FETAL_PLANES_biometric --space-variant standardise --rows-from "$S/patient_subsample_20261106.json" --rows-label FETAL_PLANES_biometric --out "%s/e1_pin1062.json" || { echo PRODUCER_FAILED; exit 1; }\npython assert_record.py "%s/e1_pin1062.json" || { echo GUARD_FAILED; exit 1; }\necho cx_e1pin_DONE\n'%(R2,R2)
(S/"cx_e1pin.sbatch").write_text(e1); jid_e1=sh("cd %s && sbatch --parsable cx_e1pin.sbatch"%S).stdout.strip()
CACHE=D/"fp_emb_notext_v2"; FL=S/"frame_lists"/"FP_BIOMETRIC_natural.npz"; LABELS=D/"fp_emb"/"fp_labels.npz"; E1SPEC=R2/"e1_FP_BIOMETRIC_natural.json"
cbase='--cache "%s" --labels "%s" --frame-list "%s" --p3 "%s/p3_FP_BIOMETRIC_natural.json" --c5 "%s/c5_fewshot.json" --e1-spectrum "%s" --e1-bases "%s"'%(CACHE,LABELS,FL,P3,P3,E1SPEC,EXACT)
c8=head("cx_c8","04:00:00","80G",12,"afterok:%s"%jid_e1)+'python c8_local_linear.py --encoders FetalCLIP SD-DIFT %s --out "%s/c8_smoke.json" || { echo SMOKE_FAILED; exit 1; }\npython assert_record.py "%s/c8_smoke.json" || { echo SMOKE_GUARD; exit 1; }\npython c8_local_linear.py %s --out "%s/c8_local_linear.json" || { echo PRODUCER_FAILED; exit 1; }\npython assert_record.py "%s/c8_local_linear.json" || { echo GUARD_FAILED; exit 1; }\necho cx_c8_DONE\n'%(cbase,SMK,SMK,cbase,R2,R2)
(S/"cx_c8.sbatch").write_text(c8); jid_c8=sh("cd %s && sbatch --parsable cx_c8.sbatch"%S).stdout.strip()
rtd=head("cx_rtd","03:00:00","64G",12,"afterok:%s"%jid_c8)+'python rtd_pairs.py --pin-space "$S/spaces/FETAL_PLANES_biometric__standardise.npz" --mix-space "$S/spaces/FP_BIOMETRIC_natural__standardise.npz" --pixels-from "$S/export_features_1062_biometric_20261107.npz" --e3-pin-json "%s/e3_pin1062.json" --e2-natural-json "%s/e2_FP_BIOMETRIC_natural.json" --trials 1 --out "%s/rtd_smoke.json" || { echo SMOKE_FAILED; exit 1; }\npython assert_record.py "%s/rtd_smoke.json" || { echo SMOKE_GUARD; exit 1; }\npython rtd_pairs.py --pin-space "$S/spaces/FETAL_PLANES_biometric__standardise.npz" --mix-space "$S/spaces/FP_BIOMETRIC_natural__standardise.npz" --pixels-from "$S/export_features_1062_biometric_20261107.npz" --e3-pin-json "%s/e3_pin1062.json" --e2-natural-json "%s/e2_FP_BIOMETRIC_natural.json" --out "%s/rtd_pairs.json" || { echo PRODUCER_FAILED; exit 1; }\npython assert_record.py "%s/rtd_pairs.json" || { echo GUARD_FAILED; exit 1; }\necho cx_rtd_DONE\n'%(R2,R2,SMK,SMK,R2,R2,R2,R2)
(S/"cx_rtd.sbatch").write_text(rtd); jid_rtd=sh("cd %s && sbatch --parsable cx_rtd.sbatch"%S).stdout.strip()
sh("git -C %s add -A"%S); sh('git -C %s commit -q -m "canonical cascade (corrected): bases->pinE1->C8->RTD afterok; no push"'%S)
print(json.dumps({"cx_bases":jid_b,"cx_e1pin":jid_e1,"cx_c8":jid_c8,"cx_rtd":jid_rtd},indent=1))
