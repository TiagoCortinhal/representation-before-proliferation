# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>
#!/usr/bin/env python3
"""Point 1: E6 ran on the full FETAL_PLANES (all6, 12058 rows, 1670 patients); supersede it and
rerun on the biometric natural set (FP_BIOMETRIC_natural, 4632 rows, 3 planes) with levels
patient+plane only (scanner x plane dropped, Q2 out of scope), v2 cache + dense_full_v2, guarded.
Point 2: patch table2 primary_row to store n_encoders + encoder_order (values unchanged), re-emit."""
import json, hashlib, subprocess
from pathlib import Path
H=Path("/mnt/beegfs/home/tiago.fernandes"); S=H/"jobs_refactor/scratch"; D=H/"PyCharmProjects/data_paper_ISBI"
R=H/"PyCharmProjects/data_repr_before_prolif"
def sh(c): return subprocess.run(c,shell=True,capture_output=True,text=True)
# (2) patch table2 primary row
p=S/"table2_published.py"; t=p.read_text()
anchor='    primary["space_method"] = ("standardised 150-component space (our main analysis space); mutual "'
ins=('    primary["n_encoders"] = len(PANEL)\n'
     '    primary["n_pairs"] = len(PANEL) * (len(PANEL) - 1) // 2\n'
     '    primary["encoder_order"] = list(PANEL)\n')
if anchor in t and 'primary["n_encoders"]' not in t: t=t.replace(anchor, ins+anchor,1)
p.write_text(t); print("table2 primary patched compile", sh("cd %s && python -m py_compile table2_published.py"%S).returncode==0)
# (1) supersede the full-FP E6
SUP=S/"superseded"/"e6_fullFP_allplanes_20261109"; SUP.mkdir(parents=True,exist_ok=True)
if (S/"results_biometric_v2"/"e6_levels3.json").exists():
    sh("mv %s %s"%(S/"results_biometric_v2"/"e6_levels3.json", SUP/"e6_levels3_fullFP.json"))
(SUP/"WHY.txt").write_text("E6 was launched with --partition all6 on the FULL FETAL_PLANES (cohort FETAL_PLANES, "
 "rows_loaded 12058, 1670 patients, 6-plane taxonomy, plane chance 0.200). This paper's set is the biometric "
 "natural subset (FP_BIOMETRIC_natural, 4632 rows, 3 planes, 1062 patients). Rerun on the biometric set with "
 "levels patient+plane only (scanner x plane dropped, Q2 out of scope).\n")
sh("git -C %s add -A"%S); sh('git -C %s commit -q -m "E6: supersede full-FP run; rerun on biometric set (patient+plane). table2 primary_row stores n_encoders+order. no push"'%S)
COMMIT=sh("git -C %s rev-parse HEAD"%S).stdout.strip()
ENVX=('source "$H/miniconda3/etc/profile.d/conda.sh"; conda activate midl_refactor 2>/dev/null\n'
 'export ACQAUDIT_DATA=$D ACQAUDIT_CACHE=$D PYTHONPATH="$TREE/src:$S" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""\n'
 'export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK\n')
def head(name,t,mem,cpus):
    return ("#!/bin/bash\n#SBATCH --job-name=%s\n#SBATCH --time=%s\n#SBATCH --mem=%s\n#SBATCH --cpus-per-task=%d\n"
            "#SBATCH --output=%s/jobs_refactor/logs/%s_%%j.out\nset -uo pipefail\n"
            "H=/mnt/beegfs/home/tiago.fernandes; S=$H/jobs_refactor/scratch; D=$H/PyCharmProjects/data_paper_ISBI; R=$H/PyCharmProjects/data_repr_before_prolif; TREE=$H/jobs_refactor/wt_floorarray_20261030\n%scd $S\n"%(name,t,mem,cpus,H,name,ENVX))
R2=S/"results_biometric_v2"
# E6 biometric
e6=(head("e6_bio","03:00:00","64G",12)
 +'python granularity.py --frame-list "$S/frame_lists/FP_BIOMETRIC_natural.npz" --dense "$R/dense_full_v2" --cache "$D/fp_emb_notext_v2" --labels "$D/fp_emb/fp_labels.npz" --pooling native --partition named5 --boot 2000 --shuffles 200 --levels "patient,plane" --out "%s/e6_levels_biometric.json" || { echo PRODUCER_FAILED; exit 1; }\n'%R2
 +'python assert_record.py "%s/e6_levels_biometric.json" || { echo GUARD_FAILED; exit 1; }\necho e6_bio_DONE\n'%R2)
(S/"e6_bio.sbatch").write_text(e6); jid_e6=sh("cd %s && sbatch --parsable e6_bio.sbatch"%S).stdout.strip()
# table2 re-emit
t2=(head("table2_c","01:00:00","48G",8)
 +'python table2_published.py --e2 "%s/e2_FP_BIOMETRIC_natural.json" --e3 "%s/e3_pin1062.json" --cache "$D/fp_emb_notext_v2" --out "%s/results_biometric_v2_wave2/table2_published.json" || { echo PRODUCER_FAILED; exit 1; }\n'%(R2,R2,S)
 +'python assert_record.py "%s/results_biometric_v2_wave2/table2_published.json" || { echo GUARD_FAILED; exit 1; }\necho table2_c_DONE\n'%S)
(S/"table2_c.sbatch").write_text(t2); jid_t2=sh("cd %s && sbatch --parsable table2_c.sbatch"%S).stdout.strip()
sh("git -C %s add -A"%S); sh('git -C %s commit -q -m "launch E6 biometric + table2 re-emit; no push"'%S)
print(json.dumps({"commit":COMMIT,"e6_bio":jid_e6,"table2_c":jid_t2},indent=1))
