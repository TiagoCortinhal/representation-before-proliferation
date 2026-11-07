import numpy as np, os
M=os.path.expanduser("~/jobs_refactor/out/task2_v100s/results/radial_means")
z=np.load(M+"/MAE-B_final.npz", allow_pickle=True)
print("radial_means/MAE-B_final.npz:")
for k in z.files:
    a=z[k]
    print("  %-22s %-10s %s" % (k, a.dtype, a.shape if a.ndim else a))
