import numpy as np, os, socket
H=os.path.expanduser("~")
z=np.load(H+"/jobs_refactor/out/task2_r3/results/samples16.npz", allow_pickle=True)
for k in z.files:
    a=z[k]
    print("  %-16s %-12s %s" % (k, a.dtype, a.shape))
print("host", socket.gethostname())
