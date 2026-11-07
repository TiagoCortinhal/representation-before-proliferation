import numpy as np, os, glob
D=os.path.expanduser("~/PyCharmProjects/data_repr_before_prolif/baselines_r105_part2/rand")
for f in sorted(glob.glob(D+"/*.npy")):
    a=np.load(f, mmap_mode="r")
    print("%-34s %s %s" % (os.path.basename(f), a.shape, a.dtype))
