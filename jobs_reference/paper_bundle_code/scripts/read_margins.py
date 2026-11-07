import json
import sys

d = json.load(open(sys.argv[1]))
print("top keys:", sorted(d))


def walk(node, path=""):
    if isinstance(node, dict):
        if "corrected_mean" in node and "raw_mean" in node:
            yield path, node
        else:
            for k, v in node.items():
                yield from walk(v, path + "/" + str(k))


hits = dict(walk(d))
store = {}
for path, node in hits.items():
    if path.endswith(("scanner", "operator")) and "residual" not in path:
        store[path] = node
        print("%-36s raw %.12f  corr %.12f  chance %.6f  folds %s"
              % (path, node["raw_mean"], node["corrected_mean"], node["chance"],
                 node.get("n_folds")))
        if node.get("per_fold"):
            print("%-36s per_fold %s" % ("", node["per_fold"]))

shared = {k: v for k, v in store.items() if "random" not in k}
random = {k: v for k, v in store.items() if "random" in k}
print()
for target in ("scanner", "operator"):
    s = [v for k, v in shared.items() if k.endswith(target)]
    r = [v for k, v in random.items() if k.endswith(target)]
    if s and r:
        margin = s[0]["corrected_mean"] - r[0]["corrected_mean"]
        print("%-9s MARGIN %.12f" % (target, margin))
