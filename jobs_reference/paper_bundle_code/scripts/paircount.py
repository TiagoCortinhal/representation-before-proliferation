import socket
import run_cross_frame_by_scanner as s
for sel in ("all-clean", "r3b"):
    p = s.build_pairs(sel)
    kinds = {}
    for x in p:
        kinds[x[3]] = kinds.get(x[3], 0) + 1
    print(sel, "total", len(p), kinds)
print("MAE-B x Sup-ViT-B floor ->", s.floor_for("MAE-B_final", "Sup-ViT-B_final"))
print("host", socket.gethostname())
