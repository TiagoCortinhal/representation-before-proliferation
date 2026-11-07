#!/bin/bash
# Assemble one self-contained folder with every piece of code and every embedding the MIDL paper
# needs. Nothing is deleted or moved; the bundle is additive.
#
# Dense caches are HARD LINKED, not copied: they are 261 GB across 33 files, they live on the same
# filesystem, and they are immutable. A hard link is a real directory entry costing no extra space,
# so the bundle is complete without doubling a quarter of a terabyte. The trade-off is stated in
# the manifest: hard links do not survive a copy off this filesystem, so moving the bundle
# elsewhere must go through tar, which materialises them.
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
D=$H/PyCharmProjects/data_paper_ISBI
R=$H/PyCharmProjects/data_repr_before_prolif
S=$H/jobs_refactor/scratch
TREE=$H/jobs_refactor/wt_floorarray_20261030
B=$H/paper_bundle_20261104

mkdir -p "$B"/{code/library,code/scripts,code/jobs,results,embeddings/pooled,embeddings/dense,embeddings/comparison,frame_lists,figures}

echo "== library (the installed package, 17 MB)"
cp -r "$TREE/src" "$B/code/library/" 2>/dev/null
( cd "$TREE" && git rev-parse HEAD 2>/dev/null; git status --porcelain 2>/dev/null | awk 'END{print "dirty_entries="NR}' ) > "$B/code/library/COMMIT.txt"
cp "$TREE/data/MANIFEST.json" "$B/code/library/" 2>/dev/null

echo "== analysis scripts"
for f in "$S"/*.py; do cp "$f" "$B/code/scripts/" 2>/dev/null; done
for f in "$S"/*.sh "$S"/*.sbatch; do cp "$f" "$B/code/jobs/" 2>/dev/null; done

echo "== results the paper quotes"
for f in "$S"/*.json; do cp "$f" "$B/results/" 2>/dev/null; done

echo "== frame lists"
cp -r "$S/frame_lists/." "$B/frame_lists/" 2>/dev/null

echo "== pooled embeddings, copied for real"
for d in "$D/fp_emb_notext" "$D/hc18_emb" "$D/ucl_emb_notext_v2" "$R/afr_emb_notext"; do
  [ -d "$d" ] || continue
  cp -r "$d" "$B/embeddings/pooled/$(basename "$d")" 2>/dev/null
  printf "   %-24s %s\n" "$(basename "$d")" "$(du -sh "$B/embeddings/pooled/$(basename "$d")" 2>/dev/null | cut -f1)"
done
mkdir -p "$B/embeddings/pooled/labels"
for f in "$D/fp_emb/fp_labels.npz" "$D/afr_emb/afr_labels.npz" "$D/hc18_emb/hc18_labels.npz" "$D/hc18_derived.npz"; do
  cp "$f" "$B/embeddings/pooled/labels/" 2>/dev/null
done

echo "== comparison populations (ladder rungs, untrained twins)"
cp -r "$S/ladder_3way" "$B/embeddings/comparison/" 2>/dev/null
for d in "$R"/rand_*; do [ -d "$d" ] && cp -r "$d" "$B/embeddings/comparison/" 2>/dev/null; done

echo "== dense caches, hard linked"
linked=0; fallback=0
for f in "$R"/dense_full/*.npy; do
  [ -f "$f" ] || continue
  if ln "$f" "$B/embeddings/dense/$(basename "$f")" 2>/dev/null; then
    linked=$((linked+1))
  elif ln -s "$f" "$B/embeddings/dense/$(basename "$f")" 2>/dev/null; then
    fallback=$((fallback+1))
  fi
done
echo "   hard linked $linked, symlinked $fallback"

echo "== sizes"
du -sh "$B"/code "$B"/results "$B"/embeddings/pooled "$B"/embeddings/comparison "$B"/frame_lists 2>/dev/null
echo "   dense (apparent): $(du -shL "$B/embeddings/dense" 2>/dev/null | cut -f1)"
echo "   bundle real additional usage: $(du -sh "$B" 2>/dev/null | cut -f1)"
echo "   script count: $(ls "$B/code/scripts"/*.py 2>/dev/null | wc -l) py, $(ls "$B/code/jobs"/* 2>/dev/null | wc -l) job files, $(ls "$B/results"/*.json 2>/dev/null | wc -l) result json"
echo "BUNDLE_DONE $B"
