#!/bin/bash
set -uo pipefail
st=0
for T in "$@"; do
  C=$(cd "$T" && git rev-parse --short HEAD)
  echo "########## $T @ $C ##########"
  cd "$T"
  echo "-- export-ignore for jobs_reference --"
  grep -nE "jobs_reference" .gitattributes 2>/dev/null || { echo "   MISSING export-ignore for jobs_reference"; st=1; }
  echo "-- .sbatch files tracked outside jobs_reference/ --"
  n=$(git ls-files | grep -E "\.sbatch$" | grep -v "^jobs_reference/" | tee /dev/stderr | wc -l)
  [ "$n" -eq 0 ] && echo "   none" || { echo "   $n FOUND"; st=1; }
  echo "-- data_processing imports in tracked src/scripts/checks --"
  m=$(git grep -nE "(^|[^a-z_])(import|from)[[:space:]]+data_processing" -- src scripts checks 2>/dev/null | wc -l)
  [ "$m" -eq 0 ] && echo "   none" || { git grep -nE "(import|from)[[:space:]]+data_processing" -- src scripts checks | head -5; st=1; }
  echo "-- IMPACT references in tracked src/scripts/checks --"
  k=$(git grep -lniE "impact" -- src scripts checks 2>/dev/null | wc -l)
  if [ "$k" -eq 0 ]; then echo "   none"; else echo "   $k file(s):"; git grep -lniE "impact" -- src scripts checks | head -8; fi
  echo "-- CC BY 4.0 headers on tracked .py under src/scripts/checks --"
  tot=$(git ls-files 'src/**/*.py' 'scripts/*.py' 'checks/*.py' | wc -l)
  hdr=$(git ls-files 'src/**/*.py' 'scripts/*.py' 'checks/*.py' | xargs -r grep -l "SPDX-License-Identifier: CC-BY-4.0" | wc -l)
  echo "   $hdr of $tot carry the SPDX CC-BY-4.0 header"
  [ "$hdr" -eq "$tot" ] || echo "   NOTE: $((tot-hdr)) file(s) without it"
  echo
done
[ "$st" -eq 0 ] && echo "RELEASE_RULES_OK" || echo "RELEASE_RULES_ATTENTION"
exit 0
