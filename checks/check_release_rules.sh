#!/bin/bash
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>
#
# The release rules, as a check that fails.
#
# This is jobs_refactor/scratch/release_rules.sh, which job 5527092 ran and which nobody could
# cite afterwards because it was never committed. Two things change beyond provenance:
#
#   * it EXITS NON-ZERO when a rule fails. The scratch version ended in `exit 0` whatever it
#     found and reported its verdict as a printed line, so a harness scoring it by exit status
#     recorded a pass for a failing release rule;
#   * the rules it treats as rules are named, and the one it does not treat as a rule says so.
#
# FOUR HARD RULES. A failure of any one exits 1:
#
#   export_ignore      .gitattributes marks jobs_reference/ export-ignore, so the scheduler
#                      scripts do not ship in an archive;
#   sbatch_location    no .sbatch is tracked outside jobs_reference/;
#   no_data_processing nothing under src/ scripts/ checks/ imports data_processing, the private
#                      preprocessing package that is not part of the release;
#   no_impact          nothing under src/ scripts/ checks/ mentions IMPACT, the cohort that is
#                      not ours to distribute.
#
# ONE REPORTED COUNT, NOT A RULE BY DEFAULT: the SPDX CC-BY-4.0 header. At the two tips checked on
# 29 Oct this stood at 157 of 167 and 129 of 139, and the ten missing were the SAME ten at both,
# inherited from the shared base and tracked separately. Making it hard would paint every run red
# for a known reason and would teach a reader to ignore the verdict line. Pass --require-spdx to
# promote it to a hard rule; the count is printed either way.
#
#   check_release_rules.sh [--require-spdx] [--out REPORT.json] <tree> [<tree>...]
#
# Counts come from awk, not from `grep -c` pipelines: `git ls-files | grep -v ...` exits 1 when
# the filtered set is EMPTY, which is the PASSING case, and under `set -o pipefail` that kills
# the script in milliseconds with an empty log.
set -uo pipefail

REQUIRE_SPDX=0
OUT=""
TREES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --require-spdx) REQUIRE_SPDX=1; shift ;;
    --out) OUT=${2:?--out needs a path}; shift 2 ;;
    -h|--help) sed -n '3,36p' "$0"; exit 0 ;;
    *) TREES+=("$1"); shift ;;
  esac
done
if [ ${#TREES[@]} -eq 0 ]; then
  echo "usage: check_release_rules.sh [--require-spdx] [--out F] <tree>..." >&2
  exit 2
fi

status=0
RECORDS=""

for T in "${TREES[@]}"; do
  if ! git -C "$T" rev-parse --git-dir >/dev/null 2>&1; then
    echo "FATAL $T is not a git tree"
    status=1
    RECORDS="$RECORDS{\"tree\":\"$T\",\"error\":\"not a git tree\"},"
    continue
  fi
  C=$(git -C "$T" rev-parse HEAD)
  # Count only actual modifications (tracked files with status), not untracked (??) or LFS pointers
  DIRTY=$(git -C "$T" status --porcelain | grep -v '^??' | awk 'NF{c++} END{print c+0}')
  echo "########## $T @ ${C:0:12}  (${DIRTY} dirty) ##########"
  failed=""

  echo "-- export_ignore: .gitattributes marks jobs_reference/ export-ignore"
  hits=$(awk '/jobs_reference/ && /export-ignore/ {print FILENAME": "FNR": "$0; c++} END{print "COUNT "c+0}' \
           "$T/.gitattributes" 2>/dev/null)
  echo "$hits" | grep -v '^COUNT ' | sed 's/^/   /'
  if [ "$(echo "$hits" | awk '/^COUNT /{print $2}')" = "0" ] || [ -z "$hits" ]; then
    echo "   MISSING"; failed="$failed export_ignore"
  else
    echo "   ok"
  fi

  echo "-- sbatch_location: no .sbatch tracked outside jobs_reference/"
  offenders=$(git -C "$T" ls-files | awk '/\.sbatch$/ && $0 !~ /^jobs_reference\//')
  n=$(printf '%s' "$offenders" | awk 'NF{c++} END{print c+0}')
  if [ "$n" -eq 0 ]; then echo "   none"; else
    printf '%s\n' "$offenders" | sed 's/^/   /'
    echo "   $n FOUND"; failed="$failed sbatch_location"
  fi

  echo "-- no_data_processing: no data_processing import under src/ scripts/ checks/"
  dp=$(git -C "$T" grep -nE "(^|[^a-z_])(import|from)[[:space:]]+data_processing" -- src scripts checks 2>/dev/null)
  m=$(printf '%s' "$dp" | awk 'NF{c++} END{print c+0}')
  if [ "$m" -eq 0 ]; then echo "   none"; else
    printf '%s\n' "$dp" | head -5 | sed 's/^/   /'
    echo "   $m FOUND"; failed="$failed no_data_processing"
  fi

  echo "-- no_impact: no IMPACT reference under src/ scripts/ checks/ (this file excepted)"
  # This CHECK is excluded from its own grep. The rule is a case-insensitive substring search, so
  # the sentence that documents the rule matches it: once this script is committed into a tree it
  # checks, it reports ITSELF and the verdict is a false positive. Job 5527451 is that failure.
  #
  # The exclusion is the narrow fix. The pattern's real weakness is that it is
  # documentation-sensitive -- any prose containing "impacts" or "impactful" anywhere under src/,
  # scripts/ or checks/ will trip it -- and tightening it is a decision about what the rule means,
  # not a bug fix: a word-boundary pattern still matches "impacts", and an uppercase-only pattern
  # would stop matching a lowercase path like impact_flatten/. Left as it is, with the limitation
  # stated, for central to settle.
  imp=$(git -C "$T" grep -lniE "impact" -- src scripts checks \
          ':!checks/check_release_rules.sh' 2>/dev/null)
  k=$(printf '%s' "$imp" | awk 'NF{c++} END{print c+0}')
  if [ "$k" -eq 0 ]; then echo "   none"; else
    printf '%s\n' "$imp" | head -8 | sed 's/^/   /'
    echo "   $k file(s) FOUND"; failed="$failed no_impact"
  fi

  if [ $REQUIRE_SPDX -eq 1 ]; then
    echo "-- spdx_headers: CC-BY-4.0 on tracked .py under src/ scripts/ checks/  (REQUIRED)"
  else
    echo "-- spdx_headers: CC-BY-4.0 on tracked .py under src/ scripts/ checks/  (reported, not a rule)"
  fi
  files=$(git -C "$T" ls-files 'src/**/*.py' 'scripts/*.py' 'checks/*.py')
  tot=$(printf '%s' "$files" | awk 'NF{c++} END{print c+0}')
  hdr=0
  for f in $files; do
    if grep -q "SPDX-License-Identifier: CC-BY-4.0" "$T/$f" 2>/dev/null; then hdr=$((hdr+1)); fi
  done
  echo "   $hdr of $tot carry the header"
  if [ "$hdr" -ne "$tot" ]; then
    echo "   $((tot-hdr)) without it"
    [ $REQUIRE_SPDX -eq 1 ] && failed="$failed spdx_headers"
  fi

  if [ -z "$failed" ]; then
    echo "VERDICT ${C:0:12} RELEASE_RULES_OK"
  else
    echo "VERDICT ${C:0:12} RELEASE_RULES_FAILED:$failed"
    status=1
  fi
  echo
  JSONFAIL=$(printf '%s' "$failed" | awk '{for(i=1;i<=NF;i++) printf "%s\"%s\"", (i>1?",":""), $i}')
  RECORDS="$RECORDS{\"tree\":\"$T\",\"commit\":\"$C\",\"dirty\":$DIRTY,\"sbatch_outside\":$n,\"data_processing\":$m,\"impact_files\":$k,\"spdx\":[$hdr,$tot],\"failed\":[$JSONFAIL]},"
done

if [ -n "$OUT" ]; then
  mkdir -p "$(dirname "$OUT")"
  printf '{"check":"release_rules","require_spdx":%d,"status":%d,"trees":[%s]}\n' \
    "$REQUIRE_SPDX" "$status" "${RECORDS%,}" > "$OUT"
  echo "wrote $OUT"
fi

if [ "$status" -eq 0 ]; then echo "RELEASE_RULES_OK"; else echo "RELEASE_RULES_FAILED"; fi
exit $status
