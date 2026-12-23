#!/bin/sh
# One engine folder for both model shapes, from this checkout: `strata` (Qwen4-35B-A3B, q4_lite) and, beside it,
# `strata-flash_next` (Qwen3.8-Flash-Next).  A run always names `strata`: it reads the shape in the model file and goes
# on as the program of that shape (generate.cpp become_model_shape).
#
#   engine/spark/build_both.sh            # build both (build-spark, build-spark-fn); the running engine is not touched
#   engine/spark/build_both.sh install    # build, then put both into out-spark/engine (renamed over: a running engine
#                                         # keeps its old program until its next start)
#
# The two build folders, the CUDA libraries and strata-vision come from engine/spark/build_engine.sh, run once per shape.
# JOBS (default 2) and NICE (default 19) keep it out of the way of a model that is serving on the same machine.
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd -P)
out=${OUT:-$repo/out-spark/engine}
want="build-spark:q4_lite:strata build-spark-fn:flash_next:strata-flash_next"
for w in $want; do
  b=${w%%:*}
  nice -n "${NICE:-19}" ninja -C "$repo/$b" -j "${JOBS:-2}" strata
done
for w in $want; do
  b=${w%%:*}; rest=${w#*:}; shape=${rest%%:*}
  said=$("$repo/$b/strata" --geometry)
  [ "$said" = "$shape" ] || { echo "build_both.sh: $b/strata is of the shape '$said', not $shape" >&2; exit 1; }
done
[ "${1:-}" = install ] || { echo "built: both shapes (not installed)"; exit 0; }
for w in $want; do
  b=${w%%:*}; name=${w##*:}
  cp "$repo/$b/strata" "$out/$name.new"
  mv -f "$out/$name.new" "$out/$name"
done
rev=$(git -C "$repo" rev-parse --short=9 HEAD)
echo "{\"source\": \"engine/spark/build_both.sh\", \"commit\": \"$rev\", \"shapes\": \"q4_lite flash_next\", \"platform\": \"linux-aarch64\"}" > "$out/BUILD.json"
echo "installed: $out ($rev)"
