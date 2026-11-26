#!/bin/sh
# What a preset's rows must show before they go in: scripts/preset-check.sh <build> [threads...]
#
# <build> is a name under target/ab (scripts/snap.sh <build>) whose src/preset.rs holds the
# rows. For each pool width (2 4 8 by default), in paired runs called from a thread outside
# the pool, as a preset's caller calls:
#
#   - the row against the pool unused, at the sizes either side of where the row begins to
#     use it. No line should read slower by more than the tie band (2%): a call that loses
#     to one thread has `pool_from` too low.
#   - the row against everything on the pool, at sizes where the row should be using it as
#     well as anything does. The same.
#
# Each line is A's and B's least time and the median of the pairs' ratios with its quartiles.
# The calls are back to back, so the pool's threads are awake: what a row does with the
# caller's own work between its calls is `tune --compare "pool_from=..." "" --pause 200`.
set -e
cd "$(dirname "$0")/.."
build=$1
shift
M=18446744073709551615
SHUT="NTT_TUNE=pool_from=$M,pool_from64=$M"
for th in ${@:-2 4 8}; do
  echo "# $th threads: the pool unused (A) against the preset's row (B)"
  for kind in "gated 1024,4096,8192,16384,32768,65536,131072,3072,5120,12288,20480,49152,81920" \
              "pool_product_gated 128,512,1024,2048,4096,8192,32768" \
              "gated64 4096,16384,65536,262144"; do
    scripts/ab.py $build $build $kind --pairs 5 --threads $th --a-env NTT_GATES=preset --a-env "$SHUT" --b-env NTT_GATES=preset
  done
  echo "# $th threads: everything on the pool (A) against the preset's row (B)"
  for kind in "gated 262144,1048576,983040" "gated64 1048576,4194304" "pool_product_gated 32768,1048576"; do
    scripts/ab.py $build $build $kind --pairs 5 --threads $th --b-env NTT_GATES=preset
  done
done
