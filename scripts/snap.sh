#!/bin/sh
# snap.sh <name>   the working tree saved as a build of its own, for scripts/ab.py to time.
#
# Copies the tree's sources to target/ab/<name> and builds the test binary there, in that
# copy's own target directory (a shared one hands back another build's binary), and leaves
# the binary's path in target/ab/<name>/bin.txt:
#
#     scripts/snap.sh base
#     scripts/ab.py base base convolution64 65536,1048576 --b-env NTT_TUNE=leaf64=1024
#
# Two builds are two trees; two values of a field are one build under two environments
# (`NTT_TUNE`, which `profile_one` reads).
set -e
name=${1:?usage: snap.sh <name>}
root=$(cd "$(dirname "$0")/.." && pwd)
dir=$root/target/ab/$name
mkdir -p "$dir"
rsync -a --delete --exclude target --exclude bin.txt \
    "$root/src" "$root/Cargo.toml" "$root/Cargo.lock" "$root/benches" "$root/examples" "$root/scripts" "$dir/"
cd "$dir"
# The unit tests' binary alone: the examples and the benchmark are not what ab.py runs.
out=$(cargo test --release --no-run --lib 2>&1) || true
exe=$(printf '%s\n' "$out" | sed -n 's/.*Executable unittests.*(\(.*\))/\1/p')
if [ -z "$exe" ]; then
    echo "$name: the build failed" >&2
    printf '%s\n' "$out" | grep -A8 '^error' | head -40 >&2
    exit 1
fi
echo "$dir/$exe" > "$dir/bin.txt"
echo "$name: $dir/$exe"
